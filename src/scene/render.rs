//! Running a scene's post-process effect chains on the GPU.
//!
//! Scene wallpapers of the common shape (plan.md §4.1) are an image layer with
//! a chain of effect shader passes over it, each sampling the previous result
//! as `g_Texture0`. A scene may have several such layers, each with its own
//! chain: `render_frame` prepares every visible image layer (`compose::prepare`),
//! runs that layer's own chain over its texture, then alpha-composites the
//! processed layers together in order. Layers without effects pass straight
//! through. Particles, keyframe animation and rotation are still left to the
//! plain composite and reported as omissions (plan.md §4.7).

use super::compose::{self, Composite};
use super::model::{self, Effect, EffectBind, EffectDefinition, Material, Object, Scene};
use crate::audio::Levels;
use crate::export::Resolution;
use crate::pkg::Archive;
use crate::render::{capture, gpu::Gpu, pass};
use crate::shader::annotations::Declarations;
use crate::shader::bind::UniformValue;
use crate::shader::{annotations, bind, hlsl, preprocess, shim};
use anyhow::{Context, Result, bail};
use image::RgbaImage;
use noise::{NoiseFn, Perlin};
use regex::Regex;
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::TAU;
use std::sync::{Arc, OnceLock};

/// No transform: the fixed fullscreen quad already spans clip space, so the
/// vertex shader's `g_ModelViewProjectionMatrix * a_Position` is a no-op.
const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// One WE-builtin utility texture the shim's shader annotations reference by
/// name but which ships with the engine, not with any wallpaper. Only the flat
/// ones; the noise builtins are `builtin_noise`.
fn builtin_solid(name: &str) -> Option<[u8; 4]> {
    match name {
        "util/noflow" => Some([127, 127, 0, 255]),
        "util/black" => Some([0, 0, 0, 255]),
        "util/white" => Some([255, 255, 255, 255]),
        _ => None,
    }
}

/// The synthesized stand-in for WE's builtin noise textures (`util/noise`,
/// `util/clouds_256`), which also ship with the engine, not the wallpaper.
/// Without it a shader that samples one for a wobble or dither — `pulse`,
/// `godrays_downsample2`, `foliagesway` — degrades to flat black.
///
/// 256x256 RGBA, four octaves of value noise per channel, built once. Tiling
/// is exact: each octave samples 4D Perlin (`noise` has no seamless 2D
/// generator) on a torus embedding of the UV square at integer angular
/// frequencies, so the wrap is continuous by construction — which matters
/// because these are sampled `REPEAT` well outside `[0, 1]`.
/// WE's own copy of a noise texture, when its assets are there to read (`Archive::read` falls back to them).
///
/// The stand-in below is noise, but not WE's noise: `scene_example4`'s clouds read `util/clouds_256`, and
/// ours lit the sky a few levels brighter than WE's, enough to show the opaque patch of sky its moon is
/// painted on as a dark box.
fn stock_noise(archive: &mut Archive, name: &str) -> Option<RgbaImage> {
    if !is_noise_name(name) {
        return None;
    }
    let tex = crate::tex::parse_bytes(&archive.read(&format!("materials/{name}.tex")).ok()?).ok()?;
    crate::tex::decode_rgba(&tex, crate::tex::largest_mipmap(&tex).ok()?).ok()
}

fn is_noise_name(name: &str) -> bool {
    matches!(name, "util/noise" | "util/clouds_256" | "util/clouds")
}

fn builtin_noise(name: &str) -> Option<RgbaImage> {
    static TEXTURE: OnceLock<RgbaImage> = OnceLock::new();
    is_noise_name(name).then(|| TEXTURE.get_or_init(build_noise_texture).clone())
}

fn build_noise_texture() -> RgbaImage {
    const SIZE: u32 = 256;
    let channels = [Perlin::new(1), Perlin::new(2), Perlin::new(3), Perlin::new(4)];

    RgbaImage::from_fn(SIZE, SIZE, |x, y| {
        let u = f64::from(x) / f64::from(SIZE) * TAU;
        let v = f64::from(y) / f64::from(SIZE) * TAU;
        let mut pixel = [0u8; 4];
        for (slot, perlin) in channels.iter().enumerate() {
            let level = noise_sample(perlin, u, v);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to 0.0..=1.0, then scaled by 255"
            )]
            let byte = (level * 255.0).round() as u8;
            pixel[slot] = byte;
        }
        image::Rgba(pixel)
    })
}

/// One channel's value at UV angles `(u, v)` on the torus: four octaves of
/// Perlin summed and remapped to `[0, 1]`. Periodic in `u` and `v` with
/// period `TAU`, since each octave uses an integer angular frequency.
fn noise_sample(perlin: &Perlin, u: f64, v: f64) -> f64 {
    const OCTAVES: u32 = 4;
    let (mut sum, mut norm, mut amplitude, mut frequency) = (0.0, 0.0, 1.0, 1.0_f64);
    for _ in 0..OCTAVES {
        sum += amplitude
            * perlin.get([
                (frequency * u).cos(),
                (frequency * u).sin(),
                (frequency * v).cos(),
                (frequency * v).sin(),
            ]);
        norm += amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    ((sum / norm) * 0.5 + 0.5).clamp(0.0, 1.0)
}

/// Render one frame of a scene at `time` seconds.
///
/// Every visible image layer that carries effects gets its own chain run over
/// its texture before the layers are flattened together; layers without
/// effects are composited as-is. A scene with no effects anywhere comes back
/// as the plain composite, untouched.
///
/// One layer's chain failing (an effect helper we don't implement, a missing
/// engine-builtin texture) doesn't sink the whole frame: that layer is
/// composited unprocessed and the reason is recorded as an omission, the same
/// way the plain composite reports what it left out.
pub fn render_frame(
    archive: &mut Archive,
    scene: &Scene,
    assets: Option<&std::path::Path>,
    resolution: Option<Resolution>,
    time: f64,
) -> Result<Composite> {
    #[expect(clippy::cast_possible_truncation, reason = "a wallpaper's timestamp is always a few seconds at most")]
    let time = time as f32;
    // A still is the whole canvas: nothing here has a screen to be cropped to.
    let mut layered = compose::prepare(archive, scene, assets, resolution, compose::Framing::Whole, time)?;

    let effected: Vec<usize> = layered
        .layers
        .iter()
        .enumerate()
        .filter(|(_, layer)| {
            !layer.composition
                && (model::visible_effects(layer.object).next().is_some() || own_material(archive, layer.object).is_some())
        })
        .map(|(index, _)| index)
        .collect();

    // A composition layer's input is the frame beneath it, which this path
    // only has as CPU pixels after the flatten — too late to run a chain over.
    // The live simulator, which keeps the frame on the GPU, does draw them.
    for layer in layered.layers.iter().filter(|layer| layer.composition) {
        layered
            .omissions
            .push(format!("{}: composition layer drawn only by the live simulator", model::label(layer.object)));
    }

    if !effected.is_empty() {
        let gpu = Gpu::new().context("opening a headless GL context")?;
        let headers = shim::headers();

        // The per-object "N effect(s) not applied" notes are about to become
        // wrong for every layer whose chain runs; drop them and let each
        // failed layer below re-add a note of its own.
        layered.omissions.retain(|note| !note.ends_with("effect(s) not applied"));

        // A layer another chain samples runs first, and its finished pixels are handed on.
        let ids: Vec<i64> = layered.layers.iter().map(|layer| layer.object.id).collect();
        let references: Vec<Vec<i64>> =
            layered.layers.iter().map(|layer| compose::layer_references(layer.object).collect()).collect();
        let sampled: HashSet<i64> = references.iter().flatten().copied().collect();
        let mut finished: HashMap<i64, glow::Texture> = HashMap::new();
        for index in compose::source_order(&ids, &references) {
            if effected.contains(&index) {
                let name = model::label(layered.layers[index].object);
                match run_layer_chain(&gpu, archive, &layered.layers[index], model::screen(scene), &headers, &finished, time) {
                    Ok((processed, skipped)) => {
                        layered.layers[index].image = processed;
                        layered.omissions.extend(skipped.into_iter().map(|note| format!("{name}: {note}")));
                    }
                    Err(error) => layered.omissions.push(format!("{name}: effect chain skipped ({error:#})")),
                }
            }
            if sampled.contains(&ids[index]) {
                finished.insert(ids[index], pass::upload_texture(&gpu.gl, &layered.layers[index].image)?);
            }
        }
    }

    Ok(Composite { image: compose::flatten(&layered), omissions: layered.omissions })
}

/// Compile and run one layer's effect chain over its own texture, returning
/// the processed pixels and a note for each effect the chain left out.
fn run_layer_chain(
    gpu: &Gpu,
    archive: &mut Archive,
    layer: &compose::PreparedLayer,
    screen: (f32, f32),
    headers: &HashMap<String, String>,
    finished: &HashMap<i64, glow::Texture>,
    time: f32,
) -> Result<(RgbaImage, Vec<String>)> {
    let effects: Vec<(usize, &Effect)> = layer.object.effects.iter().enumerate().filter(|(_, effect)| effect.visible).collect();
    let (image, texel_scale) = layer.warp.as_ref().map_or((&layer.image, layer.texel_scale), |flat| (&flat.image, flat.texel_scale));
    let base = ChainBase { image, texel_scale, object: layer.object, room: false, shown: None };
    let mut chain = prepare_effect_chain(&gpu.gl, archive, &effects, base, headers, pass::Format::Ldr)
        .context("preparing the effect chain")?;
    chain.screen = screen;
    let target = chain.render_with(&gpu.gl, None, finished, &[], time).context("running the effect chain")?;
    let image = capture::read_rgba(&gpu.gl, target.framebuffer, target.width, target.height)?;
    Ok((layer.warp.as_ref().map_or_else(|| image.clone(), |flat| flat.warp.raster(&image)), chain.skipped))
}

/// One compiled effect pass: everything about it is fixed once prepared —
/// program, textures (including its `g_Texture0` input, the previous pass's
/// stable output handle) and every uniform except `g_Time` — so redrawing it
/// for a new frame only has to swap that one value in.
struct CompiledPass {
    program: pass::Program,
    target: pass::Target,
    /// How large that is beside the layer.
    shrink: Shrink,
    textures: Vec<(String, PassTexture)>,
    /// Every non-sampler uniform except `g_Time`, resolved once.
    floats: Vec<(String, Vec<f32>)>,
    ints: Vec<(String, i32)>,
    label: String,
    /// Which of the object's effects, and which of its passes, this came from — what a script's path
    /// names — and the float uniform each material key feeds.
    source: (usize, usize),
    materials: Vec<(String, String)>,
    /// Where this pass can differ from a copy of its input, in target pixels; `None` when anywhere.
    region: Option<Region>,
    /// The layer in its own units, for a shader that moves the quad's corners (`pass::build_unit_quad`).
    geometry: Option<(pass::Quad, [f32; 16])>,
    /// Where its picture is put aside for the next frame to read (`PassTexture::History`).
    keep: Option<pass::Target>,
}

/// How much of the plane a layer's last pass covers when it moves the quad's corners, in layers: 3470764447 skews a
/// panel by a third of its width, and the edge it pushes out has to land somewhere.
const SPREAD: f32 = 2.0;

/// Give a chain that ends on moved corners room for them, and return how much (`EffectChain::spread`).
fn spread_last(gl: &glow::Context, passes: &mut [CompiledPass], base: ChainBase, format: pass::Format) -> Result<f32> {
    if let Some((width, height)) = base.shown
        && let Some(last) = passes.last_mut().filter(|last| last.keep.is_none())
    {
        last.target = pass::Target::with_format(gl, width, height, format).with_context(|| format!("allocating a render target for {}", last.label))?;
        last.region = None;
    }
    let Some(last) = passes.last_mut().filter(|_| base.room) else { return Ok(1.0) };
    if base.object.shape.as_deref() == Some("quad") {
        // Drawn at the layer's own resolution however far it reaches: rays are smooth, and a 4K canvas four times over
        // is not.
        let spread = shaft_spread(&last.floats);
        last.geometry = Some((pass::build_wide_quad(gl, spread)?, IDENTITY));
        return Ok(spread);
    }
    if last.geometry.is_none() {
        return Ok(1.0);
    }
    last.geometry = Some(pass::build_unit_quad(gl, base.units(), SPREAD)?);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss, reason = "target dimensions")]
    let grown = |side: u32| (side as f32 * SPREAD).round() as u32;
    last.target = pass::Target::with_format(gl, grown(last.target.width), grown(last.target.height), format)
        .with_context(|| format!("allocating a render target for {}", last.label))?;
    Ok(SPREAD)
}

/// How far light shafts reach past their layer. The rays fill the quad between four points, which six of the library's
/// thirteen shaft scenes put outside the layer; ending at its edge cut 3497488774's off along a hard line.
fn shaft_spread(floats: &[(String, Vec<f32>)]) -> f32 {
    /// Past this the rest is off any screen: the layer is the canvas's size.
    const WIDEST: f32 = 4.0;
    floats
        .iter()
        .filter(|(name, _)| name.starts_with("g_Point") && name.len() == "g_Point0".len())
        .flat_map(|(_, point)| point)
        .fold(1.0_f32, |spread, side| spread.max((side - 0.5).abs() * 2.0))
        .min(WIDEST)
}

/// Whether a vertex shader displaces the quad rather than only its texture coordinates. Read after the combos are
/// chosen: `transform` and `skew` do either, by `MODE`.
fn moves_corners(vertex: &str) -> bool {
    static MOVED: OnceLock<Regex> = OnceLock::new();
    #[expect(clippy::unwrap_used, reason = "a fixed literal pattern")]
    let moved = MOVED.get_or_init(|| Regex::new(r"\bposition(\.[xy]+)?\s*[-+*/]?=[^=]").unwrap());
    let live = hlsl::resolve_conditionals(vertex);
    let live = live.as_deref().unwrap_or(vertex);
    live.contains("g_ModelViewProjectionMatrix")
        && moved.find_iter(live).any(|found| !live[found.end() - 1..].trim_start().starts_with("a_Position;"))
}

/// `[x0, y0, x1, y1)` in a target's pixels, empty when `x0 >= x1` or `y0 >= y1`.
type Region = [i32; 4];

/// Where a texture's red channel is above zero, as `[u0, v0, u1, v1]` widened by a texel each side for
/// bilinear reach; `None` when nowhere.
type Support = Option<[f32; 4]>;

/// Stock passes that copy their input exactly wherever their opacity mask is zero: the mask only scales a
/// displacement (waterwaves) or mixes back to the input (twirl). The source is checked as well as the name,
/// since a package can ship its own copy of a stock shader; the mask must be on, and the input the chain's.
fn identity_outside_mask(stem: &str, fragment: &str, combos: &BTreeMap<String, i64>, binds: &[EffectBind]) -> bool {
    if combos.get("MASK") != Some(&1) || !binds.is_empty() {
        return false;
    }
    match stem {
        "shaders/effects/waterwaves" => {
            fragment.contains("* mask;") && fragment.contains("gl_FragColor = texSample2D(g_Texture0, texCoord);")
        }
        "shaders/effects/twirl" => {
            fragment.contains("gl_FragColor = mix(texSample2D(g_Texture0, v_TexCoord.xy), gl_FragColor, mask);")
        }
        _ => false,
    }
}

#[expect(clippy::cast_precision_loss, reason = "texture dimensions, nowhere near 2^24")]
fn red_support(image: &RgbaImage) -> Support {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, pixel) in image.enumerate_pixels() {
        if pixel.0[0] > 0 {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    let (width, height) = (image.width() as f32, image.height() as f32);
    (x0 <= x1).then(|| {
        [
            ((x0 as f32 - 1.0) / width).max(0.0),
            ((y0 as f32 - 1.0) / height).max(0.0),
            ((x1 as f32 + 2.0) / width).min(1.0),
            ((y1 as f32 + 2.0) / height).min(1.0),
        ]
    })
}

/// `support` in a `size` target's pixels, a pixel wider each side.
#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss, reason = "target sides of at most a few thousand px")]
fn region_of(support: Support, (width, height): (u32, u32)) -> Region {
    let Some([u0, v0, u1, v1]) = support else { return [0, 0, 0, 0] };
    let (width, height) = (width as f32, height as f32);
    [
        ((u0 * width).floor() as i32 - 1).max(0),
        ((v0 * height).floor() as i32 - 1).max(0),
        ((u1 * width).ceil() as i32 + 1).min(width as i32),
        ((v1 * height).ceil() as i32 + 1).min(height as i32),
    ]
}

/// The smallest region holding both.
fn union(a: Region, b: Region) -> Region {
    let empty = |r: Region| r[0] >= r[2] || r[1] >= r[3];
    match (empty(a), empty(b)) {
        (true, _) => b,
        (_, true) => a,
        _ => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
    }
}

/// What a pass binds to one sampler slot.
#[derive(Clone, Copy)]
enum PassTexture {
    /// Resolved once at prepare time and never changes.
    Fixed(glow::Texture),
    /// The layer image that entered the chain. Kept symbolic rather than
    /// resolved, because a puppet or particle layer re-uploads that image
    /// every frame and the binding has to follow it.
    LayerBase,
    /// Another layer's finished image, `_rt_imageLayerComposite_<id>_*` naming a layer other than this
    /// one — usually a hidden layer kept only as a source (3640882040 draws its character through one).
    /// Resolved per frame from what the caller hands `render_with`.
    Layer(i64),
    /// What a `copy` put aside when the chain last ran: `motionblur` blends each frame into the one before. The first time
    /// it is the pass's own `g_Texture0`, so that a blur starts from the picture and not from nothing.
    History(glow::Texture),
    /// An album cover (`model::EffectPass::cover`), and the slot's own texture until there is one.
    Cover(usize, SizedTexture),
}

/// Which cover, and the size of the slot's own texture.
type CoverSlot = (usize, (u32, u32));

/// A scene's effect chain, compiled and ready to redraw at any `g_Time`
/// without touching the archive, the shader preprocessor, or the GL compiler
/// again — the point of splitting this out of the old one-shot renderer is
/// that a live simulator redraws every frame but only `g_Time` ever changes.
pub struct EffectChain {
    quad: pass::Quad,
    passes: Vec<CompiledPass>,
    /// The layer image uploaded at prepare time, for `PassTexture::LayerBase`
    /// when the caller does not re-feed one.
    base: glow::Texture,
    /// Effects left out of the chain because this renderer cannot run them, one
    /// note each — the caller folds these into its omissions.
    pub skipped: Vec<String>,
    /// Every pass has been drawn whole once, so each target holds last frame's pixels.
    drawn: Cell<bool>,
    /// The object's effects that a script has hidden: each hands on what it was given.
    hidden: RefCell<Vec<usize>>,
    /// The covers its passes show, each cut to the shape of its slot's own texture.
    covers: RefCell<HashMap<CoverSlot, SizedTexture>>,
    /// `g_Color4` as a script has it now.
    pub tint: Cell<Option<[f32; 4]>>,
    /// The texture the last `render_with` ended on: the final pass's, but for hidden effects.
    shown: Cell<Option<glow::Texture>>,
    /// The output covers this many times the layer's rectangle on each axis, about its centre.
    pub spread: f32,
    /// Where the cursor is, for the shaders that ask. At rest it is in the centre.
    pub cursor: Cell<compose::Cursor>,
    /// `g_Frametime`: how long the last frame was up. The simulations in shaders go by it.
    pub step: Cell<f32>,
    /// What the machine is playing, for the shaders that move with it.
    pub heard: RefCell<Option<Arc<Levels>>>,
    /// From the canvas to the layer (`pass::DrawCall::unproject`), which is where `xray` and an iris that follows the
    /// pointer look for it: as though the layer were the canvas, 3640882040's patch sat a tenth of the picture off.
    pub unproject: Cell<[f32; 16]>,
    /// The canvas's size: `g_Screen`, and its texel `g_TexelSize`, whatever the size of the buffer a pass reads or draws.
    /// `light_pillar` divides by the one, and without it 3849031099 lost the blue and gold light over its whole picture;
    /// `bokeh_blur` divides by the other, and went flat. WE's `downsample_eighth_blur_v` steps eight of those texels
    /// between an eighth-size buffer's, and `bokeh_blur` gets a buffer's own shape from `g_TexelSize * g_Texture0Resolution`.
    pub screen: (f32, f32),
}

impl EffectChain {
    /// The compiled passes and uniform a scripted `constantshadervalues` key feeds: effect `effect` of the
    /// object, its pass `pass`, material key `key`.
    pub fn uniform_targets(&self, effect: usize, pass: usize, key: &str) -> Vec<(usize, String)> {
        self.passes
            .iter()
            .enumerate()
            .filter(|(_, compiled)| compiled.source == (effect, pass))
            .flat_map(|(index, compiled)| {
                compiled.materials.iter().filter(|(material, _)| material == key).map(move |(_, uniform)| (index, uniform.clone()))
            })
            .collect()
    }

    /// Give the shaders `scene`'s canvas and pointer.
    pub fn show_in(&mut self, scene: &Scene) {
        self.cursor.set(compose::Cursor::of(scene));
        self.screen = model::screen(scene);
    }

    /// Whether any pass asks where the pointer is.
    pub fn follows_pointer(&self) -> bool {
        let asks = |pass: &CompiledPass, name| pass::uses_uniform(&pass.program, name);
        self.passes.iter().any(|pass| ["g_PointerPosition", "g_PointerPositionLast", "g_ParallaxPosition"].iter().any(|name| asks(pass, name)))
    }

    /// Whether each frame of it builds on the one before.
    pub fn remembers(&self) -> bool {
        self.passes.iter().any(|pass| pass.keep.is_some())
    }

    /// Whether any pass moves with what the machine is playing.
    pub fn listens(&self) -> bool {
        self.passes.iter().any(|pass| pass::spectra(&pass.program).next().is_some())
    }

    /// Whether any pass reads `g_Time`: of what `render_with` feeds a pass, the only input that moves on
    /// its own. Without it the chain's output changes only when its uniforms or its base do.
    pub fn animated(&self) -> bool {
        self.passes.iter().any(|pass| pass.keep.is_some() || pass::uses_uniform(&pass.program, "g_Time"))
    }

    /// The chain's picture, as the last `render_with` left it.
    pub fn output(&self) -> Option<glow::Texture> {
        self.shown.get()
    }

    /// Hide these of the object's effects. Returns whether that is a change.
    pub fn hide(&self, mut effects: Vec<usize>) -> bool {
        // What reaches past the layer has to be drawn there, since its place is the last pass's (`spread`).
        effects.retain(|&effect| self.spread <= 1.0 || self.passes.last().is_none_or(|last| last.source.0 != effect));
        let changed = *self.hidden.borrow() != effects;
        if changed {
            self.hidden.replace(effects);
            self.drawn.set(false);
        }
        changed
    }

    /// Whether any pass draws an album cover.
    pub fn shows_covers(&self) -> bool {
        self.passes.iter().flat_map(|pass| &pass.textures).any(|(_, texture)| matches!(texture, PassTexture::Cover(..)))
    }

    /// Show this song's cover and the last one's.
    pub fn set_covers(&self, gl: &glow::Context, covers: [Option<&RgbaImage>; 2]) -> Result<()> {
        for (_, (old, _)) in self.covers.borrow_mut().drain() {
            pass::delete_texture(gl, old);
        }
        for (_, texture) in self.passes.iter().flat_map(|pass| &pass.textures) {
            let PassTexture::Cover(which, (_, shape)) = *texture else { continue };
            let Some(cover) = covers[which].filter(|_| !self.covers.borrow().contains_key(&(which, shape))) else { continue };
            let cut = compose::cut_to(cover, shape);
            self.covers.borrow_mut().insert((which, shape), (pass::upload_texture(gl, &cut)?, cut.dimensions()));
        }
        self.drawn.set(false);
        Ok(())
    }

    /// `g_TextureNResolution` of each cover `pass` shows, over its slot's own: WE's is what is left of the cover.
    fn cover_sizes(&self, pass: &CompiledPass) -> Vec<(String, Vec<f32>)> {
        let covers = self.covers.borrow();
        let size = |(name, texture): &(String, PassTexture)| {
            let PassTexture::Cover(which, (_, shape)) = *texture else { return None };
            let (_, (width, height)) = *covers.get(&(which, shape))?;
            #[expect(clippy::cast_precision_loss, reason = "a picture of a few thousand pixels")]
            let (width, height) = (width as f32, height as f32);
            Some((format!("{name}Resolution"), vec![width, height, width, height]))
        };
        pass.textures.iter().filter_map(size).collect()
    }

    /// Run from now on over a picture `shown` pixels large, `authored` in WE: a script gave a text other words. 2932157836's
    /// clock says nothing for its first second, and its glow stayed as coarse as that.
    pub fn resize(&mut self, gl: &glow::Context, shown: (u32, u32), texel_scale: (f32, f32)) {
        #[expect(clippy::cast_precision_loss, reason = "layer dimensions, nowhere near f32's 2^24 exact range")]
        let units = (shown.0 as f32 * texel_scale.0, shown.1 as f32 * texel_scale.1);
        let authored = whole_size(units);
        let mut sizes = HashMap::from([(self.base, authored)]);
        for pass in &mut self.passes {
            let reported = pass.shrink.applied(Sizes { shown: authored, authored });
            for target in std::iter::once(&mut pass.target).chain(&mut pass.keep) {
                target.resize(gl, pass.shrink.applied(Sizes { shown, authored }));
                sizes.insert(target.texture, reported);
            }
            pass.region = None;
        }
        for pass in &mut self.passes {
            for (name, texture) in &pass.textures {
                let size = match texture {
                    PassTexture::LayerBase | PassTexture::Layer(_) => Some(&authored),
                    PassTexture::Fixed(handle) | PassTexture::History(handle) => sizes.get(handle),
                    PassTexture::Cover(..) => None,
                };
                let resolution = pass.floats.iter_mut().rfind(|(uniform, _)| uniform.strip_suffix("Resolution") == Some(name));
                if let (Some(&(width, height)), Some((_, value))) = (size, resolution) {
                    #[expect(clippy::cast_precision_loss, reason = "a layer's size in pixels")]
                    let (width, height) = (width as f32, height as f32);
                    *value = vec![width, height, width, height];
                }
            }
            if let Some((quad, matrix)) = &mut pass.geometry {
                *matrix = pass::fit_unit_quad(gl, quad, units, 1.0);
            }
        }
        self.drawn.set(false);
    }

    /// The value compiled pass `pass` sets `uniform` to before any per-frame override.
    pub fn uniform_value(&self, pass: usize, uniform: &str) -> Option<Vec<f32>> {
        self.passes.get(pass)?.floats.iter().find(|(name, _)| name == uniform).map(|(_, value)| value.clone())
    }

    /// Redraw every pass in order with `g_Time` set to `time`, and return the
    /// final pass's target. `base`, when given, is read as `g_Texture0` instead
    /// of the texture baked in at prepare time: a puppet-warp layer's image
    /// changes every frame, so its chain's input has to be re-fed each frame
    /// rather than uploaded once.
    ///
    /// `layers` holds the current images of the other layers this chain samples, by object id; one it
    /// lacks reads as this chain's own base.
    pub fn render_with(
        &self,
        gl: &glow::Context,
        base: Option<glow::Texture>,
        layers: &HashMap<i64, glow::Texture>,
        uniforms: &[(usize, String, Vec<f32>)],
        time: f32,
    ) -> Result<&pass::Target> {
        // Over a still base, a pass that copies its input outside `region` only has to redraw where it or
        // any pass before it can have changed: everywhere else its target still holds last frame's pixels,
        // which were that same copy. One pass without a region makes every later pass whole again.
        let partial = base.is_none() && self.drawn.get();
        let mut changed = Some([0, 0, 0, 0]);
        let covers = self.covers.borrow();
        // Where the chain stands between effects, and what is read in place of a hidden effect's output.
        let mut running = base.unwrap_or(self.base);
        let mut instead: HashMap<glow::Texture, glow::Texture> = HashMap::new();
        for (pass_index, pass) in self.passes.iter().enumerate() {
            let last = self.passes.get(pass_index + 1).is_none_or(|next| next.source.0 != pass.source.0);
            if self.hidden.borrow().contains(&pass.source.0) {
                if last {
                    instead.insert(pass.target.texture, running);
                }
                continue;
            }
            if last {
                running = pass.target.texture;
            }
            changed = changed.zip(pass.region.filter(|_| partial)).map(|(changed, region)| union(changed, region));
            if changed.is_some_and(|[x0, y0, x1, y1]| x0 >= x1 || y0 >= y1) {
                continue;
            }
            let mut floats = pass.floats.clone();
            floats.push(("g_Time".to_string(), vec![time]));
            floats.push(("g_Frametime".to_string(), vec![self.step.get()]));
            let cursor = self.cursor.get();
            // Its third is the one shaders read: whether the button is down.
            floats.push(("g_PointerState".to_string(), vec![0.0, 0.0, f32::from(u8::from(cursor.held)), 0.0]));
            // The cursor, normalised over the canvas. Shaders that use it
            // declare it themselves with no annotation default, so nothing
            // binds it and GL leaves it at (0, 0) — the corner — which throws
            // anything positioned by it a full screen out.
            // `scene_example8`'s `lens_flare_sun` puts its sun there.
            // Until there is a pointer it is the centre, where a flare belongs
            // by default.
            floats.push(("g_PointerPosition".to_string(), cursor.pointer.to_vec()));
            // Unset, `cursorripple` saw a stroke from the corner every frame.
            floats.push(("g_PointerPositionLast".to_string(), cursor.last.to_vec()));
            // Camera parallax's focus point (`depthparallax` reads it).
            floats.push(("g_ParallaxPosition".to_string(), cursor.focus.to_vec()));
            if let Some(heard) = &*self.heard.borrow() {
                floats.extend(pass::spectra(&pass.program).map(|(name, side, count)| (name.to_string(), heard.bands(side, count))));
            }
            let (width, height) = self.screen;
            floats.push(("g_Screen".to_string(), vec![width, height, width / height]));
            floats.push(("g_TexelSize".to_string(), vec![1.0 / width, 1.0 / height]));
            // A script's or keyframe track's value replaces the preset.
            for (_, name, value) in uniforms.iter().filter(|(index, _, _)| *index == pass_index) {
                match floats.iter_mut().rfind(|(uniform, _)| uniform == name) {
                    // A script's number spreads over a vector uniform, as it does over a vector property.
                    Some(entry) if value.len() == 1 && entry.1.len() > 1 => entry.1.fill(value[0]),
                    Some(entry) => entry.1.clone_from(value),
                    None => floats.push((name.clone(), value.clone())),
                }
            }

            floats.extend(self.cover_sizes(pass));
            floats.extend(self.tint.get().map(|tint| ("g_Color4".to_string(), tint.to_vec())));

            let fed = |texture: &PassTexture| match *texture {
                PassTexture::LayerBase => base.unwrap_or(self.base),
                PassTexture::Layer(id) => layers.get(&id).copied().unwrap_or(base.unwrap_or(self.base)),
                PassTexture::Cover(which, own) => covers.get(&(which, own.1)).unwrap_or(&own).0,
                PassTexture::Fixed(handle) | PassTexture::History(handle) => instead.get(&handle).copied().unwrap_or(handle),
            };
            let input = pass.textures.iter().find(|(name, _)| name == "g_Texture0").map(|(_, texture)| texture);
            let texture_refs: Vec<(&str, glow::Texture)> = pass
                .textures
                .iter()
                .map(|(name, texture)| {
                    let texture = input.filter(|_| matches!(texture, PassTexture::History(_)) && !self.drawn.get()).unwrap_or(texture);
                    (name.as_str(), fed(texture))
                })
                .collect();
            let float_refs: Vec<(&str, &[f32])> = floats.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
            let int_refs: Vec<(&str, i32)> = pass.ints.iter().map(|(n, v)| (n.as_str(), *v)).collect();

            pass::limit_to(gl, changed);
            let drawn = pass::draw(
                gl,
                &pass::DrawCall {
                    program: &pass.program,
                    quad: pass.geometry.as_ref().map_or(&self.quad, |(quad, _)| quad),
                    target: &pass.target,
                    textures: &texture_refs,
                    floats: &float_refs,
                    ints: &int_refs,
                    mvp: pass.geometry.as_ref().map_or(&IDENTITY, |(_, matrix)| matrix),
                    unproject: &self.unproject.get(),
                },
            );
            pass::limit_to(gl, None);
            drawn.with_context(|| format!("drawing {}", pass.label))?;
            if let Some(keep) = &pass.keep {
                pass::copy_target(gl, &pass.target, keep);
            }
        }
        self.drawn.set(true);
        self.shown.set(Some(running));
        self.passes.last().map(|pass| &pass.target).context("at least one pass must have run")
    }
}

/// The image a chain starts from, and `StaticImage::texel_scale` for it.
#[derive(Clone, Copy)]
pub struct ChainBase<'a> {
    pub image: &'a RgbaImage,
    pub texel_scale: (f32, f32),
    /// Whose chain it is: its id tells its own `_rt_imageLayerComposite_<id>` from another layer's.
    pub object: &'a Object,
    /// Whether the chain's output may cover more than the layer's rectangle (`EffectChain::spread`).
    pub room: bool,
    /// The size the last pass draws at when it is not the image's: WE draws that one onto the screen itself (plan.md §4.48).
    pub shown: Option<(u32, u32)>,
}

impl ChainBase<'_> {
    /// The layer's size in its own units, as authored.
    #[expect(clippy::cast_precision_loss, reason = "layer dimensions, nowhere near f32's 2^24 exact range")]
    fn units(&self) -> (f32, f32) {
        let (width, height) = self.image.dimensions();
        (width as f32 * self.texel_scale.0, height as f32 * self.texel_scale.1)
    }

    /// A buffer of the layer's with the size WE's has.
    fn reported(&self, (texture, (width, height)): SizedTexture) -> SizedTexture {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss, reason = "a layer's size in pixels")]
        let whole = |size: u32, scale: f32| ((size as f32 * scale).round() as u32).max(1);
        (texture, (whole(width, self.texel_scale.0), whole(height, self.texel_scale.1)))
    }

    /// The size of its image in WE.
    fn authored(&self) -> (u32, u32) {
        whole_size(self.units())
    }
}

fn whole_size((width, height): (f32, f32)) -> (u32, u32) {
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a layer's size in pixels")]
    let whole = |size: f32| (size.round() as u32).max(1);
    (whole(width), whole(height))
}

/// What WE sets for every pass and no material names. First in a pass's list, so a shader that does annotate one
/// of these keeps its material's value.
///
/// `g_Alpha` and `g_Color4` are the layer's own tint: `texture_override`, which swaps a solid layer's picture for
/// another, multiplies its output by `g_Alpha`, so with it at zero 3497488774 lost its fence, ground and dress.
fn engine_floats(object: &Object) -> Vec<(String, Vec<f32>)> {
    let [r, g, b] = [object.color.x, object.color.y, object.color.z].map(|channel| channel * object.brightness);
    let mut floats = vec![
        ("g_Alpha".to_string(), vec![object.alpha]),
        ("g_Color4".to_string(), vec![r, g, b, object.alpha]),
        // 1 at full texture quality; `skew` scales by it, and did nothing without.
        ("g_TextureReductionScale".to_string(), vec![1.0]),
    ];
    floats.extend(object.lit.iter().flat_map(|lit| lit.uniforms.iter().cloned()));
    floats
}

/// Compile every visible effect's every pass over `base`, in order, without
/// drawing a frame yet.
///
/// An image layer whose own material names a shader of its own starts with that (`own_material`).
pub fn prepare_effect_chain(
    gl: &glow::Context,
    archive: &mut Archive,
    effects: &[(usize, &Effect)],
    base: ChainBase,
    headers: &HashMap<String, String>,
    format: pass::Format,
) -> Result<EffectChain> {
    let (width, height) = base.image.dimensions();
    let layer_units = base.units();
    let quad = pass::build_quad(gl)?;

    let base_texture = pass::upload_texture(gl, base.image)?;
    let mut current = base_texture;
    let mut current_size = (width, height);
    let mut passes = Vec::new();
    let mut skipped = Vec::new();
    let sizes = Sizes { shown: (width, height), authored: base.authored() };

    let own = own_material(archive, base.object);
    let own = own.iter().map(|(definition, effect)| (usize::MAX, effect, Some(definition)));
    for (effect_index, effect, ready) in own.chain(effects.iter().map(|&(index, effect)| (index, effect, None))) {
        let read: EffectDefinition;
        let definition = if let Some(definition) = ready {
            definition
        } else {
            read = crate::json::from_slice(&archive.read(&effect.file)?).with_context(|| format!("parsing {}", effect.file))?;
            &read
        };

        // A definition pass with no material is a render-target command: `copy` keeps a buffer for the next frame
        // (motionblur's accumulation), `swap` makes two trade places. Half the effect is not the effect, so with any
        // other drop the whole one and say so.
        let known = |pass: &model::EffectDefinitionPass| matches!(pass.command.as_deref(), Some("copy" | "swap"));
        if definition.passes.iter().any(|pass| pass.material.is_none() && !known(pass)) {
            skipped.push(format!("{} needs render-target commands", effect.file));
            continue;
        }

        // `previous` in a bind list is the image this effect was handed, which
        // is where the running chain stands before its first pass — not the
        // pass that ran just before, which is what slot 0 falls back to.
        let effect_input = (current, current_size);
        let mut named = blank_targets(gl, definition, sizes)?;
        let mut kept = kept_targets(gl, definition, sizes, format)?;
        let carried = carried_targets(gl, definition, &effect.passes, sizes, format)?;
        named.extend(carried.iter().map(|(name, _, target)| (name.clone(), (target.texture, (target.width, target.height)))));
        named.extend(kept.iter().map(|(name, target)| (name.clone(), (target.texture, (target.width, target.height)))));
        let history: Vec<glow::Texture> = kept.values().map(|target| target.texture).collect();

        // The scene has no entry for a command.
        let mut settings = effect.passes.iter().enumerate();
        for definition_pass in &definition.passes {
            let Some(material_path) = definition_pass.material.as_deref() else {
                if let (Some("copy"), Some(from), Some(to)) = (definition_pass.command.as_deref(), &definition_pass.source, &definition_pass.target) {
                    put_aside(&mut passes, &named, from, kept.remove(to));
                }
                continue;
            };
            let Some((pass_index, effect_pass)) = settings.next() else { break };
            if !definition_pass.runs(&effect.passes) {
                continue;
            }
            let shrink = Shrink::of(definition, definition_pass.target.as_deref());
            let (target_width, target_height) = shrink.applied(sizes);
            let material = read_material(archive, material_path)?;

            for material_pass in &material.passes {
                let stem = shader_stem(&material_pass.shader, base.object);
                let Stages { program, vertex_declarations, fragment_declarations, combos, vertex_glsl, fragment_source } =
                    compile_stages(gl, archive, &stem, headers, effect_pass)?;
                let (mut textures, resolutions, mask) = resolve_textures(
                    gl,
                    archive,
                    &fragment_declarations,
                    effect_pass,
                    &bound_slots(&definition_pass.bind, base.reported(effect_input), &named, |name| {
                        target_size(definition, Some(name), Sizes { shown: sizes.authored, ..sizes })
                    }),
                    (current, current_size),
                    base,
                )?;
                // A copy is texel for texel only at the input's own size.
                let region = mask
                    .filter(|_| identity_outside_mask(&stem, &fragment_source, &combos, &definition_pass.bind))
                    .filter(|_| (target_width, target_height) == current_size)
                    .map(|support| region_of(support, current_size));
                follow_layer_base(&mut textures, base_texture);
                follow_history(&mut textures, &history);

                let mut floats = engine_floats(base.object);
                floats.extend(uniform_floats(&vertex_declarations, &effect_pass.constantshadervalues));
                floats.extend(uniform_floats(&fragment_declarations, &effect_pass.constantshadervalues));
                floats.extend(resolutions);
                let mut ints = uniform_ints(&vertex_declarations, &effect_pass.constantshadervalues);
                ints.extend(uniform_ints(&fragment_declarations, &effect_pass.constantshadervalues));

                trace_pass(&stem, (target_width, target_height), &floats);

                let format = target_format(definition, definition_pass.target.as_deref(), format);
                let target = pass::Target::with_format(gl, target_width, target_height, format)
                    .with_context(|| format!("allocating a render target for {stem}"))?;
                (current, current_size) = (target.texture, (target_width, target_height));
                if let Some(name) = &definition_pass.target {
                    named.insert(name.clone(), (target.texture, current_size));
                }
                let materials = material_uniforms(&vertex_declarations, &fragment_declarations);
                let source = (effect_index, pass_index);
                let geometry = moves_corners(&vertex_glsl).then(|| pass::build_unit_quad(gl, layer_units, 1.0)).transpose()?;
                passes.push(CompiledPass { program, target, shrink, textures, floats, ints, label: stem, source, materials, region, geometry, keep: None });
            }
        }
        for (_, from, target) in carried {
            put_aside(&mut passes, &named, &from, Some(target));
        }
    }

    if passes.is_empty() {
        if skipped.is_empty() {
            bail!("at least one pass must have run");
        }
        bail!("{}", skipped.join("; "));
    }
    let spread = spread_last(gl, &mut passes, base, format)?;
    let cursor = Cell::default();
    Ok(EffectChain { quad, passes, base: base_texture, skipped, drawn: Cell::new(false), hidden: RefCell::default(), covers: RefCell::default(), tint: Cell::new(None), shown: Cell::new(None), spread, cursor, step: Cell::new(1.0 / 60.0), heard: RefCell::default(), unproject: Cell::new(IDENTITY), screen: (1920.0, 1080.0) })
}

/// One pass's program, with what is asked of its sources afterwards.
struct Stages {
    program: pass::Program,
    vertex_declarations: Declarations,
    fragment_declarations: Declarations,
    combos: BTreeMap<String, i64>,
    vertex_glsl: String,
    fragment_source: String,
}

/// Read, preprocess and compile the two stages at `stem` with the combos `pass` chooses.
fn compile_stages(
    gl: &glow::Context,
    archive: &mut Archive,
    stem: &str,
    headers: &HashMap<String, String>,
    pass: &model::EffectPass,
) -> Result<Stages> {
    let vertex_source = shader_source(archive, &format!("{stem}.vert"))?;
    let fragment_source = shader_source(archive, &format!("{stem}.frag"))?;

    let vertex_declarations = annotations::parse(&shim::with_includes(&vertex_source, headers));
    let fragment_declarations = annotations::parse(&shim::with_includes(&fragment_source, headers));

    let combos = chosen_combos(&vertex_declarations, &fragment_declarations, pass);

    let vertex_glsl = preprocess::build(&vertex_source, preprocess::Stage::Vertex, headers, &combos)
        .with_context(|| format!("preprocessing {stem}.vert"))?;
    let fragment_glsl = preprocess::build_against(
        &fragment_source,
        preprocess::Stage::Fragment,
        headers,
        &combos,
        Some(&vertex_source),
    )
        .with_context(|| format!("preprocessing {stem}.frag"))?;
    let program = compile_or_repair(gl, &vertex_glsl, &fragment_glsl).with_context(|| format!("compiling {stem}"))?;
    Ok(Stages { program, vertex_declarations, fragment_declarations, combos, vertex_glsl, fragment_source })
}

/// Where a pass's two stages are, without their extensions. The one that lights a picture is ours (`scene::light`).
fn shader_stem(shader: &str, object: &Object) -> String {
    if shader == HAZE {
        return HAZE.to_string();
    }
    if object.lit.is_some() && shader.starts_with("genericimage") {
        return LIT.to_string();
    }
    format!("shaders/{shader}")
}

const LIT: &str = "lit";

/// The material and the shader of a lamp's haze (`light::haze`), neither of them files.
const HAZE: &str = "haze";

fn read_material(archive: &mut Archive, path: &str) -> Result<Material> {
    let bytes = if path == HAZE { format!(r#"{{"passes":[{{"shader":"{HAZE}"}}]}}"#).into_bytes() } else { archive.read(path)? };
    crate::json::from_slice(&bytes).with_context(|| format!("parsing {path}"))
}

fn shader_source(archive: &mut Archive, path: &str) -> Result<String> {
    match path.strip_prefix(HAZE) {
        Some(".vert") => return Ok(include_str!("../shader/glsl/lit.vert.glsl").to_string()),
        Some(".frag") => return Ok(include_str!("../shader/glsl/haze.frag.glsl").to_string()),
        _ => {}
    }
    match path.strip_prefix(LIT) {
        Some(".vert") => return Ok(include_str!("../shader/glsl/lit.vert.glsl").to_string()),
        Some(".frag") => return Ok(include_str!("../shader/glsl/lit.frag.glsl").to_string()),
        _ => {}
    }
    String::from_utf8(archive.read(path)?).with_context(|| format!("{path} is not valid UTF-8"))
}

/// What a layer's buffers are sized from: the size its chain draws at here, and the one it has in WE.
#[derive(Clone, Copy)]
struct Sizes {
    shown: (u32, u32),
    authored: (u32, u32),
}

/// How a pass's target is sized from the layer: its `fbos` entry's scale divides it, and a pass with no named target
/// draws at full size.
///
/// `fit` shrinks the layer until its longer side is no more than that, and rounds down: nine layers recorded in WE gave
/// 256x85 for 600x200 and 225x256 for 300x340, and one of 200x100 kept its size.
#[derive(Clone, Copy)]
struct Shrink {
    scale: f32,
    fit: Option<u32>,
}

impl Shrink {
    fn of(definition: &EffectDefinition, target: Option<&str>) -> Self {
        let fbo = target.and_then(|name| definition.fbos.iter().find(|fbo| fbo.name == name));
        Shrink { scale: fbo.map_or(1.0, |fbo| fbo.scale), fit: fbo.and_then(|fbo| fbo.fit).filter(|&fit| fit > 0) }
    }

    fn applied(self, sizes: Sizes) -> (u32, u32) {
        let (width, height) = sizes.shown;
        if let Some(fit) = self.fit {
            let (width, height) = sizes.authored;
            let longer = width.max(height).max(fit);
            return ((width * fit / longer).max(1), (height * fit / longer).max(1));
        }
        if !self.scale.is_finite() || self.scale <= 1.0 {
            return (width, height);
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "canvas dimensions divided by a scale of 2 or 4, floored at 1"
        )]
        let divide = |size: u32| ((size as f32 / self.scale).round() as u32).max(1);
        (divide(width), divide(height))
    }
}

/// The pixel size a pass renders at.
fn target_size(definition: &EffectDefinition, target: Option<&str>, sizes: Sizes) -> (u32, u32) {
    Shrink::of(definition, target).applied(sizes)
}

/// What a pass's target holds. `cursorripple` counts on 8 bits: they stop its waves at 0. A fluid's speeds are signed, and
/// need floats in any scene.
fn target_format(definition: &EffectDefinition, target: Option<&str>, format: pass::Format) -> pass::Format {
    let fbo = target.and_then(|name| definition.fbos.iter().find(|fbo| fbo.name == name));
    match fbo.and_then(|fbo| fbo.format.as_deref()) {
        Some("rgba8888") => pass::Format::Ldr,
        Some(name) if name.ends_with('f') => pass::Format::Hdr,
        _ => format,
    }
}

/// The pass an image layer's own material asks for, as an effect to run before the layer's others, when it is more than
/// drawing the image: 2886448075 waves its picture with the stock `flag` shader and has four workshop kin tinting theirs
/// (2258972713, 2549887469, 2951644984, 3302432630). Everything else in the library is a `genericimage`.
pub fn own_material(archive: &mut Archive, object: &model::Object) -> Option<(EffectDefinition, Effect)> {
    let path = object.image.as_deref()?;
    if path == crate::scene::light::HAZE {
        let pass = model::EffectPass { constantshadervalues: serde_json::Map::default(), combos: serde_json::Map::default(), textures: Vec::new(), usertextures: Vec::new() };
        return Some(only(HAZE.to_string(), pass));
    }
    if !archive.contains(path) {
        return None;
    }
    let model: model::Model = crate::json::from_slice(&archive.read(path).ok()?).ok()?;
    if model.puppet.is_some() || model.solidlayer || !archive.contains(&model.material) {
        return None;
    }
    let material: Material = crate::json::from_slice(&archive.read(&model.material).ok()?).ok()?;
    let pass = material.passes.into_iter().next().filter(|pass| object.lit.is_some() || has_own_shader(&pass.shader))?;
    let mut textures = pass.textures;
    // Slot 0 is the image, which the chain feeds in.
    if let Some(image) = textures.first_mut() {
        *image = None;
    }
    // A value the user or a script can change is written with what it is now under `value`.
    let constantshadervalues = pass
        .constantshadervalues
        .into_iter()
        .map(|(key, value)| (key, value.get("value").cloned().unwrap_or(value)))
        .collect();
    Some(only(model.material, model::EffectPass { constantshadervalues, combos: pass.combos, textures, usertextures: Vec::new() }))
}

/// An effect of one pass with this material.
fn only(material: String, pass: model::EffectPass) -> (EffectDefinition, Effect) {
    let drawn = model::EffectDefinitionPass { material: Some(material), command: None, source: None, target: None, bind: Vec::new(), conditions: Vec::new() };
    let definition = EffectDefinition { passes: vec![drawn], fbos: Vec::new() };
    (definition, Effect { name: String::new(), file: String::new(), visible: true, passes: vec![pass] })
}

/// The combo values one pass compiles with, the same for both of its stages.
///
/// A combo's `[COMBO]` default is usually declared in one stage (typically the fragment) but governs both.
/// `godrays_downsample2` keeps `v_NoiseTexCoord` under `#if NOISE == 1` in the vertex shader too, yet only its fragment
/// carries the `NOISE default:1` line — so without merging the pair's defaults the vertex stage defaults NOISE to 0,
/// never writes the varying, and the program fails to link. Hence the union of both stages' defaults.
fn chosen_combos(vertex: &Declarations, fragment: &Declarations, pass: &model::EffectPass) -> BTreeMap<String, i64> {
    let mut combos = annotations::combo_defaults(vertex);
    combos.extend(annotations::combo_defaults(fragment));
    combos.extend(bind::texture_combos(fragment, &pass.textures));
    combos.extend(bind::texture_combos(vertex, &pass.textures));
    // The wallpaper's own choices win over both.
    combos.extend(pass.combos.iter().filter_map(|(name, value)| Some((name.clone(), value.as_i64()?))));
    combos
}

fn has_own_shader(shader: &str) -> bool {
    !shader.is_empty() && !shader.starts_with("genericimage") && !shader.starts_with("solid")
}

/// A texture and its size.
type SizedTexture = (glow::Texture, (u32, u32));

/// An effect's own render targets as they stand before any pass has written them: empty.
///
/// `cursorripple` opens by reading the buffer its second pass writes, last frame's ripples. With no such binding the
/// slot fell back to the chain's image, and 2886448075's flag was bent by its own picture.
fn blank_targets(
    gl: &glow::Context,
    definition: &EffectDefinition,
    sizes: Sizes,
) -> Result<HashMap<String, SizedTexture>> {
    if definition.fbos.is_empty() {
        return Ok(HashMap::new());
    }
    let blank = pass::upload_texture(gl, &RgbaImage::new(1, 1))?;
    let size = |name: &str| target_size(definition, Some(name), sizes);
    Ok(definition.fbos.iter().map(|fbo| (fbo.name.clone(), (blank, size(&fbo.name)))).collect())
}

/// A buffer for each target of an effect that a `copy` fills for the next frame.
fn kept_targets(
    gl: &glow::Context,
    definition: &EffectDefinition,
    sizes: Sizes,
    format: pass::Format,
) -> Result<HashMap<String, pass::Target>> {
    let names = definition.passes.iter().filter(|pass| pass.command.as_deref() == Some("copy")).filter_map(|pass| pass.target.as_ref());
    names.map(|name| Ok((name.clone(), kept_target(gl, definition, name, sizes, format)?))).collect()
}

/// An empty buffer of the size and format of an effect's target `name`.
fn kept_target(
    gl: &glow::Context,
    definition: &EffectDefinition,
    name: &str,
    sizes: Sizes,
    format: pass::Format,
) -> Result<pass::Target> {
    let (width, height) = target_size(definition, Some(name), sizes);
    let target = pass::Target::with_format(gl, width, height, target_format(definition, Some(name), format))?;
    pass::clear_target(gl, &target, [0.0; 4]);
    Ok(target)
}

/// A buffer for each target of `carried_over`: its name, whose picture it takes, and the buffer.
fn carried_targets(
    gl: &glow::Context,
    definition: &EffectDefinition,
    settings: &[model::EffectPass],
    sizes: Sizes,
    format: pass::Format,
) -> Result<Vec<(String, String, pass::Target)>> {
    let carried = carried_over(definition, settings).into_iter();
    carried.map(|(name, from)| kept_target(gl, definition, &name, sizes, format).map(|target| (name, from, target))).collect()
}

/// The targets an effect reads before it has drawn them, which are therefore last frame's, and the target that then held
/// each: itself, unless a `swap` made the two trade places.
fn carried_over(definition: &EffectDefinition, settings: &[model::EffectPass]) -> Vec<(String, String)> {
    let copied = |name: &str| {
        definition.passes.iter().any(|pass| pass.command.as_deref() == Some("copy") && pass.target.as_deref() == Some(name))
    };
    let mut drawn: HashSet<&str> = HashSet::new();
    let mut early: Vec<&str> = Vec::new();
    let mut held: HashMap<&str, &str> = definition.fbos.iter().map(|fbo| (fbo.name.as_str(), fbo.name.as_str())).collect();
    for pass in definition.passes.iter().filter(|pass| pass.runs(settings)) {
        if let (Some("swap"), Some(one), Some(other)) = (pass.command.as_deref(), pass.source.as_deref(), pass.target.as_deref()) {
            let (first, second) = (held.get(one).copied().unwrap_or(one), held.get(other).copied().unwrap_or(other));
            held.extend([(one, second), (other, first)]);
            continue;
        }
        for name in pass.bind.iter().map(|bind| bind.name.as_str()) {
            if held.contains_key(name) && !drawn.contains(name) && !early.contains(&name) && !copied(name) {
                early.push(name);
            }
        }
        drawn.extend(pass.target.as_deref());
    }
    early.into_iter().map(|name| (name.to_string(), held[name].to_string())).filter(|(_, from)| drawn.contains(from.as_str())).collect()
}

/// Have the pass that last drew the target `from` leave a copy in `keep` when it has.
fn put_aside(passes: &mut [CompiledPass], named: &HashMap<String, SizedTexture>, from: &str, keep: Option<pass::Target>) {
    let Some(&(source, _)) = named.get(from) else { return };
    if let Some(pass) = passes.iter_mut().rfind(|pass| pass.target.texture == source) {
        pass.keep = keep;
    }
}

/// Resolve a pass's `bind` list into sampler slots. `previous` is the image the
/// effect was handed; every other name is one of the effect's own render
/// targets, which an earlier pass in the same effect has already written.
/// Each comes with the size WE's has, which is what `g_TextureNResolution` says.
fn bound_slots(
    binds: &[EffectBind],
    effect_input: (glow::Texture, (u32, u32)),
    named: &HashMap<String, (glow::Texture, (u32, u32))>,
    size: impl Fn(&str) -> (u32, u32),
) -> HashMap<usize, (glow::Texture, (u32, u32))> {
    binds
        .iter()
        .filter_map(|bind| {
            let source = if bind.name == "previous" {
                effect_input
            } else {
                (named.get(&bind.name)?.0, size(&bind.name))
            };
            Some((bind.index, source))
        })
        .collect()
}

/// Bind every sampler the fragment shader declares: the pass's own `bind` list
/// first, then slot 0 as the chain's running result, then the pass's
/// `textures[]` — indexed by slot number — or the sampler's annotation default.
///
/// Returns the bound textures alongside the `g_TextureNResolution` uniform
/// each one implies — `(width, height, width, height)`, since nothing here
/// packs textures into an atlas, the one case Wallpaper Engine uses the two
/// halves of that vector to tell apart. A texture derived from the layer
/// reports its size in WE's texels (`texel_scale`); a file reports its own.
/// Bound textures, and the `g_TextureNResolution` floats they imply.
/// The pass's samplers, their resolutions, and where its mask (`g_Texture1`) is non-zero when asked for.
type BoundTextures = (Vec<(String, PassTexture)>, Vec<(String, Vec<f32>)>, Option<Support>);

fn resolve_textures(
    gl: &glow::Context,
    archive: &mut Archive,
    declarations: &Declarations,
    pass: &model::EffectPass,
    bound_slots: &HashMap<usize, (glow::Texture, (u32, u32))>,
    current: (glow::Texture, (u32, u32)),
    base: ChainBase,
) -> Result<BoundTextures> {
    let texel_scale = base.texel_scale;
    let mut bound = Vec::new();
    let mut resolutions = Vec::new();
    let mut mask = None;

    for uniform in declarations.uniforms.iter().filter(|uniform| uniform.kind == "sampler2D") {
        let Some(slot) = uniform.name.strip_prefix("g_Texture").and_then(|n| n.parse::<usize>().ok()) else {
            continue;
        };

        let name = pass.textures.get(slot).and_then(Option::as_deref);
        let (texture, size, scale) = if let Some(&(texture, size)) = bound_slots.get(&slot) {
            (PassTexture::Fixed(texture), size, (1.0, 1.0))
        } else if slot == 0 {
            (PassTexture::Fixed(current.0), current.1, texel_scale)
        } else if let Some(id) = name.and_then(layer_composite_id).filter(|&id| id != base.object.id) {
            (PassTexture::Layer(id), base.image.dimensions(), texel_scale)
        } else if name.is_some_and(is_layer_composite_target) {
            (PassTexture::LayerBase, base.image.dimensions(), texel_scale)
        } else {
            let name = name.filter(|name| !is_render_target(name));
            let (texture, size, support) =
                resolve_slot_texture(gl, archive, name, uniform.default.as_ref(), slot == 1)?;
            let cover = pass.cover(slot);
            if slot == 1 && cover.is_none() {
                mask = support;
            }
            (cover.map_or(PassTexture::Fixed(texture), |which| PassTexture::Cover(which, (texture, size))), size, (1.0, 1.0))
        };

        bound.push((uniform.name.clone(), texture));
        #[expect(clippy::cast_precision_loss, reason = "texture dimensions, nowhere near f32's 2^24 exact range")]
        let (w, h) = ((size.0 as f32 * scale.0).round(), (size.1 as f32 * scale.1).round());
        resolutions.push((format!("{}Resolution", uniform.name), vec![w, h, w, h]));
    }

    Ok((bound, resolutions, mask))
}

/// Compile a pass as written, or failing that with its HLSL-only forms rewritten, no more than it takes: most
/// want only the builtins loosened, which cannot change what a line means. The first error is the one kept.
fn compile_or_repair(gl: &glow::Context, vertex: &str, fragment: &str) -> Result<pass::Program> {
    use crate::shader::hlsl::loose_builtins;

    let compiled = pass::compile_program(gl, vertex, fragment);
    compiled.or_else(|error| pass::compile_program(gl, &loose_builtins(vertex), &loose_builtins(fragment)).map_err(|_| error)).or_else(|error| {
        let (vertex, fragment) = (crate::shader::hlsl::repair(vertex), crate::shader::hlsl::repair(fragment));
        pass::compile_program(gl, &vertex, &fragment).map_err(|still| {
            // `SIMULATE_TRACE`: what the repaired pass fails on; the line numbers are into this source.
            if std::env::var_os("SIMULATE_TRACE").is_some() {
                eprintln!("    a repaired pass did not compile either: {still:#}");
                for (stage, source) in [("vertex", &vertex), ("fragment", &fragment)] {
                    eprintln!("    {stage} source of a pass that did not compile:");
                    for (number, line) in source.lines().enumerate() {
                        eprintln!("    {:4}| {line}", number + 1);
                    }
                }
            }
            error
        })
    })
}

/// However a slot reached the chain's own upload of the layer image — slot 0 of the first pass, or
/// a `previous` bind like `godrays_combine`'s — it has to follow a puppet's per-frame re-feed.
fn follow_layer_base(textures: &mut [(String, PassTexture)], base_texture: glow::Texture) {
    for (_, texture) in textures {
        if matches!(texture, PassTexture::Fixed(handle) if *handle == base_texture) {
            *texture = PassTexture::LayerBase;
        }
    }
}

/// Mark the slots that read what the last frame put aside.
fn follow_history(textures: &mut [(String, PassTexture)], history: &[glow::Texture]) {
    for (_, texture) in textures {
        if let PassTexture::Fixed(handle) = *texture
            && history.contains(&handle)
        {
            *texture = PassTexture::History(handle);
        }
    }
}

/// A `_rt_*` name is one of Wallpaper Engine's runtime render targets, not a
/// file in the package — reading it as one is what used to drop a whole
/// layer's chain.
pub fn is_render_target(name: &str) -> bool {
    name.starts_with("_rt_")
}

/// `_rt_imageLayerComposite_<id>_<slot>` is the layer's own image as it
/// entered the effect chain. A `godrays`/`shine` chain's final `*_combine`
/// pass samples it as the albedo it blends its rays back over, so without it
/// the layer loses every effect it has.
fn is_layer_composite_target(name: &str) -> bool {
    name.starts_with("_rt_imageLayerComposite")
}

/// The object id in `_rt_imageLayerComposite_<id>_<slot>`.
pub fn layer_composite_id(name: &str) -> Option<i64> {
    name.strip_prefix("_rt_imageLayerComposite_")?.split('_').next()?.parse().ok()
}

/// One slot's texture, its size, and where its red channel is non-zero when asked for.
type SlotTexture = (glow::Texture, (u32, u32), Option<Support>);

/// Load and upload one texture slot: the scene's own mask/map texture when
/// the pass names one, or a synthesized stand-in for the shader's default.
fn resolve_slot_texture(
    gl: &glow::Context,
    archive: &mut Archive,
    name: Option<&str>,
    default: Option<&Value>,
    want_support: bool,
) -> Result<SlotTexture> {
    if let Some(name) = name {
        // A pass may positionally name an engine builtin (`util/white`,
        // `util/noflow`, `util/noise`, ...); those ship with Wallpaper Engine,
        // not the package, so synthesize them rather than reading them.
        if let Some(solid) = builtin_solid(name) {
            let support = (solid[0] > 0).then_some([0.0, 0.0, 1.0, 1.0]);
            return Ok((pass::solid_texture(gl, solid)?, (1, 1), Some(support)));
        }
        if let Some(noise) = stock_noise(archive, name).or_else(|| builtin_noise(name)) {
            let size = (noise.width(), noise.height());
            return Ok((pass::upload_repeating_texture(gl, &noise)?, size, None));
        }

        return upload_file(gl, &read_texture(archive, name)?, want_support);
    }

    let default_name = default.and_then(Value::as_str);
    if let Some(noise) = default_name.and_then(|name| stock_noise(archive, name).or_else(|| builtin_noise(name))) {
        let size = (noise.width(), noise.height());
        return Ok((pass::upload_repeating_texture(gl, &noise)?, size, None));
    }
    // A stock default such as `lightshafts`' `gradient/gradient_iridescent` is a real file in WE's assets; as a
    // black stand-in it coloured every ray black, which drew the shafts as a dark veil (3409595232).
    if let Some(decoded) = default_name.filter(|name| builtin_solid(name).is_none()).and_then(|name| read_texture(archive, name).ok()) {
        return upload_file(gl, &decoded, want_support);
    }
    let builtin = default_name.and_then(builtin_solid).unwrap_or([0, 0, 0, 255]);
    let support = (builtin[0] > 0).then_some([0.0, 0.0, 1.0, 1.0]);
    Ok((pass::solid_texture(gl, builtin)?, (1, 1), Some(support)))
}

/// A texture file on the GPU, wrapping or clamping as it asks: 2886448075's flag scrolls a fold map for ever, and
/// clamped, the folds slid off and left it flat.
fn upload_file(gl: &glow::Context, (image, repeats): &(RgbaImage, bool), want_support: bool) -> Result<SlotTexture> {
    let texture = if *repeats { pass::upload_repeating_texture(gl, image)? } else { pass::upload_texture(gl, image)? };
    Ok((texture, image.dimensions(), want_support.then(|| red_support(image))))
}

/// `materials/<name>.tex`, from the package or else WE's assets, decoded, and whether it repeats past its edges.
pub fn read_texture(archive: &mut Archive, name: &str) -> Result<(RgbaImage, bool)> {
    let texture_path = format!("materials/{name}.tex");
    let bytes = archive.read(&texture_path).with_context(|| format!("reading {texture_path}"))?;
    let tex = crate::tex::parse_bytes(&bytes).with_context(|| format!("parsing {texture_path}"))?;
    let mipmap = crate::tex::largest_mipmap(&tex)?;
    let image = crate::tex::decode_rgba(&tex, mipmap).with_context(|| format!("decoding {texture_path}"))?;
    Ok((image, tex.repeats()))
}

/// Every non-sampler uniform's value, ready for `pass::DrawCall.floats`.
/// Every float uniform a material key feeds, as `(key, uniform)`.
fn material_uniforms(vertex: &Declarations, fragment: &Declarations) -> Vec<(String, String)> {
    vertex
        .uniforms
        .iter()
        .chain(&fragment.uniforms)
        .filter(|uniform| uniform.kind.starts_with("float") || uniform.kind.starts_with("vec"))
        .filter_map(|uniform| Some((uniform.material.clone()?, uniform.name.clone())))
        .collect()
}

/// `SIMULATE_TRACE`: each pass's target and the resolutions it was told.
fn trace_pass(stem: &str, (width, height): (u32, u32), floats: &[(String, Vec<f32>)]) {
    if std::env::var_os("SIMULATE_TRACE").is_none() {
        return;
    }
    let bound: Vec<String> = floats
        .iter()
        .filter(|(name, _)| name.ends_with("Resolution"))
        .map(|(name, value)| format!("{name}={:?}", value.get(..2).unwrap_or(value)))
        .collect();
    eprintln!("    pass {stem} target {width}x{height}  {}", bound.join(" "));
}

fn uniform_floats(declarations: &Declarations, material: &serde_json::Map<String, Value>) -> Vec<(String, Vec<f32>)> {
    bind::resolve(declarations, material)
        .into_iter()
        .filter_map(|(name, value)| value.as_floats().map(|floats| (name, floats)))
        .collect()
}

fn uniform_ints(declarations: &Declarations, material: &serde_json::Map<String, Value>) -> Vec<(String, i32)> {
    bind::resolve(declarations, material)
        .into_iter()
        .filter_map(|(name, value)| match value {
            UniformValue::Int(int) => Some((name, int)),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stock image shaders draw the texture as it is, which the layer's upload already does; anything else is a
    /// pass of its own.
    #[test]
    fn only_a_shader_of_its_own_makes_a_layer_run_one() {
        assert!(["flag", "tint", "workshop/123/ribbon"].into_iter().all(has_own_shader));
        assert!(!["", "genericimage", "genericimage4", "solidlayer", "solid"].into_iter().any(has_own_shader));
    }

    /// A mask's support widens by a texel for bilinear reach and lands in target pixels a pixel wider still;
    /// an all-black mask is nowhere, which makes its pass a pure copy.
    #[test]
    fn light_shafts_reach_as_far_as_their_points() {
        let points = |points: [[f32; 2]; 4]| -> Vec<(String, Vec<f32>)> {
            points.iter().enumerate().map(|(index, point)| (format!("g_Point{index}"), point.to_vec())).collect()
        };
        // 3291326967's, all inside, and 3497488774's, whose farthest is 1.496 from the centre.
        let inside = shaft_spread(&points([[0.4, 0.25], [0.6, 0.25], [0.8, 0.8], [0.2, 0.8]]));
        assert!((inside - 1.0).abs() < 1e-6);
        let outside = shaft_spread(&points([[-0.666, 0.891], [-0.344, -0.568], [1.996, 0.623], [0.572, 0.988]]));
        assert!((outside - 2.992).abs() < 1e-3);
    }

    #[test]
    fn only_a_shader_that_moves_the_quad_wants_layer_units() {
        let shader = |mode: i64| {
            format!(
                "#version 330 core\n#define MODE {mode}\nin vec3 a_Position;\nuniform mat4 g_ModelViewProjectionMatrix;\n\
                 void main() {{\nvec3 position = a_Position;\n#if MODE == 1\nposition.xy = applyFx(position.xy);\n#endif\n\
                 gl_Position = g_ModelViewProjectionMatrix * vec4(position, 1.0);\n}}\n"
            )
        };
        // `transform`, by vertex and by texture coordinate.
        assert!(moves_corners(&shader(1)));
        assert!(!moves_corners(&shader(0)));
    }

    #[test]
    fn a_mask_region_covers_its_red_texels_and_their_bilinear_reach() {
        let mut mask = RgbaImage::new(64, 32);
        mask.put_pixel(10, 20, image::Rgba([255, 0, 0, 255]));
        mask.put_pixel(30, 25, image::Rgba([1, 0, 0, 255]));
        let support = red_support(&mask);
        assert_eq!(region_of(support, (128, 64)), [17, 37, 65, 55]);
        assert_eq!(red_support(&RgbaImage::new(8, 8)), None);
        assert_eq!(region_of(None, (200, 100)), [0, 0, 0, 0]);
    }

    #[test]
    fn an_empty_region_adds_nothing_to_a_union() {
        assert_eq!(union([0, 0, 0, 0], [5, 6, 7, 8]), [5, 6, 7, 8]);
        assert_eq!(union([5, 6, 7, 8], [0, 0, 0, 0]), [5, 6, 7, 8]);
        assert_eq!(union([5, 6, 7, 8], [1, 9, 6, 10]), [1, 6, 7, 10]);
    }

    /// Only the stock shapes qualify, and only with the mask on and no binds re-routing the input.
    #[test]
    fn only_a_masked_stock_waterwaves_or_twirl_copies_outside_its_mask() {
        let waterwaves = "texCoord += val1 * s1 * offset * strength * mask;\ngl_FragColor = texSample2D(g_Texture0, texCoord);";
        let masked = BTreeMap::from([("MASK".to_string(), 1)]);
        let unmasked = BTreeMap::from([("MASK".to_string(), 0)]);
        assert!(identity_outside_mask("shaders/effects/waterwaves", waterwaves, &masked, &[]));
        assert!(!identity_outside_mask("shaders/effects/waterwaves", waterwaves, &unmasked, &[]));
        assert!(!identity_outside_mask("shaders/effects/waterwaves", "gl_FragColor = vec4(1.0);", &masked, &[]));
        assert!(!identity_outside_mask("shaders/effects/blur", waterwaves, &masked, &[]));
    }

    #[test]
    fn a_previous_bind_to_the_layer_image_follows_the_refeed() {
        let base = glow::NativeTexture(std::num::NonZeroU32::MIN);
        let other = glow::NativeTexture(std::num::NonZeroU32::MAX);
        // godrays_combine: slot 0 is the blurred rays, slot 1 the `previous` bind to the layer image
        let mut textures = vec![
            ("g_Texture0".to_string(), PassTexture::Fixed(other)),
            ("g_Texture1".to_string(), PassTexture::Fixed(base)),
        ];
        follow_layer_base(&mut textures, base);
        assert!(matches!(textures[0].1, PassTexture::Fixed(handle) if handle == other));
        assert!(matches!(textures[1].1, PassTexture::LayerBase));
    }

    #[test]
    fn builtin_noise_matches_only_the_known_names() {
        assert!(builtin_noise("util/noise").is_some());
        assert!(builtin_noise("util/clouds_256").is_some());
        assert!(builtin_noise("util/noflow").is_none());
        assert!(builtin_noise("masks/pulse_mask").is_none());
    }

    #[test]
    fn the_noise_field_is_periodic_so_repeat_sampling_has_no_seam() {
        let perlin = Perlin::new(1);
        for step in 0..16 {
            let angle = f64::from(step) / 16.0 * TAU;
            // One full turn brings the torus sample back exactly.
            assert!((noise_sample(&perlin, angle, 0.3) - noise_sample(&perlin, angle + TAU, 0.3)).abs() < 1e-9);
            assert!((noise_sample(&perlin, 0.7, angle) - noise_sample(&perlin, 0.7, angle + TAU)).abs() < 1e-9);
        }
    }

    #[test]
    fn the_synthesized_noise_texture_is_not_flat() {
        let texture = build_noise_texture();
        let first = texture.get_pixel(0, 0).0[0];
        assert!(texture.pixels().any(|pixel| pixel.0[0] != first), "noise texture has no variation");
    }

    /// `fluidsimulation` in small: speeds read before they are drawn, a pressure of its own, and a swap at the end.
    const FLUID: &str = r#"{"fbos":[{"name":"a","fit":256,"format":"rg1616f"},{"name":"b","fit":256,"format":"rg1616f"},
        {"name":"p","fit":256,"format":"r16f"},{"name":"n","scale":2,"format":"rgba8888"}],
        "passes":[{"material":"m","target":"b","bind":[{"name":"a","index":0}]},
        {"material":"m","target":"p","bind":[{"name":"p","index":0},{"name":"b","index":1}]},
        {"material":"m","target":"n","bind":[{"name":"n","index":0}],"conditions":[{"LIGHTING":1}]},
        {"material":"m","bind":[{"name":"b","index":0},{"name":"previous","index":1}]},
        {"command":"swap","source":"a","target":"b"}]}"#;

    #[test]
    fn a_target_read_before_it_is_drawn_is_last_frames_after_the_swap() {
        let definition: EffectDefinition = serde_json::from_str(FLUID).expect("an effect");
        let pair = |one: &str, other: &str| (one.to_string(), other.to_string());
        assert_eq!(carried_over(&definition, &[]), [pair("a", "b"), pair("p", "p")]);
        let lit: model::EffectPass = serde_json::from_str(r#"{"combos":{"LIGHTING":1}}"#).expect("a pass");
        assert_eq!(carried_over(&definition, &[lit]), [pair("a", "b"), pair("p", "p"), pair("n", "n")]);
    }

    #[test]
    fn a_fitted_target_only_shrinks_and_rounds_down() {
        let definition: EffectDefinition = serde_json::from_str(FLUID).expect("an effect");
        let size = |width, height| target_size(&definition, Some("a"), Sizes { shown: (9, 9), authored: (width, height) });
        assert_eq!([size(600, 200), size(300, 340), size(200, 100)], [(256, 85), (225, 256), (200, 100)]);
        assert_eq!(target_format(&definition, Some("a"), pass::Format::Ldr), pass::Format::Hdr);
        assert_eq!(target_format(&definition, Some("n"), pass::Format::Hdr), pass::Format::Ldr);
    }
}
