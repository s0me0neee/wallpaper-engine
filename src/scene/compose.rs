//! Flattening a scene's image layers into a single still.
//!
//! This is the base composite: every visible image layer decoded, scaled and
//! alpha-blended in file order. It deliberately does *not* run the effect
//! shaders or particle systems — those need the renderer. Puppet-warp layers
//! *are* deformed here (at `time`, or the bind pose when the caller passes 0),
//! since the warp produces the layer image the effect chain then runs over.
//! What it produces is the wallpaper with nothing else moving, and it reports
//! precisely what it left out.

use super::model::{
    self, Blend, Material, Model, Object, Orthographic, Scene, Vec3, base_blend, base_texture,
    is_image, is_particle, is_sound, is_text,
};
use super::puppet::ClipPose;
use super::{particle, puppet, text, video};
use crate::export::ffmpeg::Source;
use crate::{export::Resolution, pkg::Archive, render::bloom, tex};
use anyhow::{Context, Result, bail};
use glam::{Mat3, Mat4, Vec2, Vec3 as GVec3};
use rayon::prelude::*;
use image::{Rgba, RgbaImage, imageops};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A finished still, plus what could not be represented in it.
pub struct Composite {
    pub image: RgbaImage,
    /// Things the renderer would have drawn and we did not, in the order the
    /// scene lists them. Empty means the still is complete.
    pub omissions: Vec<String>,
}

/// One visible image layer, decoded, scaled to its on-canvas pixel extent and
/// tinted — plus where its top-left corner lands in the output.
///
/// This is the point `scene::render` takes over: it runs the layer's own
/// effect chain over `image` before the layers are flattened together, where
/// `compose::render` just overlays them as they are.
pub struct PreparedLayer<'a> {
    pub object: &'a Object,
    pub image: RgbaImage,
    pub left: i64,
    pub top: i64,
    /// How this layer combines with the layers already drawn beneath it.
    pub blend: Blend,
    /// True when a puppet-warp deformation produced `image`.
    pub warped: bool,
    /// Set when a warp was attempted but failed; the layer falls back to its
    /// flat texture and this is surfaced as an omission.
    pub warp_error: Option<String>,
    /// True for a composition layer, whose `image` is an empty placeholder:
    /// its real input is whatever the frame already holds under `rect`, which
    /// only a compositor that keeps the frame on the GPU can supply.
    pub composition: bool,
    /// See `StaticImage::texel_scale`.
    pub texel_scale: (f32, f32),
    /// Roll about the layer's own centre, in radians — `Anchor::roll`.
    pub roll: f32,
    /// See `StaticImage::flip`. A puppet's raster is turned already.
    pub flip: (bool, bool),
    /// For a puppet with effects, whose chain runs before the warp.
    pub warp: Option<Box<Unwarped>>,
}

/// A puppet's `chain_base`, its texel scale, and the mesh that draws what the chain makes of it.
pub struct Unwarped {
    pub image: RgbaImage,
    pub texel_scale: (f32, f32),
    pub warp: Warp,
}

/// A scene resolved as far as a plain flatten can take it: the output canvas
/// size, its background fill, every visible image layer prepared in draw
/// order, and the notes for whatever still cannot be represented.
pub struct Layered<'a> {
    pub width: u32,
    pub height: u32,
    pub background: Rgba<u8>,
    pub layers: Vec<PreparedLayer<'a>>,
    pub omissions: Vec<String>,
    /// See `StaticScene::sources`.
    pub sources: HashSet<i64>,
}

/// A scene's time-independent groundwork: every layer's pixels decoded, every
/// puppet mesh parsed, every particle placement resolved. The live simulator
/// builds this once when the window opens and calls `animate` every frame;
/// `prepare` (and the still exporter under it) runs both back to back.
pub struct StaticScene<'a> {
    pub width: u32,
    pub height: u32,
    pub background: Rgba<u8>,
    /// Scene-wide bloom over the finished frame, when `general.bloom` is on —
    /// scene state like the background, not a property of any one layer.
    pub bloom: Option<bloom::Settings>,
    /// `general.hdr`: render every target in floating point.
    pub hdr: bool,
    /// `general.zoom`: the camera's magnification about the canvas centre,
    /// applied to the finished frame. 1.0 for all of the corpus but
    /// `scene_example8`, which zooms 1.03.
    pub zoom: f32,
    pub items: Vec<StaticItem<'a>>,
    pub omissions: Vec<String>,
    /// A Wallpaper Engine asset tree to resolve stock textures and fonts from,
    /// kept so `animate` re-simulates particles against the same sprites
    /// `prepare_static` resolved them with.
    pub assets: Option<PathBuf>,
    /// Hidden objects prepared only because a visible layer's chain samples them
    /// (`_rt_imageLayerComposite_<id>`), or because the scene's scripts may show them: rendered, and
    /// composited only when a script makes them visible.
    pub sources: HashSet<i64>,
    /// Scene units to output pixels, for moving a layer a script moves.
    /// The scene is laid out in space: every layer but the full-screen ones is a rectangle about the middle of the canvas,
    /// in its own units, that stands wherever its object does.
    pub spatial: bool,
    /// `Anchor::slant` of each object, for a compositor that can lean a layer.
    pub slants: Vec<f32>,
    pub view: View,
}

/// How scene units map to output pixels.
#[derive(Clone, Copy)]
pub struct View {
    pub px_per_unit: f32,
    /// The scene's origin, its bottom left, in output pixels.
    pub origin_px: (f32, f32),
}

impl View {
    fn of(canvas: &Canvas) -> Self {
        View { px_per_unit: canvas.scale, origin_px: to_pixels(canvas, 0.0, 0.0) }
    }

    /// `center`, the middle of a layer's rectangle in output pixels, after the layer's anchor went from `base` to
    /// `now`. The layer scales and turns about its origin, which need not be its middle: a progress bar aligned
    /// `left` grows to the right, and text hangs off to one side.
    pub fn follow(self, center: (f32, f32), base: &Anchor, now: &Anchor, scale: (f32, f32)) -> (f32, f32) {
        let px = |anchor: &Anchor| {
            (self.origin_px.0 + anchor.origin.x * self.px_per_unit, self.origin_px.1 - anchor.origin.y * self.px_per_unit)
        };
        let (from, to) = (px(base), px(now));
        // Counter-clockwise on screen, in y-down pixels.
        let turn = |(x, y): (f32, f32), roll: f32| (x * roll.cos() + y * roll.sin(), y * roll.cos() - x * roll.sin());
        let own = turn((center.0 - from.0, center.1 - from.1), -base.roll);
        let (x, y) = turn((own.0 * scale.0, own.1 * scale.1), now.roll);
        (to.0 + x, to.1 + y)
    }
}

/// One scene object, resolved as far as time-independent work allows.
pub enum StaticItem<'a> {
    Image(StaticImage<'a>),
    Puppet(StaticPuppet<'a>),
    Particle(StaticParticle<'a>),
    /// A 3D model, drawn as it is.
    Model(StaticModel<'a>),
}

pub struct StaticModel<'a> {
    pub object: &'a Object,
    pub mesh: Arc<super::mesh::Mesh>,
    pub albedo: Option<(RgbaImage, bool)>,
    pub masks: Option<(RgbaImage, bool)>,
}

/// A plain image layer: texture already scaled to its on-canvas pixel extent
/// and tinted, so every frame draws it unchanged.
pub struct StaticImage<'a> {
    pub object: &'a Object,
    pub image: RgbaImage,
    pub left: i64,
    pub top: i64,
    /// Where the layer lands to a fraction of a pixel, as `(left, top, width, height)`, for `simulate` to draw it there.
    pub place: (f32, f32, f32, f32),
    pub blend: Blend,
    /// Set when this object *is* a puppet but its mesh failed to load, so it
    /// fell back to the flat texture — surfaced as an omission by `animate`.
    pub warp_error: Option<String>,
    /// See `PreparedLayer::composition`.
    pub composition: bool,
    /// Wallpaper Engine's effect texels per pixel of `image`. WE sizes a layer's
    /// effect buffers from its authored `size`, not the screen, and some shaders
    /// build coordinates from `g_TextureNResolution`, so a chain reports that size.
    pub texel_scale: (f32, f32),
    /// The mp4 of a video texture, which the live simulator plays in place of `image`.
    pub video: Option<Source>,
    /// Roll about the layer's own centre, in radians — `Anchor::roll`.
    pub roll: f32,
    /// Whether the finished layer is drawn mirrored, across and down (`flips`). `image` is not: effects run before it.
    pub flip: (bool, bool),
    /// For a layer with effects drawn at another size than WE runs them: its pixels at WE's effect resolution and
    /// their texel scale. `simulate` runs the chain over these and fits the result into the layer's rect, as WE does,
    /// rather than over `image` (ex8's 3x clouds: 4x the pixels through two blur passes).
    pub effect: Option<(RgbaImage, (f32, f32))>,
    /// A text layer's box, which `simulate` redraws a scripted string into.
    pub text: Option<text::Frame>,
}

/// Past this a side of an effect buffer is left at its size on screen: GL 3.3 promises textures no larger.
const WIDEST_EFFECT: f32 = 8192.0;

/// The size WE runs a layer's effects at, one texel for each the author drew it with, and the texel scale left at that
/// size, when it is well away from the layer's `pixels` on screen, parts of them included: rounded, 3494616159's 8192 texels
/// came to one more than fit. A 4K scene on a 1080p display runs them at twice the
/// pixels a side: shrunk first, 3307673833 and 3492627662 kept 0.4 to 0.7 of the fine detail WE shows.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "layer sides of at most a few thousand px, scaled and rounded"
)]
pub(super) fn effect_size(pixels: (f32, f32), texel_scale: (f32, f32)) -> Option<((u32, u32), (f32, f32))> {
    let axis = |side: f32, scale: f32| -> (u32, f32) {
        let authored = (side * scale).round().max(1.0);
        if authored > WIDEST_EFFECT {
            return (side.round().max(1.0) as u32, scale);
        }
        (authored as u32, side * scale / authored)
    };
    let ((width, scale_x), (height, scale_y)) = (axis(pixels.0, texel_scale.0), axis(pixels.1, texel_scale.1));
    // A second image is only worth keeping when it changes the chain's pixels by a quarter or more.
    let (chain, shown) = (width as f32 * height as f32, pixels.0 * pixels.1);
    (chain <= shown * 0.75 || chain >= shown * 1.25).then_some(((width, height), (scale_x, scale_y)))
}

/// A puppet-warp layer: the parsed mesh and everything `warp_frame` needs to
/// re-skin it at a new time without touching the archive again.
pub struct StaticPuppet<'a> {
    pub object: &'a Object,
    pub puppet: Arc<puppet::Puppet>,
    /// Source texture, untinted — the tint is re-applied after each raster.
    pub texture: RgbaImage,
    /// Rest-rectangle extent and top-left, in canvas pixels.
    pub rect_px: (f32, f32),
    pub rect_left: f32,
    pub rect_top: f32,
    /// How far past the rest rectangle the raster reaches on each side, in rectangles (`warp_margin`).
    pub margin: (f32, f32),
    /// See `StaticImage::texel_scale`.
    pub texel_scale: (f32, f32),
    /// Which way each fresh raster is turned (`flips`).
    pub flip: (bool, bool),
    pub blend: Blend,
    /// Roll about the layer's own centre, in radians — `Anchor::roll`.
    pub roll: f32,
}

/// A particle system: its resolved placement and preset path, re-simulated
/// each frame.
pub struct StaticParticle<'a> {
    pub object: &'a Object,
    pub preset_path: String,
    pub place: particle::Placement,
    pub blend: Blend,
}

/// The visible rectangle, in scene units.
///
/// The camera in `scene.json` is the editor's saved viewport, not the render
/// view: both sample wallpapers place their background layer at exactly
/// `(width/2, height/2)` with exactly the projection's extent, which only
/// lines up if the visible rectangle is `(0,0)..(width,height)`. Honouring
/// `camera.eye` instead would slide one sample half a screen off-centre.
struct Canvas {
    ortho: Orthographic,
    /// Output pixels per scene unit.
    scale: f32,
    width: u32,
    height: u32,
    /// Top-left of the render target within the scaled canvas. Non-zero only
    /// under `Framing::Cover`, where the target is a crop of the canvas and
    /// everything outside it is never drawn.
    offset: (f32, f32),
}

/// How the render target relates to the authored canvas.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// The target *is* the canvas, scaled uniformly from the width. Anything
    /// the canvas does not fill is the caller's to letterbox. What `export`
    /// wants, and what a window wants.
    Whole,
    /// The target is a *crop* of the canvas, scaled to leave no edge of it
    /// uncovered. What a wallpaper wants: it has to reach every corner of a
    /// screen that is not the canvas's shape, and the part of the canvas that
    /// falls outside the screen is never rendered rather than rendered and
    /// thrown away.
    Cover,
}

fn canvas_for(ortho: Orthographic, resolution: Option<Resolution>, framing: Framing) -> Result<Canvas> {
    if ortho.width == 0 || ortho.height == 0 {
        bail!("scene has an empty {}x{} canvas", ortho.width, ortho.height);
    }

    let Some(target) = resolution else {
        return Ok(Canvas { ortho, scale: 1.0, width: ortho.width, height: ortho.height, offset: (0.0, 0.0) });
    };

    // Both sides are image dimensions, always far below f32's 2^24 exact-
    // integer range, so the conversion loses no precision in practice.
    #[expect(clippy::cast_precision_loss, reason = "image dimensions, nowhere near 2^24")]
    let (canvas_w, canvas_h, target_w, target_h) =
        (ortho.width as f32, ortho.height as f32, target.width as f32, target.height as f32);
    let (by_width, by_height) = (target_w / canvas_w, target_h / canvas_h);

    let (scale, offset) = match framing {
        // Uniform scale from the width; a request with a different aspect
        // ratio letterboxes rather than stretching the art. One of the canvas's
        // own, but for the rounding to whole pixels, is covered instead, as WE
        // does: 3494616159's 8192x4606 is 1079.5 rows at 1920 across.
        Framing::Whole if (canvas_h * by_width - target_h).abs() >= 1.0 => (by_width, (0.0, 0.0)),
        // The looser of the two ratios is the one that leaves no edge short.
        // Whatever the scaled canvas then has beyond the target is off-screen,
        // split evenly between the two opposite edges.
        Framing::Whole | Framing::Cover => {
            let scale = by_width.max(by_height);
            (scale, ((canvas_w * scale - target_w) / 2.0, (canvas_h * scale - target_h) / 2.0))
        }
    };

    Ok(Canvas { ortho, scale, width: target.width, height: target.height, offset })
}

/// Scene units to output pixels.
///
/// Scene Y points up from the bottom edge; image rows go down. Getting this
/// backwards puts eyelashes at the character's feet, which is how it was
/// confirmed against the sample.
fn to_pixels(canvas: &Canvas, world_x: f32, world_y: f32) -> (f32, f32) {
    #[expect(clippy::cast_precision_loss, reason = "image dimensions, nowhere near 2^24")]
    let height = canvas.ortho.height as f32;
    (world_x * canvas.scale - canvas.offset.0, (height - world_y) * canvas.scale - canvas.offset.1)
}

/// The top-left, in output pixels, of an image layer `extent` scene units across: centred on its origin, or with
/// the edge its `alignment` names there. 3483152492's whole picture is one `topleft` layer at the canvas corner.
fn aligned_corner(canvas: &Canvas, object: &Object, anchor: &Anchor, (width, height): (f32, f32)) -> (f32, f32) {
    let alignment = object.alignment.as_deref().unwrap_or_default();
    let side = |negative: &str, positive: &str| match () {
        () if alignment.contains(negative) => 0.5,
        () if alignment.contains(positive) => -0.5,
        () => 0.0,
    };
    let x = side("left", "right") * width * anchor.scale.x.signum();
    let y = side("bottom", "top") * height * anchor.scale.y.signum();
    let (sin, cos) = anchor.roll.sin_cos();
    let x = x + anchor.slant * y;
    let (center_x, center_y) = (anchor.origin.x + x * cos - y * sin, anchor.origin.y + x * sin + y * cos);
    // The top edge is the one with the larger scene Y.
    to_pixels(canvas, center_x - width / 2.0, center_y + height / 2.0)
}

/// `StaticImage::texel_scale` for a layer drawn at `scale` times its authored
/// size: one authored texel covers `scale * canvas.scale` output pixels.
fn texel_scale(canvas: &Canvas, scale: (f32, f32)) -> (f32, f32) {
    let per_axis = |scale: f32| {
        let inverse = 1.0 / (scale * canvas.scale).abs();
        if inverse.is_finite() && inverse > 0.0 { inverse } else { 1.0 }
    };
    (per_axis(scale.0), per_axis(scale.1))
}

/// An object's base texture plus the two things the material tells us about
/// how to draw it: the model's puppet path (when it is a warp puppet) and the
/// pass's blend mode.
struct LayerTexture {
    image: RgbaImage,
    puppet: Option<String>,
    blend: Blend,
    /// The mp4 behind a video texture, whose first frame is `image`.
    video: Option<Source>,
}

fn first_frame(source: &Source, size: (u32, u32)) -> Result<RgbaImage> {
    video::frame_at(&mut video::open(source, size)?, 0.0)?.context("the video has no first frame")
}

/// Resolve an object's texture through the model and material indirection.
fn layer_texture(archive: &mut Archive, object: &Object) -> Result<Option<LayerTexture>> {
    if let Some(film) = &object.film {
        let image = first_frame(&film.source, film.size)?;
        return Ok(Some(LayerTexture { image, puppet: None, blend: Blend::Over, video: Some(film.source.clone()) }));
    }
    let Some(model_path) = object.image.as_deref() else {
        return Ok(None);
    };

    let model: Model = crate::json::from_slice(&archive.read(model_path)?)
        .with_context(|| format!("parsing {model_path}"))?;

    let material: Material = crate::json::from_slice(&archive.read(&model.material)?)
        .with_context(|| format!("parsing {}", model.material))?;

    let Some(name) = base_texture(&material) else {
        return Ok(None);
    };

    // Material texture names are relative to `materials/` and carry no
    // extension, so `masks/foo` means `materials/masks/foo.tex`.
    let texture_path = format!("materials/{name}.tex");
    if let Some(sheet) = &object.sheet {
        let first = sheet.cell(0).with_context(|| format!("cutting the first frame of {texture_path}"))?;
        return Ok(Some(LayerTexture { image: first, puppet: model.puppet, blend: base_blend(&material), video: None }));
    }
    let bytes = archive
        .read(&texture_path)
        .with_context(|| format!("reading the texture of {:?}", object.name))?;

    let texture = tex::parse_bytes(&bytes).with_context(|| format!("parsing {texture_path}"))?;
    if tex::is_video(&texture) {
        let mp4 = Source::Held(tex::video_bytes(&texture).with_context(|| format!("reading the video in {texture_path}"))?.into());
        let size = (texture.image_width.unsigned_abs().max(1), texture.image_height.unsigned_abs().max(1));
        let first = first_frame(&mp4, size).with_context(|| format!("playing the video in {texture_path}"))?;
        return Ok(Some(LayerTexture { image: first, puppet: model.puppet, blend: base_blend(&material), video: Some(mp4) }));
    }
    let mipmap = tex::largest_mipmap(&texture)?;
    let decoded = tex::decode_rgba(&texture, mipmap)
        .with_context(|| format!("decoding {texture_path}"))?;

    Ok(Some(LayerTexture { image: decoded, puppet: model.puppet, blend: base_blend(&material), video: None }))
}

/// Scale a channel by a factor and round back to a byte.
///
/// The factor is never negative, and a cast stops at white, hence the scoped allow.
fn scale_channel(value: u8, factor: f32) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a product past 255 saturates, which is what is wanted of it"
    )]
    let scaled = (f32::from(value) * factor).round() as u8;
    scaled
}

/// Multiply a layer by its tint, brightness and alpha, in place.
///
/// Skipped entirely when the layer is untinted and opaque, which is the common
/// case and would otherwise mean touching every pixel of an 8K texture. The
/// comparison against `1.0` is exact on purpose: these are serde defaults, not
/// the result of arithmetic, so "equals the default" is the right question,
/// not "is close to".
pub fn apply_tint(layer: &mut RgbaImage, color: Vec3, brightness: f32, alpha: f32) {
    #[expect(clippy::float_cmp, reason = "checking against an untouched serde default, not a computed value")]
    let neutral = color == Vec3::splat(1.0) && brightness == 1.0 && alpha == 1.0;
    if neutral {
        return;
    }

    // Past white it brightens what is not white yet.
    let [red, green, blue] = [color.x, color.y, color.z].map(|channel| (channel * brightness).max(0.0));
    let alpha = alpha.clamp(0.0, 1.0);

    for pixel in layer.pixels_mut() {
        let [r, g, b, a] = pixel.0;
        pixel.0 = [
            scale_channel(r, red),
            scale_channel(g, green),
            scale_channel(b, blue),
            scale_channel(a, alpha),
        ];
    }
}

/// The note on a layer turned out of the plane, for a compositor that cannot lean it.
pub const UPRIGHT: &str = "tilted, but drawn without its slant";

/// Which axes the object's accumulated scale is negative on, and so mirrors it along.
///
/// 32 wallpapers in a real Workshop library mirror 101 layers that way, often through a parent group (`组件镜像`,
/// "component mirror"). The extent is taken as a magnitude and what the layer comes to is turned round as it is drawn,
/// after its effects, whose masks and centres are the picture's own: 3450697231's two rings of cards spin about one
/// point behind the angel, and about two points well to its sides when the picture was mirrored first.
fn flips(anchor: &Anchor) -> (bool, bool) {
    (anchor.scale.x < 0.0, anchor.scale.y < 0.0)
}

fn mirror(image: &mut RgbaImage, flip: (bool, bool)) {
    if flip.0 {
        imageops::flip_horizontal_in_place(image);
    }
    if flip.1 {
        imageops::flip_vertical_in_place(image);
    }
}

/// The layer's extent in scene units, from `size` when given; a magnitude, see `flips`.
fn extent(object: &Object, anchor: &Anchor, texture: &RgbaImage) -> (f32, f32) {
    // Texture dimensions, nowhere near f32's 2^24 exact-integer range.
    #[expect(clippy::cast_precision_loss, reason = "image dimensions, nowhere near 2^24")]
    let (width, height) = match object.size {
        Some(size) if size.x > 0.0 && size.y > 0.0 => (size.x, size.y),
        // `autosize` models omit the size and take it from the texture.
        _ => (texture.width() as f32, texture.height() as f32),
    };
    ((width * anchor.scale.x).abs(), (height * anchor.scale.y).abs())
}

/// Where an object actually sits, once its parent chain has been applied.
///
/// A WE scene is a tree, not a flat list: `origin` and `scale` on a child are
/// relative to its parent, and the editor leans on that hard — `scene_example6`
/// parents 31 of its 59 objects, mostly to empty transform nodes that exist
/// only to move a group. Read absolutely, its `rain.mp3` at (-960, -540) under
/// a parent at (960, 540) lands a full screen off-canvas instead of at the
/// scene origin, and its two black `纯色` bars land across the middle of the
/// picture instead of just outside the frame where the author put them.
#[derive(Debug, Clone, Copy)]
pub struct Anchor {
    pub origin: Vec3,
    pub scale: Vec3,
    /// Roll about the view axis, in radians, accumulated down the chain — a
    /// parent's rotation swings its children too. This is `angles.z`, but in a
    /// group tilted out of the plane, where it is what the tilt leaves (`settle`).
    pub roll: f32,
    /// How far the layer leans: what each unit up it moves along its own width, before it is rolled.
    pub slant: f32,
    /// Hiding a group hides everything under it: ⟦Horror⟧ (3450697231) keeps a media widget under a hidden
    /// `Media Info` node whose own layers never say `visible: false`.
    pub visible: bool,
}

impl Default for Anchor {
    fn default() -> Self {
        Anchor { origin: Vec3::default(), scale: Vec3::splat(1.0), roll: 0.0, slant: 0.0, visible: true }
    }
}

/// One object's own transform and visibility, before its parents are applied.
#[derive(Debug, Clone, Copy)]
pub struct Node {
    pub origin: Vec3,
    pub scale: Vec3,
    pub roll: f32,
    /// Its angles about x and y. A flat scene sees what they leave of a layer from straight ahead (`anchor_of`).
    pub tilt: (f32, f32),
    pub visible: bool,
    /// The parent bone this node hangs from (`Object::attached`), applied before its own origin.
    pub bone: Option<(f32, f32, f32)>,
    /// Camera parallax weight, which only a root's is read of. 3497488774 re-centres all of its layers' from a script.
    pub depth: Vec3,
}

impl Node {
    pub fn of(object: &Object) -> Self {
        Node { origin: object.origin, scale: object.scale, roll: object.angles.z, tilt: (object.angles.x, object.angles.y), visible: object.visible, bone: object.attached, depth: object.parallax_depth }
    }
}

/// Camera parallax: each root object pushed away from a focus point in proportion to its distance from it.
///
/// `origin += amount * parallaxDepth * (origin - focus)`, per axis, where the focus is the canvas centre
/// dragged toward the cursor by `cameraparallaxmouseinfluence`. Measured on native WE (plan.md §4.33):
/// 3483456356 captured with parallax on and then off moves five root layers by exactly this, to the pixel,
/// and parking the cursor in two corners moves them by the cursor term. So it is *not* at rest when the cursor
/// is centred — that is where ex3's unexplained per-layer offsets (§4.25) came from. Only roots move;
/// children follow their root, and their own depth is ignored.
///
/// Until the pointer comes to `simulate`'s window the focus is the centre: what WE draws with the cursor parked there.
/// `SIMULATE_CURSOR=x,y`, in fractions of the canvas from its top left, parks it elsewhere, to match a capture.
#[derive(Debug, Clone, Copy)]
pub struct Parallax {
    amount: f32,
    focus: (f32, f32),
}

impl Parallax {
    pub fn of(scene: &Scene) -> Option<Self> {
        Parallax::toward(scene, Cursor::of(scene).focus)
    }

    /// With `Cursor::focus` where it is now.
    pub fn toward(scene: &Scene, [x, y]: [f32; 2]) -> Option<Self> {
        let general = &scene.general;
        let ortho = general.orthographic?;
        #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
        let size = (ortho.width as f32, ortho.height as f32);
        (general.cameraparallax && general.cameraparallaxamount != 0.0).then_some(Parallax {
            amount: general.cameraparallaxamount,
            focus: (size.0 * x, size.1 * y),
        })
    }

    fn push(self, node: &mut Node) {
        let depth = node.depth;
        node.origin.x += self.amount * depth.x * (node.origin.x - self.focus.0);
        node.origin.y += self.amount * depth.y * (node.origin.y - self.focus.1);
    }
}

/// The cursor as shaders see it, in fractions of the canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cursor {
    /// `g_PointerPosition`, y down: `xray` and `cursorripple` turn it over themselves. Handed over y up, 3640882040's
    /// coloured patch was as far above the middle as WE's is below it.
    pub pointer: [f32; 2],
    /// `g_ParallaxPosition`, y up: the point camera parallax pushes away from, over the canvas. 3438699689's ground and moon
    /// (`depthparallax`), captured with the cursor off centre, match WE at this position alone: 32.4 dB, against 26.3
    /// with the centre and 20.4 with the cursor itself.
    pub focus: [f32; 2],
    /// `g_PointerPositionLast`: `pointer` a frame ago.
    pub last: [f32; 2],
    /// Whether the button is down (`g_PointerState`).
    pub held: bool,
}

impl Default for Cursor {
    fn default() -> Self {
        Cursor { pointer: [0.5; 2], focus: [0.5; 2], last: [0.5; 2], held: false }
    }
}

impl Cursor {
    pub fn of(scene: &Scene) -> Self {
        let Some((x, y)) = pinned_cursor() else { return Cursor::default() };
        Cursor::at(&scene.general, [x, y])
    }

    fn at(general: &model::General, pointer: [f32; 2]) -> Self {
        let influence = if general.cameraparallax { general.cameraparallaxmouseinfluence } else { 0.0 };
        let [x, y] = pointer;
        Cursor { pointer, focus: [x, 1.0 - y].map(|axis| 0.5 + influence * (axis - 0.5)), last: pointer, held: false }
    }

    /// The cursor `dt` seconds on, with the pointer at `pointer` by now. The parallax comes after it by a share of the way that
    /// is left, slower for a longer `cameraparallaxdelay`: at once for none, and never for 3 (recorded, plan.md §4.50).
    pub fn follow(self, general: &model::General, pointer: [f32; 2], dt: f32) -> Self {
        let there = Cursor::at(general, pointer);
        let rate = 10.0 * (1.0 - general.cameraparallaxdelay / 3.0);
        let share = if general.cameraparallaxdelay > 0.0 { (rate * dt).clamp(0.0, 1.0) } else { 1.0 };
        let near = |from: f32, to: f32| if (to - from).abs() < 1e-5 { to } else { from + (to - from) * share };
        let focus = [near(self.focus[0], there.focus[0]), near(self.focus[1], there.focus[1])];
        Cursor { focus, last: self.pointer, ..there }
    }
}

/// `SIMULATE_CURSOR`, for as long as the process runs: the parent chain is resolved every frame.
pub fn pinned_cursor() -> Option<(f32, f32)> {
    static PINNED: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
    *PINNED.get_or_init(|| {
        let value = std::env::var("SIMULATE_CURSOR").ok()?;
        let (x, y) = value.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    })
}

/// Camera shake: the camera wanders on two sine waves, and the frame moves the other way.
///
/// Measured on native WE (plan.md §4.35) with a still scene recorded under five shake settings against a
/// copy without shake: the frame's offset is `-A·cos(speed²·t)` across and `-A·sin(4/3·speed²·t)` up, from
/// WE's first frame, the same on every run to half a pixel. `A` is `camerashakeamplitude` × 1 % of the
/// canvas height (a 16:9 and a square canvas agree on height, not width). Frequency goes with speed
/// squared (0.6, 1.0 and 1.2 give 0.36, 1.00 and 1.44 rad/s across), and `camerashakeroughness` 0 and 1 draw
/// the same path. What the camera uncovers at the edge is the clear colour.
#[derive(Debug, Clone, Copy)]
pub struct Shake {
    amplitude: f32,
    speed: f32,
}

impl Shake {
    pub fn of(scene: &Scene) -> Option<Self> {
        let general = &scene.general;
        let ortho = general.orthographic?;
        #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
        let amplitude = general.camerashakeamplitude * 0.01 * ortho.height as f32;
        (general.camerashake && amplitude != 0.0).then_some(Shake { amplitude, speed: general.camerashakespeed })
    }

    /// The camera's offset at `time`, in scene units, y up.
    pub fn offset(self, time: f32) -> (f32, f32) {
        let phase = self.speed * self.speed * time;
        (self.amplitude * phase.cos(), self.amplitude * (phase * 4.0 / 3.0).sin())
    }
}

/// How far each object moves with the camera, index-aligned with `scene.objects`: 1, or with parallax on
/// `1 + amount · depth` of its root, since the parallax focus moves with the camera. 3689822347's main image
/// (depth 1.21, 1.10; amount 0.21) shakes 1.23x as far as the camera, its pole (0.58, 0.54) 1.11x.
pub fn camera_gains(scene: &Scene) -> Vec<(f32, f32)> {
    let general = &scene.general;
    let amount = if general.cameraparallax { general.cameraparallaxamount } else { 0.0 };
    let index_of: HashMap<i64, usize> =
        scene.objects.iter().enumerate().rev().map(|(index, object)| (object.id, index)).collect();
    (0..scene.objects.len())
        .map(|index| {
            let mut root = index;
            let mut seen = HashSet::from([index]);
            while let Some(parent) = scene.objects[root].parent.and_then(|id| index_of.get(&id).copied()) {
                if !seen.insert(parent) {
                    break;
                }
                root = parent;
            }
            let depth = scene.objects[root].parallax_depth;
            (1.0 + amount * depth.x, 1.0 + amount * depth.y)
        })
        .collect()
}

/// Correct `anchor`, whose scales are products and whose roll is a sum, to what the matrix its parent chain adds up to does,
/// seen from straight ahead.
///
/// Scales alone do not multiply once a child is turned inside a parent scaled unevenly: 3438699689's panel border is
/// lines turned a quarter under a parent of 0.135 × 0.01, and along the wrong axis they came out 13 times too long.
/// 3483456356's halo lies almost flat, in a group turned 70° about x. A flip across stays one, not half a turn.
fn settle(anchor: &mut Anchor, linear: Mat3, tilted: bool) {
    let (x, y) = (linear.x_axis.truncate(), linear.y_axis.truncate());
    let width = x.length();
    if !tilted && anchor.roll.sin().abs() < 1e-6 && x.y.abs() < 1e-6 && y.x.abs() < 1e-6 {
        return;
    }
    // Seen edge on, there is nothing of it.
    if width < 1e-6 {
        anchor.scale.x = if tilted { 0.0 } else { anchor.scale.x };
        return;
    }
    let across = width.copysign(anchor.scale.x);
    let along = x / across;
    anchor.scale.x = across;
    anchor.scale.y = along.perp_dot(y);
    anchor.roll = along.y.atan2(along.x);
    anchor.slant = if anchor.scale.y.abs() < 1e-6 { 0.0 } else { along.dot(y) / anchor.scale.y };
}

/// Resolve every object's parent chain, index-aligned with `scene.objects`.
pub fn resolve_anchors(scene: &Scene) -> Vec<Anchor> {
    anchors_from(&scene.objects, Parallax::of(scene), |_, object| Node::of(object))
}

/// As `resolve_anchors`, over whatever `node` says each object's own fields are — the scene's, or the ones
/// its scripts left this frame.
///
/// Indices rather than ids because `id` is `#[serde(default)]` and a scene that
/// omits it would collide every such object onto id 0.
pub fn anchors_from(objects: &[Object], parallax: Option<Parallax>, node: impl Fn(usize, &Object) -> Node) -> Vec<Anchor> {
    let mut chains = chains(objects, parallax, node);
    // A particle system and a lamp turn by their own angles themselves.
    for (chain, _) in chains.iter_mut().zip(objects).filter(|(_, object)| object.light.is_some() || !(is_image(object) || is_text(object))) {
        chain[0].tilt = (0.0, 0.0);
    }
    chains.iter().map(|chain| anchor_of(chain)).collect()
}

/// Every object's own place in space, in scene units: `anchors_from` with what that leaves out.
pub fn stands_from(objects: &[Object], parallax: Option<Parallax>, node: impl Fn(usize, &Object) -> Node) -> Vec<Mat4> {
    chains(objects, parallax, node).iter().map(|chain| chain.iter().rev().fold(Mat4::IDENTITY, |above, node| above * stand(node))).collect()
}

/// One object's place in its parent's space.
fn stand(node: &Node) -> Mat4 {
    let bone = node.bone.map_or(Mat4::IDENTITY, |(x, y, roll)| Mat4::from_translation(GVec3::new(x, y, 0.0)) * Mat4::from_rotation_z(roll));
    let turned = Mat4::from_rotation_z(node.roll) * Mat4::from_rotation_y(node.tilt.1) * Mat4::from_rotation_x(node.tilt.0);
    let vector = |v: Vec3| GVec3::new(v.x, v.y, v.z);
    bone * Mat4::from_translation(vector(node.origin)) * turned * Mat4::from_scale(vector(node.scale))
}

/// Every object's node and those above it, nearest first.
fn chains(objects: &[Object], parallax: Option<Parallax>, node: impl Fn(usize, &Object) -> Node) -> Vec<Vec<Node>> {
    let mut index_of: HashMap<i64, usize> = HashMap::with_capacity(objects.len());
    for (index, object) in objects.iter().enumerate() {
        index_of.entry(object.id).or_insert(index);
    }

    let mut chains = Vec::with_capacity(objects.len());
    for (index, object) in objects.iter().enumerate() {
        // Walk to the root, then fold back down. A malformed scene could name
        // itself an ancestor, so stop the walk at the first repeat.
        let mut chain = vec![node(index, object)];
        let mut seen = HashSet::from([index]);
        let mut cursor = object.parent;
        while let Some(parent_index) = cursor.and_then(|id| index_of.get(&id).copied()) {
            if !seen.insert(parent_index) {
                break;
            }
            let parent = &objects[parent_index];
            chain.push(node(parent_index, parent));
            cursor = parent.parent;
        }
        if let (Some(parallax), Some(top)) = (parallax, chain.last_mut()) {
            parallax.push(top);
        }
        chains.push(chain);
    }
    chains
}

fn anchor_of(chain: &[Node]) -> Anchor {
    let mut anchor = Anchor::default();
    let mut linear = Mat3::IDENTITY;
    let vector = |v: Vec3| GVec3::new(v.x, v.y, v.z);
    let mut origin = GVec3::ZERO;
    for node in chain.iter().rev() {
        // The bone point sits in the parent's frame, so it turns with the parent like any offset.
        if let Some((x, y, roll)) = node.bone {
            origin += linear * GVec3::new(x, y, 0.0);
            linear *= Mat3::from_rotation_z(roll);
            anchor.roll += roll;
        }
        // A child's offset is scaled, then turned by everything above it (WE's translate · rotate ·
        // scale): 3470764447's text group, rolled −15°, lays its lines out along the tilt.
        origin += linear * vector(node.origin);
        let turned = Mat3::from_rotation_z(node.roll) * Mat3::from_rotation_y(node.tilt.1) * Mat3::from_rotation_x(node.tilt.0);
        linear = linear * turned * Mat3::from_diagonal(vector(node.scale));
        anchor.scale = Vec3 {
            x: anchor.scale.x * node.scale.x,
            y: anchor.scale.y * node.scale.y,
            z: anchor.scale.z * node.scale.z,
        };
        anchor.roll += node.roll;
        anchor.visible &= node.visible;
    }
    anchor.origin = Vec3 { x: origin.x, y: origin.y, z: origin.z };
    settle(&mut anchor, linear, chain.iter().any(|node| node.tilt != (0.0, 0.0)));
    anchor
}

/// Intersect a placed rectangle with the canvas, as `(left, top, width,
/// height)`. Both sides are floored at one pixel, so a rectangle entirely off
/// the canvas degenerates rather than inverting.
fn clip_to_canvas(left: i64, top: i64, width: u32, height: u32, canvas_w: u32, canvas_h: u32) -> (i64, i64, u32, u32) {
    let clipped_left = left.max(0);
    let clipped_top = top.max(0);
    let right = (left + i64::from(width)).min(i64::from(canvas_w));
    let bottom = (top + i64::from(height)).min(i64::from(canvas_h));
    let side = |extent: i64| u32::try_from(extent.max(1)).unwrap_or(u32::MAX);
    let (clipped_w, clipped_h) = (side(right - clipped_left), side(bottom - clipped_top));
    (clipped_left, clipped_top, clipped_w, clipped_h)
}

/// A composition layer, if this object is one.
///
/// WE's Composition and Post-Processing layers name a model that ships with the
/// *program* (`models/util/composelayer.json`, `fullscreenlayer.json`), the
/// same way `common.h` and `util/white` do, so the read would fail. They carry
/// no art: their material samples `_rt_FullFrameBuffer` — the frame as
/// composited so far — cropped to the layer's own rectangle, run through the
/// layer's effect chain, and drawn back over that rectangle. A post-processing
/// layer is the same thing at full canvas size.
///
/// The image here is a transparent placeholder that only carries the size; the
/// real input arrives per frame from whatever has the frame on the GPU.
fn static_composition<'a>(
    archive: &Archive,
    canvas: &Canvas,
    object: &'a Object,
    anchor: &Anchor,
) -> Option<StaticImage<'a>> {
    let path = object.image.as_deref()?;
    if archive.contains(path) {
        return None;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    let fullscreen = match name {
        "fullscreenlayer.json" => true,
        "composelayer.json" | "composelayer_depthtest.json" | "projectlayer.json" => false,
        // Some other model we do not ship and cannot stand in for.
        _ => return None,
    };

    #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
    let full = (canvas.ortho.width as f32, canvas.ortho.height as f32);
    let (extent_x, extent_y) = match object.size {
        Some(size) if !fullscreen && size.x > 0.0 && size.y > 0.0 => {
            ((size.x * anchor.scale.x).abs(), (size.y * anchor.scale.y).abs())
        }
        _ => full,
    };
    let (rect_left, rect_top) = if fullscreen {
        to_pixels(canvas, 0.0, full.1)
    } else {
        aligned_corner(canvas, object, anchor, (extent_x, extent_y))
    };
    let (width, height) = to_pixel_size(extent_x * canvas.scale, extent_y * canvas.scale);

    // Kept whole, as WE renders it, unless that is beyond any sane target: a composition layer's effects
    // run in its own texture coordinates, so clipping it to the canvas re-maps them. `scene_example4`'s
    // cloud layer is 3.07x the canvas in Y, and clipped, its perspective warp and cloud scale ran over the
    // visible third as if it were the whole — the clouds drifted into the patch of sky its moon is
    // painted on and showed it as a dark box, which WE's never do. Only the part over the canvas has a
    // frame under it; the rest reads the clamped edge, and draws off-screen.
    let budget = 4 * u64::from(canvas.width) * u64::from(canvas.height);
    // One the size of the canvas takes the frame pixel for pixel, though the canvas be a fraction of one larger.
    let snapped = |from: f32, across: u32, target: u32| {
        let from = round_to_i64(from);
        let over = from + i64::from(across) - i64::from(target);
        if from.abs() <= 1 && over.abs() <= 1 { (0, target) } else { (from, across) }
    };
    let ((left, width), (top, height)) = (snapped(rect_left, width, canvas.width), snapped(rect_top, height, canvas.height));
    let whole = u64::from(width) * u64::from(height) <= budget && width.max(height) <= 16384;
    let (left, top, width, height) =
        if whole { (left, top, width, height) } else { clip_to_canvas(left, top, width, height, canvas.width, canvas.height) };
    let scale = texel_scale(canvas, if fullscreen { (1.0, 1.0) } else { (anchor.scale.x, anchor.scale.y) });
    // Every pass but the last runs at the authored size, as any layer's (plan.md §4.48): 2986828130's bars, a seventh as wide on
    // screen, broke up and flared when they were drawn that small to begin with.
    let effect = (whole && !fullscreen && model::live_effects(object).next().is_some())
        .then(|| effect_size((extent_x * canvas.scale, extent_y * canvas.scale), scale))
        .flatten()
        .map(|((width, height), scale)| (RgbaImage::new(width, height), scale));

    Some(StaticImage {
        object,
        image: RgbaImage::new(width, height),
        left,
        top,
        // Whole pixels: it shows the frame beneath, which anything between them would blur.
        place: whole_place((left, top), (width, height)),
        blend: Blend::Over,
        warp_error: None,
        composition: true,
        texel_scale: scale,
        video: None,
        roll: anchor.roll,
        flip: if fullscreen { (false, false) } else { flips(anchor) },
        effect,
        text: None,
    })
}

/// Where a text layer lands: hung from its origin, with its published `size · scale` for the least its raster
/// covers. The glyphs follow `pointsize`, scaled like the rest of the layer (`text::draw`).
fn text_frame(canvas: &Canvas, object: &Object, anchor: &Anchor) -> text::Frame {
    let texel_scale = texel_scale(canvas, (anchor.scale.x, anchor.scale.y));
    text::Frame {
        anchor: to_pixels(canvas, anchor.origin.x, anchor.origin.y),
        unit: ((anchor.scale.x * canvas.scale).abs(), (anchor.scale.y * canvas.scale).abs()),
        flip: (anchor.scale.x < 0.0, anchor.scale.y < 0.0),
        roll: anchor.roll,
        texel_scale: model::text_buffered(object).then_some(texel_scale),
    }
}

/// A text layer, rendered to a raster the ordinary image path can carry.
fn static_text<'a>(
    archive: &mut Archive,
    assets: Option<&Path>,
    canvas: &Canvas,
    object: &'a Object,
    anchor: &Anchor,
) -> Result<StaticImage<'a>, String> {
    let frame = text_frame(canvas, object, anchor);
    let drawn = text::render(archive, assets, object, &frame)?;
    Ok(StaticImage {
        object,
        // Its glyphs are at their fractions of a pixel already.
        place: whole_place((drawn.left, drawn.top), drawn.image.dimensions()),
        image: drawn.image,
        left: drawn.left,
        top: drawn.top,
        text: Some(frame),
        blend: Blend::Over,
        warp_error: None,
        composition: false,
        texel_scale: texel_scale(canvas, (anchor.scale.x, anchor.scale.y)),
        video: None,
        roll: anchor.roll,
        // `text::draw` turns its glyphs itself.
        flip: (false, false),
        effect: drawn.effect,
    })
}

/// A solid-colour layer, or a transparent shape quad or lamp's haze, if this object is one.
///
/// `models/util/solidlayer.json` is another engine-provided model, and the
/// thinnest one: its material is a single `flat` pass, whose fragment shader is
/// `gl_FragColor = vec4(g_Color, g_Alpha)` over a translucent-blended
/// rectangle. So the layer is its own rect filled with the object's tint, and
/// the ordinary image path — effect chain included — takes it from there.
/// `scene_example6` uses four: two black bars, and two that are the backdrop an
/// audio-bars effect draws over. Newer scenes package a model of their own with
/// `"solidlayer": true`, whose engine material draws `util/white` tinted the same way.
fn static_solid<'a>(
    archive: &mut Archive,
    canvas: &Canvas,
    object: &'a Object,
    anchor: &Anchor,
) -> Option<StaticImage<'a>> {
    let path = object.image.as_deref()?;
    let shape = path == model::SHAPE_QUAD;
    let bare = shape || path == super::light::HAZE;
    let solid = if bare {
        true
    } else if archive.contains(path) {
        let bytes = archive.read(path).ok()?;
        crate::json::from_slice::<Model>(&bytes).is_ok_and(|model| model.solidlayer)
    } else {
        let name = path.rsplit('/').next().unwrap_or(path);
        matches!(name, "solidlayer.json" | "solidlayer_depthtest.json")
    };
    if !solid {
        return None;
    }

    let size = object.size?;
    if size.x <= 0.0 || size.y <= 0.0 {
        return None;
    }
    let (extent_x, extent_y) = ((size.x * anchor.scale.x).abs(), (size.y * anchor.scale.y).abs());
    let (rect_left, rect_top) = aligned_corner(canvas, object, anchor, (extent_x, extent_y));
    let (width, height) = to_pixel_size(extent_x * canvas.scale, extent_y * canvas.scale);

    let picture = instance_picture(archive, object);
    let solid = |width: u32, height: u32| {
        if bare {
            return RgbaImage::new(width, height);
        }
        if let Some(picture) = &picture {
            return scaled_tinted(object, picture.clone(), width, height);
        }
        let mut image = RgbaImage::from_pixel(width, height, Rgba([255, 255, 255, 255]));
        apply_tint(&mut image, object.color, object.brightness, object.alpha);
        image
    };
    let scale = texel_scale(canvas, (anchor.scale.x, anchor.scale.y));
    let effect = model::live_effects(object)
        .next()
        .and_then(|_| effect_size((extent_x * canvas.scale, extent_y * canvas.scale), scale))
        .map(|((effect_width, effect_height), effect_scale)| (solid(effect_width, effect_height), effect_scale));

    Some(StaticImage {
        object,
        image: solid(width, height),
        left: round_to_i64(rect_left),
        top: round_to_i64(rect_top),
        place: (rect_left, rect_top, extent_x * canvas.scale, extent_y * canvas.scale),
        blend: if shape { Blend::Add } else { Blend::Over },
        warp_error: None,
        composition: false,
        texel_scale: scale,
        video: None,
        roll: anchor.roll,
        flip: flips(anchor),
        effect,
        text: None,
    })
}

/// The picture an object puts on a solid layer in place of `util/white`, such as 2932157836's music note, there until a song's
/// cover takes its place.
fn instance_picture(archive: &mut Archive, object: &Object) -> Option<RgbaImage> {
    let name = object.instance.as_ref()?.textures.first()?.as_deref().filter(|&name| name != "util/white")?;
    let texture = tex::parse_bytes(&archive.read(&format!("materials/{name}.tex")).ok()?).ok()?;
    tex::decode_rgba(&texture, tex::largest_mipmap(&texture).ok()?).ok()
}

/// Note anything about an object that this composite cannot represent.
fn omissions_for(object: &Object) -> Vec<String> {
    let mut notes = Vec::new();
    let name = model::label(object);

    if is_particle(object) {
        notes.push(format!("{name}: particle system not rendered"));
    }
    if !object.animationlayers.is_empty() {
        notes.push(format!("{name}: keyframe animation not applied"));
    }
    if is_image(object) {
        let effects = model::visible_effects(object).count();
        if effects > 0 {
            notes.push(format!("{name}: {effects} effect(s) not applied"));
        }
        // A tilt flattens the layer; only the live compositor leans it too.
        if object.angles.x != 0.0 || object.angles.y != 0.0 {
            notes.push(format!("{name}: {UPRIGHT}"));
        }
    }
    notes
}

/// The scene's bloom settings, when it asks for bloom at all.
///
/// An HDR scene tunes the `bloomhdr*` set and leaves the plain pair at their
/// defaults, so which pair to read follows `hdr` — `scene_example8` writes
/// 0.12/0.55 for HDR and stock 2.0/0.65 for the other, and reading the wrong
/// one drives the bloom sixteen times too hard.
///
/// Settings also come back for a scene that only a script turns it on for (3497488774, at night); `simulate` asks
/// the scripts each frame.
fn scene_bloom(scene: &Scene) -> Option<bloom::Settings> {
    let general = &scene.general;
    let scripted = || scene.objects.iter().flat_map(|object| &object.scripts).any(|script| script.script.contains("thisScene.bloom"));
    let settings = (general.bloom || scripted()).then(|| {
        let (strength, threshold) = if general.hdr {
            (general.bloomhdrstrength, general.bloomhdrthreshold)
        } else {
            (general.bloomstrength, general.bloomthreshold)
        };
        bloom::Settings {
            strength,
            threshold,
            tint: [general.bloomtint.x, general.bloomtint.y, general.bloomtint.z],
            // The plain path has no spread of its own; WE fixes it at a
            // quarter-then-eighth pair, which is two levels at full bleed.
            scatter: if general.hdr { general.bloomhdrscatter } else { 1.0 },
            feather: general.hdr.then_some(general.bloomhdrfeather),
            iterations: if general.hdr { general.bloomhdriterations } else { 2 },
        }
    });
    override_bloom(settings)
}

/// `SIMULATE_BLOOM=off` drops the scene bloom; `SIMULATE_BLOOM=s,t,sc,n`
/// replaces strength, threshold, scatter and iterations, any of which may be
/// left empty to keep the scene's own.
///
/// Bloom is the one post-process with no tweakable annotation behind it, so
/// there is otherwise no way to ask what it contributes — and it is the
/// standing suspect for a frame that is too bright only at the dark end
/// (plan.md §4.19).
fn override_bloom(settings: Option<bloom::Settings>) -> Option<bloom::Settings> {
    let Ok(spec) = std::env::var("SIMULATE_BLOOM") else { return settings };
    if spec.trim() == "off" {
        return None;
    }
    let mut settings = settings?;
    let mut fields = spec.split(',').map(str::trim);
    if let Some(Ok(strength)) = fields.next().filter(|f| !f.is_empty()).map(str::parse) {
        settings.strength = strength;
    }
    if let Some(Ok(threshold)) = fields.next().filter(|f| !f.is_empty()).map(str::parse) {
        settings.threshold = threshold;
    }
    if let Some(Ok(scatter)) = fields.next().filter(|f| !f.is_empty()).map(str::parse) {
        settings.scatter = scatter;
    }
    if let Some(Ok(iterations)) = fields.next().filter(|f| !f.is_empty()).map(str::parse) {
        settings.iterations = iterations;
    }
    Some(settings)
}

/// The scene's background fill: the clear colour when clearing is on, fully
/// transparent when it is off.
fn background_pixel(scene: &Scene) -> Rgba<u8> {
    if scene.general.clearenabled {
        let clear = scene.general.clearcolor;
        Rgba([
            scale_channel(255, clear.x.clamp(0.0, 1.0)),
            scale_channel(255, clear.y.clamp(0.0, 1.0)),
            scale_channel(255, clear.z.clamp(0.0, 1.0)),
            255,
        ])
    } else {
        Rgba([0, 0, 0, 0])
    }
}

/// Deformation padding, as a fraction of the layer's extent on each side — the
/// warped mesh can bend outside its rest rectangle and the raster must cover
/// that. Puppet motion in practice is a few percent; 30% is comfortably safe.
const WARP_PAD: f32 = 0.3;

/// The margin `puppet` needs per axis: `WARP_PAD` past the rest rectangle, or past the mesh where it is bound
/// outside it. 3490034653's petals lie up to three half-widths away from the layer that carries them.
fn warp_margin(puppet: &puppet::Puppet, object: &Object) -> (f32, f32) {
    let (u_slope, u_intercept, v_slope, v_intercept) = puppet::rect_map(puppet, object.size.map(|size| (size.x, size.y)));
    let beyond = |at: f32| (-at).max(at - 1.0);
    let (x, y) = puppet.vertices.iter().fold((0.0_f32, 0.0_f32), |(x, y), vertex| {
        (x.max(beyond(u_slope * vertex.x + u_intercept)), y.max(beyond(v_slope * vertex.y + v_intercept)))
    });
    // Past this a stray vertex would only cost memory.
    (x.min(4.0) + WARP_PAD, y.min(4.0) + WARP_PAD)
}

/// Round a scene-unit extent to a whole pixel count, floored at 1.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "rounded and floored at 1.0 before the cast"
)]
fn to_pixel_size(width: f32, height: f32) -> (u32, u32) {
    (width.round().max(1.0) as u32, height.round().max(1.0) as u32)
}

/// `texture` shrunk as the GPU shows it to WE: the two mip levels nearest the scale, each sampled linearly, and mixed. At
/// half size that is every four texels' average, where a resize's wider filter was visibly softer.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "texture sides of at most a few thousand texels, and channels rounded within a byte"
)]
///
/// `from` is where the texture's corner lies from the raster's and `across` how large it is there, in pixels; the raster is
/// `(width, height)` of them.
fn minified(texture: RgbaImage, from: (f32, f32), across: (f32, f32), (width, height): (u32, u32)) -> RgbaImage {
    let shrink = (texture.width() as f32 / across.0).max(texture.height() as f32 / across.1).max(1.0);
    let level = shrink.log2();
    let mut fine = texture;
    for _ in 0..level as u32 {
        fine = halved(&fine);
    }
    let mix = level.fract();
    let coarse = (mix > 0.0).then(|| halved(&fine));
    let mut out = RgbaImage::new(width, height);
    out.par_chunks_exact_mut(width as usize * 4).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5 - from.1) / across.1;
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let u = (x as f32 + 0.5 - from.0) / across.0;
            let mut texel = linear_texel(&fine, u, v);
            if let Some(coarse) = &coarse {
                texel = texel.lerp(linear_texel(coarse, u, v), mix);
            }
            pixel.copy_from_slice(&texel.to_array().map(|channel| channel.round() as u8));
        }
    });
    out
}

/// The next mip level: each two by two texels' average.
#[expect(clippy::cast_possible_truncation, reason = "four bytes' average is a byte")]
fn halved(image: &RgbaImage) -> RgbaImage {
    let (last_x, last_y) = (image.width() - 1, image.height() - 1);
    let (width, height) = ((image.width() / 2).max(1), (image.height() / 2).max(1));
    let mut out = RgbaImage::new(width, height);
    out.par_chunks_exact_mut(width as usize * 4).zip(0..height).for_each(|(row, y)| {
        let rows = [(2 * y).min(last_y), (2 * y + 1).min(last_y)];
        for (pixel, x) in row.as_chunks_mut::<4>().0.iter_mut().zip(0u32..) {
            let columns = [(2 * x).min(last_x), (2 * x + 1).min(last_x)];
            let four = rows.map(|y| columns.map(|x| image.get_pixel(x, y).0));
            for (channel, out) in pixel.iter_mut().enumerate() {
                *out = ((four.iter().flatten().map(|texel| u32::from(texel[channel])).sum::<u32>() + 2) / 4) as u8;
            }
        }
    });
    out
}

/// `image` at `(u, v)`, between the four texels around it, as `GL_LINEAR` clamped to the edge.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "texture coordinates clamped to the image"
)]
fn linear_texel(image: &RgbaImage, u: f32, v: f32) -> glam::Vec4 {
    let (last_x, last_y) = (image.width() - 1, image.height() - 1);
    let (x, y) = ((u * image.width() as f32 - 0.5).max(0.0), (v * image.height() as f32 - 0.5).max(0.0));
    let (left, top) = ((x as u32).min(last_x), (y as u32).min(last_y));
    let at = |x: u32, y: u32| glam::Vec4::from_array(image.get_pixel(x.min(last_x), y.min(last_y)).0.map(f32::from));
    let across = |y: u32| at(left, y).lerp(at(left + 1, y), x.fract());
    across(top).lerp(across(top + 1), y.fract())
}

/// The layer's source texture scaled to its on-canvas pixel extent and tinted.
fn scaled_tinted(object: &Object, texture: RgbaImage, pixel_width: u32, pixel_height: u32) -> RgbaImage {
    let mut image = if texture.width() == pixel_width && texture.height() == pixel_height {
        texture
    } else if texture.width() >= pixel_width && texture.height() >= pixel_height {
        #[expect(clippy::cast_precision_loss, reason = "layer sides of at most a few thousand px")]
        let across = (pixel_width as f32, pixel_height as f32);
        minified(texture, (0.0, 0.0), across, (pixel_width, pixel_height))
    } else {
        // Triangle, not Lanczos: WE samples linearly, and its frames are that soft.
        imageops::resize(&texture, pixel_width, pixel_height, imageops::FilterType::Triangle)
    };
    apply_tint(&mut image, object.color, object.brightness, object.alpha);
    image
}

/// The middle of a picture, as much as there is in the proportions of `shape`: WE cuts an album cover to those of the texture
/// it takes the place of, rather than stretch it (measured, plan.md §4.46). 3483456356's square ones lose half their height.
pub fn cut_to(picture: &RgbaImage, shape: (u32, u32)) -> RgbaImage {
    let (width, height) = (u64::from(picture.width()), u64::from(picture.height()));
    let (across, down) = (u64::from(shape.0.max(1)), u64::from(shape.1.max(1)));
    let kept = |side: u64, most: u64| u32::try_from(side.clamp(1, most.max(1))).unwrap_or(u32::MAX);
    let wide = kept((height * across + down / 2) / down, width);
    let tall = kept((width * down + across / 2) / across, height);
    let corner = ((picture.width() - wide.min(picture.width())) / 2, (picture.height() - tall.min(picture.height())) / 2);
    imageops::crop_imm(picture, corner.0, corner.1, wide, tall).to_image()
}

/// An album cover over a layer `(width, height)` pixels large, cut to the shape the layer has before it is scaled.
pub fn covered(object: &Object, picture: &RgbaImage, (width, height): (u32, u32)) -> RgbaImage {
    let shape = object.size.map_or((width, height), |size| {
        let side = |side: f32| u32::try_from(round_to_i64(side)).unwrap_or(1);
        (side(size.x), side(size.y))
    });
    scaled_tinted(object, cut_to(picture, shape), width, height)
}

/// `scaled_tinted` for a layer that stays at `place`: just the pixels whose middles it covers, each with what the texture has
/// there, and where the first of them is. As sharp as the GPU draws the texture itself, where a raster drawn between pixels
/// would be blurred once more.
fn placed_tinted(object: &Object, texture: RgbaImage, (left, top, width, height): (f32, f32, f32, f32)) -> (RgbaImage, i64, i64) {
    let first = |from: f32| round_to_i64((from - 0.5).ceil());
    #[expect(clippy::cast_precision_loss, reason = "canvas coordinates, nowhere near 2^24")]
    let side = |from: f32, across: f32| {
        let count = u32::try_from(first(from + across) - first(from)).unwrap_or(0).max(1);
        (count, from - first(from) as f32)
    };
    let ((columns, from_x), (rows, from_y)) = (side(left, width), side(top, height));
    let mut image = if from_x.abs().max(from_y.abs()) < 0.02 && texture.dimensions() == (columns, rows) {
        texture
    } else {
        minified(texture, (from_x, from_y), (width.max(1e-3), height.max(1e-3)), (columns, rows))
    };
    apply_tint(&mut image, object.color, object.brightness, object.alpha);
    (image, first(left), first(top))
}

/// `StaticImage::place` of a raster on whole pixels.
#[expect(clippy::cast_precision_loss, reason = "canvas coordinates, nowhere near 2^24")]
pub fn whole_place((left, top): (i64, i64), (width, height): (u32, u32)) -> (f32, f32, f32, f32) {
    (left as f32, top as f32, width as f32, height as f32)
}

/// A wallpaper canvas is at most a few tens of thousands of pixels wide.
#[expect(clippy::cast_possible_truncation, reason = "canvas coordinates, nowhere near i64's range")]
fn round_to_i64(x: f32) -> i64 {
    x.round() as i64
}

/// Decode one image object's texture and resolve it as far as time-independent
/// work allows: a `Puppet` item carrying the parsed mesh when it is a warp
/// puppet whose mesh loads, an `Image` item otherwise (including a puppet whose
/// mesh failed to load, which falls back to the flat texture). `None` when the
/// object resolves to no texture (a solid-colour or effect-only layer).
fn static_image_or_puppet<'a>(
    archive: &mut Archive,
    canvas: &Canvas,
    object: &'a Object,
    anchor: &Anchor,
) -> Result<Option<StaticItem<'a>>> {
    let Some(LayerTexture { image: texture, puppet: puppet_path, blend, video }) =
        layer_texture(archive, object)?
    else {
        return Ok(None);
    };

    let (extent_x, extent_y) = extent(object, anchor, &texture);
    let (rect_left, rect_top) = aligned_corner(canvas, object, anchor, (extent_x, extent_y));

    // A puppet layer replaces the flat scale with a skinned-mesh deformation
    // re-run every frame; keep the parsed mesh rather than the flat image.
    let mut warp_error = None;
    // With no clip as well: 3490034653's fallen petals have none, and their mesh alone lays the three pieces apart.
    if let Some(path) = puppet_path.as_deref() {
        match object.puppet.clone().map_or_else(|| load_puppet_mesh(archive, path).map(Arc::new), Ok) {
            Ok(puppet) => {
                return Ok(Some(StaticItem::Puppet(StaticPuppet {
                    object,
                    margin: warp_margin(&puppet, object),
                    puppet,
                    texture,
                    rect_px: (extent_x * canvas.scale, extent_y * canvas.scale),
                    rect_left,
                    rect_top,
                    texel_scale: texel_scale(canvas, (anchor.scale.x, anchor.scale.y)),
                    flip: flips(anchor),
                    blend,
                    roll: anchor.roll,
                })));
            }
            Err(error) => warp_error = Some(format!("{error:#}")),
        }
    }

    let (pixel_width, pixel_height) = to_pixel_size(extent_x * canvas.scale, extent_y * canvas.scale);
    let scale = texel_scale(canvas, (anchor.scale.x, anchor.scale.y));
    let effect = model::live_effects(object).next().and_then(|_| effect_size((extent_x * canvas.scale, extent_y * canvas.scale), scale)).map(
        |((width, height), effect_scale)| {
            (scaled_tinted(object, texture.clone(), width, height), effect_scale)
        },
    );
    let place = (rect_left, rect_top, extent_x * canvas.scale, extent_y * canvas.scale);
    // Anything that will be drawn over again, or turned, is drawn from a raster of the whole picture.
    let plain = model::live_effects(object).next().is_none() && object.sheet.is_none() && video.is_none();
    let (image, left, top, place) = if plain && (anchor.roll, anchor.slant) == (0.0, 0.0) && flips(anchor) == (false, false) {
        let (image, left, top) = placed_tinted(object, texture, place);
        let place = whole_place((left, top), image.dimensions());
        (image, left, top, place)
    } else {
        (scaled_tinted(object, texture, pixel_width, pixel_height), round_to_i64(rect_left), round_to_i64(rect_top), place)
    };
    Ok(Some(StaticItem::Image(StaticImage {
        object,
        image,
        left,
        top,
        place,
        blend,
        warp_error,
        composition: false,
        texel_scale: scale,
        video,
        roll: anchor.roll,
        flip: flips(anchor),
        effect,
        text: None,
    })))
}

/// Parse what the scene's layers move with, which its scripts play too: the puppets it animates or hangs
/// something from (`Object::puppet`) and the animated textures (`Object::sheet`). Then find where each attached
/// object rests (`Object::attached`): without that a part attached to a bone sits at the parent's origin
/// instead, and 3492627662's hair hung from `头发` dropped a whole head lower than WE draws it, and its hand
/// from `手臂` floated off the fan.
///
/// Whatever will not parse is left out here; `prepare_static` meets the same error and reports it.
pub fn resolve_moving_parts(archive: &mut Archive, scene: &mut Scene) {
    let hung_from: HashSet<i64> =
        scene.objects.iter().filter(|object| object.attachment.is_some()).filter_map(|object| object.parent).collect();
    let mut puppets: HashMap<String, Option<Arc<puppet::Puppet>>> = HashMap::new();
    let mut sheets: HashMap<String, Option<Arc<tex::Sheet>>> = HashMap::new();
    for object in &mut scene.objects {
        let Some(image) = object.image.clone() else { continue };
        if !object.animationlayers.is_empty() || hung_from.contains(&object.id) {
            let puppet = puppets.entry(image.clone()).or_insert_with_key(|image| {
                let model: Model = crate::json::from_slice(&archive.read(image).ok()?).ok()?;
                load_puppet_mesh(archive, model.puppet.as_deref()?).ok().map(Arc::new)
            });
            object.puppet.clone_from(puppet);
        }
        let sheet = sheets.entry(image).or_insert_with_key(|image| load_sheet(archive, image));
        object.sheet.clone_from(sheet);
    }
    for (child, parent) in attachments(&scene.objects) {
        let rest = attachment_place(&scene.objects, child, parent, None);
        if std::env::var_os("SIMULATE_TRACE").is_some() {
            eprintln!("    attachment {} -> {:?}: {rest:?}", model::label(&scene.objects[child]), scene.objects[child].attachment);
        }
        scene.objects[child].attached = rest;
    }
}

/// Read the scene's 3D models (`Object::mesh`). One that will not parse is left out, and `prepare_static` says so.
pub fn resolve_meshes(archive: &mut Archive, scene: &mut Scene, properties: &serde_json::Map<String, serde_json::Value>) {
    for object in &mut scene.objects {
        object.mesh = object.model.as_deref().and_then(|path| match super::mesh::load(archive, path, properties) {
            Ok(mesh) => Some(Arc::new(mesh)),
            Err(error) => {
                eprintln!("  {error:#}");
                None
            }
        });
    }
}

/// A model with its textures decoded. One it takes from another layer is found when it is drawn (`layer_references`).
fn static_model<'a>(archive: &mut Archive, object: &'a Object) -> Result<StaticModel<'a>> {
    let mesh = object.mesh.clone().context("it could not be read")?;
    let mut texture = |name: &Option<String>| match name {
        Some(name) if !super::render::is_render_target(name) => super::render::read_texture(archive, name).map(Some),
        _ => Ok(None),
    };
    let (albedo, masks) = (texture(&mesh.surface.albedo)?, texture(&mesh.surface.masks)?);
    Ok(StaticModel { object, mesh, albedo, masks })
}

/// Every `(child, parent)` pair, by index, where the child hangs from a bone of the parent.
pub fn attachments(objects: &[Object]) -> Vec<(usize, usize)> {
    let index_of: HashMap<i64, usize> = objects.iter().enumerate().map(|(index, object)| (object.id, index)).collect();
    let hung = |(index, object): (usize, &Object)| {
        object.attachment.as_ref()?;
        Some((index, *index_of.get(&object.parent?)?))
    };
    objects.iter().enumerate().filter_map(hung).collect()
}

/// Where `child`'s attachment point sits in its parent while the parent plays `clips`, or as published at the
/// first frame: `(x, y, roll)`.
pub fn attachment_place(objects: &[Object], child: usize, parent: usize, clips: Option<&[ClipPose]>) -> Option<(f32, f32, f32)> {
    let puppet = objects[parent].puppet.as_ref()?;
    let published = clips.is_none().then(|| model::published_clips(&objects[parent], puppet, 0.0));
    let at = puppet::attachment(puppet, objects[child].attachment.as_ref()?, clips.or(published.as_deref())?)?;
    Some((at.tx, at.ty, at.b.atan2(at.a)))
}

/// The animated texture behind an image layer's model, if that is what it has.
fn load_sheet(archive: &mut Archive, model_path: &str) -> Option<Arc<tex::Sheet>> {
    let model: Model = crate::json::from_slice(&archive.read(model_path).ok()?).ok()?;
    let material: Material = crate::json::from_slice(&archive.read(&model.material).ok()?).ok()?;
    let path = format!("materials/{}.tex", base_texture(&material)?);
    if !tex::is_animated(&archive.read_head(&path, 64).ok()?) {
        return None;
    }
    tex::Sheet::new(tex::parse_bytes(&archive.read(&path).ok()?).ok()?).map(Arc::new)
}

/// Frame `index` of an animated layer at `size`: placed and tinted as its first one was.
pub fn sheet_frame(layer: &StaticImage, sheet: &tex::Sheet, index: usize, size: (u32, u32)) -> Result<RgbaImage> {
    Ok(scaled_tinted(layer.object, sheet.cell(index)?, size.0, size.1))
}

/// Read and parse a puppet `.mdl`, rejecting an empty mesh.
fn load_puppet_mesh(archive: &mut Archive, puppet_path: &str) -> Result<puppet::Puppet> {
    let data = archive.read(puppet_path).with_context(|| format!("reading {puppet_path}"))?;
    let puppet = puppet::parse(&data).with_context(|| format!("parsing {puppet_path}"))?;
    if puppet.vertices.is_empty() || puppet.triangles.len() < 3 {
        bail!("puppet mesh is empty");
    }
    Ok(puppet)
}

/// A puppet's mesh deformed at one time, ready to draw a texture through.
pub struct Warp {
    puppet: Arc<puppet::Puppet>,
    positions: Vec<(f32, f32)>,
    alphas: Option<Vec<f32>>,
    /// `puppet::rect_map`: model space to the rest rectangle.
    map: (f32, f32, f32, f32),
    rect_px: (f32, f32),
    margin: (f32, f32),
    flip: (bool, bool),
}

impl Warp {
    fn of(item: &StaticPuppet, time: f32) -> Self {
        let clips = model::published_clips(item.object, &item.puppet, time);
        Warp {
            puppet: item.puppet.clone(),
            positions: puppet::deform(&item.puppet, &puppet::skin_transforms(&item.puppet, &clips)),
            alphas: puppet::vertex_alphas(&item.puppet, &clips),
            map: puppet::rect_map(&item.puppet, item.object.size.map(|size| (size.x, size.y))),
            rect_px: item.rect_px,
            margin: item.margin,
            flip: item.flip,
        }
    }

    /// Rasterize the mesh through `texture`, over the rest rectangle plus its margin.
    pub fn raster(&self, texture: &RgbaImage) -> RgbaImage {
        let ((u_slope, u_intercept, v_slope, v_intercept), rect_px, margin) = (self.map, self.rect_px, self.margin);
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "layer extents are at most a few thousand px")]
        let (out_w, out_h) = (
            ((rect_px.0 * (1.0 + 2.0 * margin.0)).ceil() as u32).clamp(1, 16384),
            ((rect_px.1 * (1.0 + 2.0 * margin.1)).ceil() as u32).clamp(1, 16384),
        );
        // A deformed vertex lands at its model position in the rest rectangle, offset by the pad.
        let place = |x: f32, y: f32| -> (f32, f32) {
            let u = u_slope * x + u_intercept;
            let v = v_slope * y + v_intercept;
            ((margin.0 + u) * rect_px.0, (margin.1 + v) * rect_px.1)
        };
        let mut image = puppet::rasterize(&self.puppet, &self.positions, self.alphas.as_deref(), texture, out_w, out_h, place);
        mirror(&mut image, self.flip);
        image
    }
}

/// Skin `item`'s mesh at `time` and rasterize it through the source texture —
/// the whole of a puppet layer's per-frame work, touching no files. Returns the
/// deformed image (covering the rest rectangle plus a margin) and its canvas
/// top-left.
pub fn warp_frame(item: &StaticPuppet, time: f32) -> (RgbaImage, i64, i64) {
    let mut image = Warp::of(item, time).raster(&item.texture);
    apply_tint(&mut image, item.object.color, item.object.brightness, item.object.alpha);

    let (left, top) = warp_corner(item);
    (image, round_to_i64(left), round_to_i64(top))
}

/// The top left of a warped raster, margin and all, on the canvas.
fn warp_corner(item: &StaticPuppet) -> (f32, f32) {
    (item.rect_left - item.margin.0 * item.rect_px.0, item.rect_top - item.margin.1 * item.rect_px.1)
}

/// What a puppet's effect chain runs over, if it has effects, and its texel scale: the flat, tinted texture, filling the layer's
/// rectangle. The mesh then draws the chain's output.
///
/// The masks are painted over the layer's rectangle, so they fit the flat texture and not the deformed raster with
/// its margin. Native WE agrees on the order: 3448877775's character, whose hair sways by a masked `waterwaves`,
/// scores 31.3 dB this way against 25.5 with the effects run over the warped layer.
pub fn chain_base(item: &StaticPuppet) -> Option<(RgbaImage, (f32, f32))> {
    model::live_effects(item.object).next()?;
    let shown = to_pixel_size(item.rect_px.0, item.rect_px.1);
    let ((width, height), scale) = effect_size(item.rect_px, item.texel_scale).unwrap_or((shown, item.texel_scale));
    Some((scaled_tinted(item.object, item.texture.clone(), width, height), scale))
}

/// A puppet's mesh deformed at one time, for the GPU to draw instead of `warp_frame` rasterizing it.
pub struct WarpMesh {
    /// Each vertex's `(x, y)` in output pixels from the top-left, mirrored as `warp_frame` mirrors; the
    /// output's size and place on the canvas are `warp_frame`'s, which never change frame to frame, and the
    /// mesh is where it belongs to a fraction of its whole pixels.
    pub positions: Vec<f32>,
    /// Each vertex's opacity, when a clip playing fades some bone (`puppet::vertex_alphas`).
    pub alphas: Option<Vec<f32>>,
    /// `apply_tint`'s factors: RGB multiplier and alpha.
    pub tint: [f32; 3],
    pub alpha: f32,
}

/// `warp_frame`'s geometry without the raster, under `clips`: the same skin, placement and pad.
pub fn warp_mesh(item: &StaticPuppet, clips: &[ClipPose]) -> WarpMesh {
    let deformed = puppet::deform(&item.puppet, &puppet::skin_transforms(&item.puppet, clips));
    let (u_slope, u_intercept, v_slope, v_intercept) =
        puppet::rect_map(&item.puppet, item.object.size.map(|size| (size.x, size.y)));
    let (rect_px, margin) = (item.rect_px, item.margin);
    let (across, down) = (rect_px.0 * (1.0 + 2.0 * margin.0), rect_px.1 * (1.0 + 2.0 * margin.1));
    let (left, top) = warp_corner(item);
    let (from_x, from_y) = (left - left.round(), top - top.round());
    let flip = item.flip;
    let mut positions = Vec::with_capacity(deformed.len() * 2);
    for &(x, y) in &deformed {
        let px = (margin.0 + u_slope * x + u_intercept) * rect_px.0;
        let py = (margin.1 + v_slope * y + v_intercept) * rect_px.1;
        positions.push(from_x + if flip.0 { across - px } else { px });
        positions.push(from_y + if flip.1 { down - py } else { py });
    }
    let object = item.object;
    let tint = [object.color.x, object.color.y, object.color.z].map(|channel| (channel * object.brightness).max(0.0));
    WarpMesh {
        positions,
        alphas: puppet::vertex_alphas(&item.puppet, clips),
        tint,
        alpha: object.alpha.clamp(0.0, 1.0),
    }
}

/// Resolve a scene into its canvas plus every visible image layer, prepared
/// for placement but not yet flattened. `compose::render` overlays these
/// straight; `scene::render` runs each layer's effect chain first. Puppet
/// layers are deformed at `time` (pass 0 for the bind pose / a plain still).
///
/// This is `prepare_static` followed by `animate`; the live simulator splits
/// the two so the decode/parse half runs once and only `animate` runs per
/// frame.
pub fn prepare<'a>(
    archive: &mut Archive,
    scene: &'a Scene,
    assets: Option<&Path>,
    resolution: Option<Resolution>,
    framing: Framing,
    time: f32,
) -> Result<Layered<'a>> {
    if scene.general.orthographic.is_none() {
        bail!("the scene is laid out in 3D, which only `simulate` draws");
    }
    let static_scene = prepare_static(archive, scene, assets, resolution, framing)?;
    Ok(animate(archive, &static_scene, time))
}

/// The camera of a scene laid out in space rather than on a canvas (`General::orthographic` left out).
#[derive(Clone, Copy)]
pub struct Eye {
    /// Scene space to the camera's, which looks down its own -z.
    pub view: Mat4,
    /// The tangent of half the vertical field of view.
    pub half_view: f32,
    planes: (f32, f32),
}

impl Eye {
    /// The scene's first camera object where it stands now, or without one the camera `scene.json` was saved with. That
    /// one is the editor's: 3509243656's is off to the left of its suns, and WE plays it from its camera object, straight
    /// ahead of them.
    pub fn of(scene: &Scene, stands: &[Mat4]) -> Self {
        let general = &scene.general;
        let vector = |v: Vec3| GVec3::new(v.x, v.y, v.z);
        let camera = scene.objects.iter().position(|object| object.camera.is_some() && object.visible);
        let placed = camera.and_then(|index| Some((stands.get(index)?, scene.objects[index].fov)));
        let (view, fov) = if let Some((stand, fov)) = placed {
            let (_, turned, at) = stand.to_scale_rotation_translation();
            (Mat4::from_rotation_translation(turned, at).inverse(), fov.unwrap_or(general.fov))
        } else {
            let (from, to) = (vector(scene.camera.eye), vector(scene.camera.center));
            let up = if scene.camera.up == Vec3::default() { GVec3::Y } else { vector(scene.camera.up) };
            (glam::camera::rh::view::look_at_mat4(from, if from == to { to - GVec3::Z } else { to }, up), general.fov)
        };
        Eye { view, half_view: (fov.clamp(1.0, 179.0).to_radians() / 2.0).tan(), planes: (general.nearz.max(1e-4), general.farz) }
    }

    /// Scene space to clip space, on a screen of this shape.
    pub fn projection(self, (width, height): (u32, u32)) -> Mat4 {
        #[expect(clippy::cast_precision_loss, reason = "screen dimensions, nowhere near 2^24")]
        let aspect = width as f32 / height.max(1) as f32;
        let (near, far) = self.planes;
        glam::camera::rh::proj::opengl::perspective(self.half_view.atan() * 2.0, aspect, near, far.max(near * 2.0)) * self.view
    }
}

/// Scene space to clip space for the models on a flat scene's canvas, which are seen straight on.
pub fn straight_on(view: View, (width, height): (u32, u32)) -> Mat4 {
    #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
    let (width, height) = (width as f32, height as f32);
    let (left, bottom) = (-view.origin_px.0 / view.px_per_unit, (view.origin_px.1 - height) / view.px_per_unit);
    glam::camera::rh::proj::opengl::orthographic(left, left + width / view.px_per_unit, bottom, bottom + height / view.px_per_unit, -1e5, 1e5)
}

/// The time-independent half of `prepare`: decode every layer's texture, parse
/// every puppet mesh, resolve every particle placement. `animate` turns the
/// result into a frame.
pub fn prepare_static<'a>(
    archive: &mut Archive,
    scene: &'a Scene,
    assets: Option<&Path>,
    resolution: Option<Resolution>,
    framing: Framing,
) -> Result<StaticScene<'a>> {
    // A scene laid out in space has the screen for its canvas: each layer is prepared at its own size, at the middle, and
    // stands where it belongs only when it is drawn (`StaticScene::spatial`).
    let spatial = scene.general.orthographic.is_none();
    let screen = || resolution.map_or(Orthographic { width: 1920, height: 1080 }, |screen| Orthographic { width: screen.width, height: screen.height });
    let canvas = canvas_for(scene.general.orthographic.unwrap_or_else(screen), resolution, framing)?;
    let stands = stands_from(&scene.objects, None, |_, object| Node::of(object));
    let eye = Eye::of(scene, &stands);

    let mut items = Vec::new();
    let mut omissions = Vec::new();
    let anchors = resolve_anchors(scene);
    let sources = hidden_sources(scene, &anchors);
    #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
    let middle = Vec3 { x: canvas.ortho.width as f32 / 2.0, y: canvas.ortho.height as f32 / 2.0, z: 0.0 };

    for (index, (object, resting)) in scene.objects.iter().zip(&anchors).enumerate() {
        let anchor = &if spatial { Anchor { origin: middle, visible: resting.visible, ..Anchor::default() } } else { *resting };
        if !(anchor.visible || sources.contains(&object.id)) || is_sound(object) {
            continue;
        }
        if is_text(object) {
            match static_text(archive, assets, &canvas, object, anchor) {
                Ok(item) => {
                    omissions.extend(omissions_for(object));
                    items.push(StaticItem::Image(item));
                }
                Err(reason) => {
                    omissions.push(format!("{}: text layer skipped ({reason})", model::label(object)));
                }
            }
            continue;
        }
        if is_image(object) {
            // A composition layer has no texture to decode: its input is the
            // frame beneath it, which only the GPU compositors can hand it.
            if let Some(item) = static_composition(archive, &canvas, object, anchor) {
                omissions.extend(omissions_for(object));
                items.push(StaticItem::Image(item));
                continue;
            }
            // A solid-colour layer likewise names a model we do not have, but
            // its content is fully determined by the object's own tint.
            if let Some(item) = static_solid(archive, &canvas, object, anchor) {
                omissions.extend(omissions_for(object));
                items.push(StaticItem::Image(item));
                continue;
            }
            if object.film.is_none() && !archive.contains(object.image.as_deref().unwrap_or_default()) {
                omissions.push(format!(
                    "{}: layer skipped, {} is not in the package",
                    model::label(object),
                    object.image.as_deref().unwrap_or_default()
                ));
                continue;
            }
        }
        if object.model.is_some() {
            match static_model(archive, object) {
                Ok(item) => items.push(StaticItem::Model(item)),
                Err(error) => omissions.push(format!("{}: model skipped ({error:#})", model::label(object))),
            }
            continue;
        }
        omissions.extend(omissions_for(object));

        if is_particle(object) {
            match static_particle(archive, assets, &canvas, scene, object, anchor) {
                Ok((mut item, unsupported)) => {
                    if spatial {
                        item.place.stand(eye.view * stands[index], eye.half_view);
                    }
                    reconcile_particle_note(&mut omissions, object, Ok(&unsupported));
                    items.push(StaticItem::Particle(item));
                }
                Err(error) => reconcile_particle_note(&mut omissions, object, Err(&error)),
            }
            continue;
        }

        if !is_image(object) {
            continue;
        }
        // One layer that will not load costs that layer, not the wallpaper.
        match static_image_or_puppet(archive, &canvas, object, anchor) {
            Ok(Some(item)) => items.push(item),
            Ok(None) => {}
            Err(error) => omissions.push(format!("{}: layer skipped ({error:#})", model::label(object))),
        }
    }

    if items.is_empty() {
        bail!("scene has no visible image layers to draw");
    }

    Ok(StaticScene {
        slants: anchors.iter().map(|anchor| if spatial { 0.0 } else { anchor.slant }).collect(),
        width: canvas.width,
        height: canvas.height,
        background: background_pixel(scene),
        bloom: scene_bloom(scene),
        hdr: scene.general.hdr,
        zoom: scene.general.zoom,
        items,
        omissions,
        assets: assets.map(Path::to_path_buf),
        sources,
        view: View::of(&canvas),
        spatial,
    })
}

/// The other layers an object's chain samples, by id.
pub fn layer_references(object: &Object) -> impl Iterator<Item = i64> + '_ {
    let painted = object.mesh.iter().filter_map(|mesh| mesh.surface.albedo.as_ref());
    model::live_effects(object)
        .flat_map(|(_, effect)| &effect.passes)
        .flat_map(|pass| pass.textures.iter().flatten())
        .chain(painted)
        .filter_map(|name| crate::scene::render::layer_composite_id(name))
        .filter(move |&id| id != object.id)
}

/// Hidden objects some visible layer samples, directly or through another source.
///
/// 20 references across five library scenes name another layer, nearly always a hidden one kept as a
/// mask or a cut-out: 3640882040's character is a hidden layer its composition layers blend in, and
/// 3450697231's wings sample a hidden `angelmask` that itself samples a hidden solid.
fn hidden_sources(scene: &Scene, anchors: &[Anchor]) -> HashSet<i64> {
    let by_id: HashMap<i64, (&Object, &Anchor)> =
        scene.objects.iter().zip(anchors).map(|(object, anchor)| (object.id, (object, anchor))).collect();
    let mut pending: Vec<i64> = scene
        .objects
        .iter()
        .zip(anchors)
        .filter(|(_, anchor)| anchor.visible)
        .flat_map(|(object, _)| layer_references(object))
        .collect();
    // A script can show any layer at any time (by the clock, by `shared` flags, through
    // `thisScene.getLayer`), so a scripted scene keeps every hidden layer ready.
    let mut sources: HashSet<i64> = if scene.objects.iter().any(|object| !object.scripts.is_empty()) {
        scene.objects.iter().zip(anchors).filter(|(_, anchor)| !anchor.visible).map(|(object, _)| object.id).collect()
    } else {
        HashSet::new()
    };
    while let Some(id) = pending.pop() {
        let Some(&(object, anchor)) = by_id.get(&id) else { continue };
        if !anchor.visible && sources.insert(id) {
            pending.extend(layer_references(object));
        }
    }
    sources
}

/// The ids in `holders` above object `id` in the parent chain, nearest first: the composition layers it is drawn into.
pub fn holders_of<V>(objects: &[Object], id: i64, holders: &HashMap<i64, V>) -> Vec<i64> {
    let parent_of = |id: i64| objects.iter().find(|object| object.id == id).and_then(|object| object.parent);
    std::iter::successors(parent_of(id), |&id| parent_of(id))
        // A parent cycle is broken data, and must not hang the loader.
        .take(objects.len())
        .filter(|id| holders.contains_key(id))
        .collect()
}

/// Layer indices in an order that renders every sampled layer before the layers sampling it; `ids` and
/// `references` are per layer, in scene order. A cycle, which WE would not resolve either, keeps scene order.
pub fn source_order(ids: &[i64], references: &[Vec<i64>]) -> Vec<usize> {
    let index_of: HashMap<i64, usize> = ids.iter().enumerate().map(|(index, &id)| (id, index)).collect();
    let mut placed = vec![false; ids.len()];
    let mut order = Vec::with_capacity(ids.len());
    while order.len() < ids.len() {
        let before = order.len();
        for index in 0..ids.len() {
            let ready = references[index].iter().filter_map(|id| index_of.get(id)).all(|&other| other == index || placed[other]);
            if !placed[index] && ready {
                placed[index] = true;
                order.push(index);
            }
        }
        if order.len() == before {
            order.extend((0..ids.len()).filter(|&index| !placed[index]));
        }
    }
    order
}

/// Produce the frame at `time`: puppet layers re-skinned, particle systems
/// re-simulated, plain image layers passed straight through. Omission notes
/// that `prepare_static` could not settle (a warp that will fail, a particle
/// preset feature) are reconciled here against what actually happened.
pub fn animate<'a>(archive: &mut Archive, static_scene: &StaticScene<'a>, time: f32) -> Layered<'a> {
    let mut omissions = static_scene.omissions.clone();
    let mut layers = Vec::with_capacity(static_scene.items.len());

    for item in &static_scene.items {
        let layer = match item {
            StaticItem::Image(image) => PreparedLayer {
                object: image.object,
                image: image.image.clone(),
                left: image.left,
                top: image.top,
                blend: image.blend,
                warped: false,
                warp_error: image.warp_error.clone(),
                composition: image.composition,
                texel_scale: image.texel_scale,
                roll: image.roll,
                flip: image.flip,
                warp: None,
            },
            StaticItem::Puppet(puppet) => {
                let (image, left, top) = warp_frame(puppet, time);
                PreparedLayer {
                    object: puppet.object,
                    image,
                    left,
                    top,
                    blend: puppet.blend,
                    warped: true,
                    warp_error: None,
                    composition: false,
                    texel_scale: puppet.texel_scale,
                    roll: puppet.roll,
                    flip: (false, false),
                    warp: chain_base(puppet)
                        .map(|(image, texel_scale)| Box::new(Unwarped { image, texel_scale, warp: Warp::of(puppet, time) })),
                }
            }
            // `export` flattens on the CPU, and says what it leaves out.
            StaticItem::Model(model) => {
                omissions.push(format!("{}: 3D model not drawn", model::label(model.object)));
                continue;
            }
            StaticItem::Particle(particle) => {
                let assets = static_scene.assets.as_deref();
                match particle::render_system(archive, assets, &particle.preset_path, &particle.place, time) {
                    Ok(rendered) => {
                        reconcile_particle_note(&mut omissions, particle.object, Ok(&rendered.unsupported));
                        PreparedLayer {
                            object: particle.object,
                            image: rendered.image,
                            left: 0,
                            top: 0,
                            blend: particle.blend,
                            warped: false,
                            warp_error: None,
                            composition: false,
                            texel_scale: (1.0, 1.0),
                            // Rolled inside the simulation, about the emitter.
                            roll: 0.0,
                            flip: (false, false),
                            warp: None,
                        }
                    }
                    Err(error) => {
                        reconcile_particle_note(&mut omissions, particle.object, Err(&error));
                        continue;
                    }
                }
            }
        };
        reconcile_warp_note(&mut omissions, &layer);
        layers.push(layer);
    }

    Layered {
        width: static_scene.width,
        height: static_scene.height,
        background: static_scene.background,
        layers,
        omissions,
        sources: static_scene.sources.clone(),
    }
}

/// The vertical field of view perspective particles are seen in where the scene names none (`perspectiveoverridefov`), in
/// degrees. The editor only wrote it from scene version 3 on, first as 95, which 1775577022's largest flakes bear out: 5.0 px
/// across in its author's preview, 5.3 at 95, and 3.9 at the scene camera's own 50.
const PARTICLE_FOV: f32 = 95.0;

/// Resolve a particle object's placement and blend, and run one simulation at
/// t=0 to learn which preset features it uses that we do not simulate.
fn static_particle<'a>(
    archive: &mut Archive,
    assets: Option<&Path>,
    canvas: &Canvas,
    scene: &Scene,
    object: &'a Object,
    anchor: &Anchor,
) -> Result<(StaticParticle<'a>, Vec<String>)> {
    let preset_path = object
        .particle
        .as_deref()
        .context("particle object names no preset")?
        .to_string();

    let (origin_x, origin_y) = to_pixels(canvas, anchor.origin.x, anchor.origin.y);
    let fov = scene.general.perspectiveoverridefov.unwrap_or(PARTICLE_FOV).clamp(1.0, 179.0);
    let place = particle::Placement {
        origin_px: Vec2::new(origin_x, origin_y),
        depth: anchor.origin.z,
        scene_px: to_pixels(canvas, 0.0, 0.0).into(),
        // What a parent tilts out of the canvas's plane is not followed; only its roll reaches here.
        turn: particle::Turn::new(Vec3 { z: anchor.roll, ..object.angles }, anchor.scale),
        eye: model::screen_of(canvas.ortho).1 / 2.0 / (fov.to_radians() / 2.0).tan(),
        perspective: false,
        spatial: false,
        px_per_unit: canvas.scale,
        canvas_px: (canvas.width, canvas.height),
        tint: GVec3::new(
            object.color.x * object.brightness,
            object.color.y * object.brightness,
            object.color.z * object.brightness,
        ),
        alpha: object.alpha,
        overrides: object.instanceoverride.unwrap_or_default(),
        tints_twice: scene.version < 5,
        seed: object.id.unsigned_abs(),
        max_sim_steps: particle::EXACT_SIM_STEPS,
        pointer: None,
        heard: None,
        released: std::sync::Arc::default(),
    };

    let blend = particle::layer_blend(archive, &preset_path);
    let rendered = particle::render_system(archive, assets, &preset_path, &place, 0.0)
        .with_context(|| format!("simulating {preset_path}"))?;

    Ok((StaticParticle { object, preset_path, place, blend }, rendered.unsupported))
}

/// `omissions_for` flags every object with animation layers as "keyframe
/// animation not applied". Once the layer is prepared we know better: drop the
/// note when the warp ran, or swap in the reason when it was attempted and
/// failed.
fn reconcile_warp_note(omissions: &mut Vec<String>, layer: &PreparedLayer) {
    let stale = format!("{}: keyframe animation not applied", model::label(layer.object));
    if layer.warped {
        omissions.retain(|note| *note != stale);
    } else if let Some(reason) = &layer.warp_error
        && let Some(note) = omissions.iter_mut().find(|note| **note == stale)
    {
        *note = format!("{}: puppet warp skipped ({reason})", model::label(layer.object));
    }
}

/// `omissions_for` flags every particle object as "particle system not
/// rendered". Replace that once we've tried: drop it when the system rendered
/// clean, or swap in what was skipped or why it failed.
fn reconcile_particle_note(
    omissions: &mut Vec<String>,
    object: &Object,
    outcome: Result<&[String], &anyhow::Error>,
) {
    let name = model::label(object);
    let stale = format!("{name}: particle system not rendered");
    let replacement = match outcome {
        Ok([]) => None,
        Ok(unsupported) => {
            Some(format!("{name}: particle system rendered without {}", unsupported.join(", ")))
        }
        Err(error) => Some(format!("{name}: particle system skipped ({error:#})")),
    };
    match replacement {
        Some(note) => {
            if let Some(slot) = omissions.iter_mut().find(|entry| **entry == stale) {
                *slot = note;
            } else {
                omissions.push(note);
            }
        }
        None => omissions.retain(|entry| *entry != stale),
    }
}

/// Draw every prepared layer onto the background in order, each under its own
/// blend mode. This is the one place layer compositing happens — `scene::render`
/// swaps processed images into the layers first, then calls here.
pub fn flatten(layered: &Layered) -> RgbaImage {
    let mut output = RgbaImage::from_pixel(layered.width, layered.height, layered.background);
    for layer in &layered.layers {
        // A composition layer's pixels are the frame beneath it, which a flat
        // overlay has no way to feed back through an effect chain.
        if layer.composition || layered.sources.contains(&layer.object.id) {
            continue;
        }
        let mut image = Cow::Borrowed(&layer.image);
        if layer.flip != (false, false) {
            mirror(image.to_mut(), layer.flip);
        }
        match rolled(&image, layer.roll) {
            Some((image, dx, dy)) => blit(&mut output, &image, layer.left + dx, layer.top + dy, layer.blend),
            None => blit(&mut output, &image, layer.left, layer.top, layer.blend),
        }
    }
    output
}

/// A layer image rolled about its own centre, as the live compositor draws it, and where its larger
/// bounding box starts relative to the unrolled one. `None` when there is no roll to apply.
///
/// 3490034653 frames its canvas with black bars rolled 90 degrees off the edges; drawn unrolled, two of
/// them covered the left and right thirds of every exported still.
fn rolled(image: &RgbaImage, roll: f32) -> Option<(RgbaImage, i64, i64)> {
    if roll.abs() < 1e-4 {
        return None;
    }
    #[expect(clippy::cast_precision_loss, reason = "layer sides are at most a few thousand pixels")]
    let (width, height) = (image.width() as f32, image.height() as f32);
    let (cos, sin) = (roll.cos().abs(), roll.sin().abs());
    // Less a hair, so a quarter turn's cos of -4e-8 does not grow the box by a pixel.
    let (out_w, out_h) = ((width * cos + height * sin - 1e-3).ceil(), (width * sin + height * cos - 1e-3).ceil());
    let mut source = tiny_skia::Pixmap::new(image.width(), image.height())?;
    for (dst, src) in source.pixels_mut().iter_mut().zip(image.pixels()) {
        let [red, green, blue, alpha] = src.0;
        *dst = tiny_skia::ColorU8::from_rgba(red, green, blue, alpha).premultiply();
    }
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a positive bounding box a few thousand wide")]
    let mut target = tiny_skia::Pixmap::new(out_w as u32, out_h as u32)?;
    let transform = tiny_skia::Transform::from_translate(-width / 2.0, -height / 2.0)
        .post_rotate(-roll.to_degrees())
        .post_translate(out_w / 2.0, out_h / 2.0);
    let paint = tiny_skia::PixmapPaint { quality: tiny_skia::FilterQuality::Bilinear, ..tiny_skia::PixmapPaint::default() };
    target.draw_pixmap(0, 0, source.as_ref(), &paint, transform, None);
    let (dx, dy) = ((width - out_w) / 2.0, (height - out_h) / 2.0);
    Some((crate::scene::particle::pixmap_to_rgba(&target), round_to_i64(dx), round_to_i64(dy)))
}

/// `dst + src·factor`, saturating at 255.
fn add_channel(dst: u8, src: u8, factor: f32) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0.0..=255.0 immediately before the cast"
    )]
    let sum = (f32::from(dst) + f32::from(src) * factor).round().clamp(0.0, 255.0) as u8;
    sum
}

/// Composite `layer` onto `canvas` at `(left, top)` under `blend`. `Over` is
/// exactly `image::imageops::overlay`; `Add` accumulates `dst + src·srcAlpha`
/// per colour channel and lifts the canvas alpha to the brighter of the two,
/// so an additive glow still shows over a transparent background.
fn blit(canvas: &mut RgbaImage, layer: &RgbaImage, left: i64, top: i64, blend: Blend) {
    if blend == Blend::Over {
        imageops::overlay(canvas, layer, left, top);
        return;
    }

    let (canvas_w, canvas_h) = (i64::from(canvas.width()), i64::from(canvas.height()));
    for (lx, ly, pixel) in layer.enumerate_pixels() {
        let (x, y) = (left + i64::from(lx), top + i64::from(ly));
        if x < 0 || y < 0 || x >= canvas_w || y >= canvas_h {
            continue;
        }
        #[expect(clippy::cast_sign_loss, clippy::cast_possible_truncation, reason = "bounds-checked to 0..width/height just above")]
        let target = canvas.get_pixel_mut(x as u32, y as u32);
        let [sr, sg, sb, sa] = pixel.0;
        let factor = f32::from(sa) / 255.0;
        target.0 = [
            add_channel(target.0[0], sr, factor),
            add_channel(target.0[1], sg, factor),
            add_channel(target.0[2], sb, factor),
            target.0[3].max(sa),
        ];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::model::Orthographic;

    fn canvas(width: u32, height: u32, resolution: Option<Resolution>) -> Canvas {
        canvas_for(Orthographic { width, height }, resolution, Framing::Whole).unwrap()
    }

    /// The anchor of a parentless object: its own transform, unmodified.
    fn own_anchor(object: &Object) -> Anchor {
        Anchor {
            origin: object.origin,
            scale: object.scale,
            slant: 0.0, roll: object.angles.z,
            visible: object.visible,
        }
    }

    fn scene_of(objects: &str) -> Scene {
        serde_json::from_str(&format!(
            r#"{{"general":{{"orthogonalprojection":{{"width":1920,"height":1080}}}},"objects":{objects}}}"#
        ))
        .unwrap()
    }

    #[test]
    fn a_tilted_group_leans_and_flattens_what_is_in_it() {
        // 3483456356's halo: turned in its own plane, in a group turned 70° about x.
        let node = |tilt, roll, (x, y)| super::Node {
            origin: Vec3::default(),
            scale: Vec3 { x, y, z: 1.0 },
            roll,
            tilt,
            visible: true,
            bone: None,
            depth: Vec3::default(),
        };
        let chain = [node((0.0, 0.0), -0.26, (5.0, -3.0)), node((-1.22, 0.0), -0.33, (1.3, 1.0))];
        let anchor = super::anchor_of(&chain);
        let whole = super::Mat4::from_rotation_z(-0.33)
            * super::Mat4::from_rotation_x(-1.22)
            * super::Mat4::from_scale(super::GVec3::new(1.3, 1.0, 1.0))
            * super::Mat4::from_rotation_z(-0.26)
            * super::Mat4::from_scale(super::GVec3::new(5.0, -3.0, 1.0));
        let corner = whole.transform_point3(super::GVec3::new(1.0, 1.0, 0.0));
        let (x, y) = (anchor.scale.x + anchor.slant * anchor.scale.y, anchor.scale.y);
        let (sin, cos) = anchor.roll.sin_cos();
        assert!((x * cos - y * sin - corner.x).abs() < 1e-4 && (x * sin + y * cos - corner.y).abs() < 1e-4);
        assert!(anchor.scale.y.abs() < 1.1, "flattened to a third: {}", anchor.scale.y);
        let square_on = super::anchor_of(&[node((0.0, 0.0), 0.4, (2.0, -2.0))]);
        assert!(square_on.slant.abs() < 1e-6 && (square_on.scale.y + 2.0).abs() < 1e-5);
    }

    #[test]
    fn a_cover_is_cut_to_the_shape_it_fills() {
        let cover = RgbaImage::from_fn(400, 200, |x, _| Rgba([u8::try_from(x / 2).unwrap(), 0, 0, 255]));
        let cut = |shape| super::cut_to(&cover, shape);
        assert_eq!(cut((64, 32)).dimensions(), (400, 200));
        assert_eq!((cut((200, 400)).dimensions(), cut((200, 400)).get_pixel(0, 0).0[0]), ((100, 200), 75));
        assert_eq!(cut((300, 300)).dimensions(), (200, 200));
        assert_eq!(cut((400, 100)).dimensions(), (400, 100));
        assert_eq!(cut((0, 0)).dimensions(), (200, 200));
    }

    #[test]
    fn a_mirrored_layer_is_turned_as_it_is_drawn() {
        let scene = scene_of(r#"[{"id":1,"origin":"0 0 0","scale":"-1 1 1"},{"id":2,"parent":1,"origin":"0 0 0","scale":"2 -1 1"}]"#);
        let anchors = resolve_anchors(&scene);
        assert_eq!((flips(&anchors[0]), flips(&anchors[1])), ((true, false), (true, true)));

        let (red, blue) = (image::Rgba([255, 0, 0, 255]), image::Rgba([0, 0, 255, 255]));
        let mut picture = RgbaImage::from_pixel(2, 1, red);
        picture.put_pixel(1, 0, blue);
        let layer = PreparedLayer {
            object: &scene.objects[0],
            image: picture,
            left: 0,
            top: 0,
            blend: Blend::Over,
            warped: false,
            warp_error: None,
            composition: false,
            texel_scale: (1.0, 1.0),
            roll: 0.0,
            flip: (true, false),
            warp: None,
        };
        let layered = Layered {
            width: 2,
            height: 1,
            background: image::Rgba([0, 0, 0, 255]),
            layers: vec![layer],
            omissions: Vec::new(),
            sources: HashSet::new(),
        };
        let drawn = flatten(&layered);
        assert_eq!((*drawn.get_pixel(0, 0), *drawn.get_pixel(1, 0)), (blue, red));
    }

    #[test]
    fn a_child_origin_is_relative_to_its_parent() {
        // `scene_example6` parks its sound objects at the scene origin by
        // hanging a (-960, -540) child off a (960, 540) parent; read
        // absolutely that lands a full screen off-canvas instead.
        let scene = scene_of(
            r#"[{"id":1,"origin":"960.0 540.0 0.0"},
                {"id":2,"parent":1,"origin":"-960.0 -540.0 0.0"}]"#,
        );
        let anchors = resolve_anchors(&scene);
        assert_eq!(anchors[1].origin, Vec3 { x: 0.0, y: 0.0, z: 0.0 });
    }

    #[test]
    fn a_parent_scale_multiplies_both_the_child_offset_and_its_own() {
        let scene = scene_of(
            r#"[{"id":1,"origin":"100.0 0.0 0.0","scale":"2.0 2.0 1.0"},
                {"id":2,"parent":1,"origin":"50.0 0.0 0.0","scale":"3.0 3.0 1.0"}]"#,
        );
        let anchors = resolve_anchors(&scene);
        // 100 + 2 * 50, and the scales compound.
        assert_eq!(anchors[1].origin.x, 200.0);
        assert_eq!(anchors[1].scale.x, 6.0);
    }

    #[test]
    fn camera_shake_follows_the_measured_sine_waves() {
        // 2992022633 with shake at amplitude 0.5, speed 0.6 (plan.md §4.35): 1 % of a 2160-unit canvas per unit
        // of amplitude, starting at +A across and 0 up, at speed² rad/s across and 4/3 of that up.
        let scene: Scene = serde_json::from_str(
            r#"{"general":{"orthogonalprojection":{"width":3840,"height":2160},
                           "camerashake":true,"camerashakeamplitude":0.5,"camerashakespeed":0.6}}"#,
        )
        .unwrap();
        let shake = Shake::of(&scene).unwrap();
        let (x, y) = shake.offset(0.0);
        assert!((x - 10.8).abs() < 1e-3 && y.abs() < 1e-6, "got {x}, {y}");
        let quarter = std::f32::consts::FRAC_PI_2 / 0.36;
        let (x, _) = shake.offset(quarter);
        assert!(x.abs() < 1e-3, "a quarter period across crosses zero, got {x}");
        let (_, y) = shake.offset(quarter * 0.75);
        assert!((y - 10.8).abs() < 1e-3, "and up peaks 4/3 as fast, got {y}");

        let still: Scene = serde_json::from_str(
            r#"{"general":{"orthogonalprojection":{"width":3840,"height":2160},"camerashakeamplitude":0.5}}"#,
        )
        .unwrap();
        assert!(Shake::of(&still).is_none());
    }

    #[test]
    fn a_layer_shakes_by_its_roots_parallax_depth() {
        // 3689822347: amount 0.21, the main image at depth (1.21, 1.10) moves 1.25x/1.23x as far as the camera.
        let scene: Scene = serde_json::from_str(
            r#"{"general":{"orthogonalprojection":{"width":3840,"height":2160},
                           "cameraparallax":true,"cameraparallaxamount":0.21},
                "objects":[{"id":1,"parallaxDepth":"1.21 1.10"},{"id":2,"parent":1,"parallaxDepth":"9 9"},
                           {"id":3,"parallaxDepth":"0 0"},{"id":4}]}"#,
        )
        .unwrap();
        let gains = camera_gains(&scene);
        assert!((gains[0].0 - 1.2541).abs() < 1e-4 && (gains[0].1 - 1.231).abs() < 1e-4, "got {:?}", gains[0]);
        assert_eq!(gains[1], gains[0], "a child shakes with its root");
        assert_eq!(gains[2], (1.0, 1.0));
        assert_eq!(gains[3], (1.21, 1.21), "a depth left out is 1");
    }

    #[test]
    fn a_rotated_parent_swings_its_child_around_it() {
        // A quarter turn counter-clockwise (scene space is y-up) carries a child 100 units to the right
        // up to 100 units above.
        let scene = scene_of(
            r#"[{"id":1,"origin":"960.0 540.0 0.0","angles":"0.0 0.0 1.5707964"},
                {"id":2,"parent":1,"origin":"100.0 0.0 0.0"}]"#,
        );
        let anchors = resolve_anchors(&scene);
        assert!((anchors[1].origin.x - 960.0).abs() < 1e-3, "got {}", anchors[1].origin.x);
        assert!((anchors[1].origin.y - 640.0).abs() < 1e-3, "got {}", anchors[1].origin.y);
    }

    #[test]
    fn a_child_turned_inside_an_uneven_parent_scales_along_its_own_axes() {
        // 3438699689's border: a line turned a quarter, 12.84 long and 0.07 thick, under a 0.135 × 0.01 parent.
        let scene = scene_of(
            r#"[{"id":1,"scale":"0.13469 0.01 1.0"},
                {"id":2,"parent":1,"scale":"12.84253 0.07425 1.0","angles":"0.0 0.0 -1.5707964"},
                {"id":3,"scale":"-1.0 1.0 1.0"},{"id":4,"parent":3,"angles":"0.0 0.0 0.3"}]"#,
        );
        let anchors = resolve_anchors(&scene);
        let near = |got: f32, want: f32| assert!((got - want).abs() < 1e-4, "got {got}, not {want}");
        near(anchors[1].scale.x, 0.128_425);
        near(anchors[1].scale.y, 0.010_001);
        near(anchors[1].roll, -std::f32::consts::FRAC_PI_2);
        // Seen in a mirror, a turn goes the other way.
        near(anchors[3].scale.x, -1.0);
        near(anchors[3].scale.y, 1.0);
        near(anchors[3].roll, -0.3);
    }

    #[test]
    fn a_positive_roll_turns_counter_clockwise_on_screen() {
        // A white pixel at the right end of a bar: a quarter turn counter-clockwise lifts it to the top.
        let mut bar = RgbaImage::new(9, 1);
        bar.put_pixel(8, 0, Rgba([255, 255, 255, 255]));
        let (image, _, _) = rolled(&bar, std::f32::consts::FRAC_PI_2).unwrap();
        let brightest = image.enumerate_pixels().max_by_key(|(_, _, pixel)| pixel[3]).map(|(_, y, _)| y).unwrap();
        assert!(brightest < image.height() / 2, "the marker went to row {brightest} of {}", image.height());
    }

    #[test]
    fn camera_parallax_pushes_roots_from_the_centre_and_children_follow() {
        // 3483456356's front flowers (plan.md §4.33): a root at depth 0.52 under amount 0.15, and a child of
        // the same depth that WE moves with its root and no further. A depth-0 root stays put.
        let scene: Scene = serde_json::from_str(
            r#"{"general":{"orthogonalprojection":{"width":3840,"height":2160},
                           "cameraparallax":true,"cameraparallaxamount":0.15},
                "objects":[{"id":169,"origin":"217.0 1156.0 0.0","parallaxDepth":"0.52 0.52"},
                           {"id":170,"parent":169,"origin":"491.0 32.0 0.0","parallaxDepth":"0.52 0.52"},
                           {"id":272,"origin":"3284.0 520.0 0.0","parallaxDepth":"0 0"},
                           {"id":104,"origin":"776.0 520.0 0.0"}]}"#,
        )
        .unwrap();
        let anchors = resolve_anchors(&scene);
        let shift = 0.15 * 0.52 * (217.0 - 1920.0);
        assert!((anchors[0].origin.x - (217.0 + shift)).abs() < 1e-3, "got {}", anchors[0].origin.x);
        assert!((anchors[1].origin.x - (217.0 + shift + 491.0)).abs() < 1e-3, "got {}", anchors[1].origin.x);
        assert!((anchors[2].origin.x - 3284.0).abs() < 1e-3);
        // Depth left out is 1, as 3689822347's audio bars show.
        assert!((anchors[3].origin.x - (776.0 + 0.15 * (776.0 - 1920.0))).abs() < 1e-3, "got {}", anchors[3].origin.x);

        let off: Scene = serde_json::from_str(
            r#"{"general":{"orthogonalprojection":{"width":3840,"height":2160},"cameraparallaxamount":0.15},
                "objects":[{"id":1,"origin":"217.0 1156.0 0.0","parallaxDepth":"0.52 0.52"}]}"#,
        )
        .unwrap();
        assert!((resolve_anchors(&off)[0].origin.x - 217.0).abs() < 1e-6, "parallax off moves nothing");
    }

    #[test]
    fn the_parallax_focus_follows_the_cursor_by_its_influence() {
        let scene: Scene = serde_json::from_str(
            r#"{"general":{"orthogonalprojection":{"width":2560,"height":1440},"cameraparallax":true,
                           "cameraparallaxamount":0.04,"cameraparallaxmouseinfluence":0.25},"objects":[]}"#,
        )
        .unwrap();
        let cursor = Cursor::at(&scene.general, [0.3, 0.3]);
        assert!((cursor.focus[0] - 0.45).abs() < 1e-6 && (cursor.focus[1] - 0.55).abs() < 1e-6, "got {:?}", cursor.focus);
    }

    #[test]
    fn the_parallax_comes_after_the_pointer() {
        let general = |delay: f32| {
            let text = format!(r#"{{"cameraparallax":true,"cameraparallaxmouseinfluence":0.5,"cameraparallaxdelay":{delay}}}"#);
            serde_json::from_str::<model::General>(&text).unwrap()
        };
        let now = Cursor::default().follow(&general(0.0), [1.0, 0.5], 0.01);
        assert_eq!((now.focus, now.pointer, now.last), ([0.75, 0.5], [1.0, 0.5], [0.5, 0.5]));
        let slow = Cursor::default().follow(&general(2.0), [1.0, 0.5], 0.03);
        assert!((slow.focus[0] - 0.525).abs() < 1e-4, "{:?}", slow.focus);
        assert_eq!(Cursor::default().follow(&general(3.0), [1.0, 0.5], 0.5).focus, [0.5, 0.5]);
        let there = (0..2000).fold(slow, |cursor, _| cursor.follow(&general(2.0), [1.0, 0.5], 0.016));
        assert_eq!((there.focus, there.last), ([0.75, 0.5], [1.0, 0.5]), "and comes to rest");
    }

    #[test]
    fn roll_accumulates_down_the_chain() {
        // A parent's rotation swings its children too, so a child under a
        // rotated parent rolls by the sum of both.
        let scene = scene_of(
            r#"[{"id":1,"angles":"0.0 0.0 0.5"},
                {"id":2,"parent":1,"name":"child","angles":"0.0 0.0 0.25","image":"models/a.json"}]"#,
        );
        let anchors = resolve_anchors(&scene);
        assert!((anchors[0].roll - 0.5).abs() < 1e-6);
        assert!((anchors[1].roll - 0.75).abs() < 1e-6, "got {}", anchors[1].roll);
    }

    #[test]
    fn only_an_out_of_plane_tilt_is_still_reported() {
        // Every compositor rolls a layer; only the live one leans it.
        let flat: Object =
            serde_json::from_str(r#"{"name":"a","image":"models/a.json","angles":"0.0 0.0 0.5"}"#).unwrap();
        assert_eq!(omissions_for(&flat), Vec::<String>::new());

        let tilted: Object =
            serde_json::from_str(r#"{"name":"b","image":"models/a.json","angles":"0.3 0.0 0.0"}"#).unwrap();
        assert_eq!(omissions_for(&tilted), vec![format!("b: {}", super::UPRIGHT)]);
    }

    #[test]
    fn a_quarter_turn_swaps_the_layer_s_sides_about_its_centre() {
        let image = RgbaImage::from_pixel(40, 20, Rgba([255, 0, 0, 255]));
        assert!(rolled(&image, 0.0).is_none());
        let (turned, dx, dy) = rolled(&image, std::f32::consts::FRAC_PI_2).unwrap();
        assert_eq!((turned.width(), turned.height()), (20, 40));
        assert_eq!((dx, dy), (10, -10), "the centre stays put");
        assert_eq!(turned.get_pixel(10, 20).0, [255, 0, 0, 255]);
    }

    #[test]
    fn a_hidden_layer_another_chain_samples_is_kept_as_a_source() {
        // 3450697231: the wings sample a hidden mask, which samples a hidden solid; a third hidden layer
        // nobody samples stays out.
        let scene = scene_of(
            r#"[{"id":21,"image":"models/a.json","effects":[{"file":"effects/blend/effect.json","passes":[
                    {"textures":[null,"_rt_imageLayerComposite_64378_a"]}]}]},
                {"id":64378,"visible":false,"image":"models/b.json","effects":[{"file":"effects/blend/effect.json",
                    "passes":[{"textures":[null,"_rt_imageLayerComposite_26429_a","_rt_imageLayerComposite_64378_a"]}]}]},
                {"id":26429,"visible":false,"image":"models/c.json"},
                {"id":5,"visible":false,"image":"models/d.json"}]"#,
        );
        let sources = hidden_sources(&scene, &resolve_anchors(&scene));
        assert_eq!(sources, HashSet::from([64378, 26429]));
        assert_eq!(layer_references(&scene.objects[1]).collect::<Vec<_>>(), [26429], "its own target is not another layer");
    }

    #[test]
    fn a_sampled_layer_is_finished_before_the_layers_sampling_it() {
        let order = source_order(&[21, 64378, 26429, 7], &[vec![64378], vec![26429], vec![], vec![]]);
        assert_eq!(order, [2, 3, 1, 0]);
        let cycle = source_order(&[1, 2], &[vec![2], vec![1]]);
        assert_eq!(cycle, [0, 1], "a cycle keeps scene order");
    }

    #[test]
    fn a_hidden_parent_hides_its_children() {
        let scene = scene_of(
            r#"[{"id":1,"visible":false},{"id":2,"parent":1},{"id":3,"parent":2,"image":"models/a.json"},
                {"id":4,"image":"models/a.json"}]"#,
        );
        let visible: Vec<bool> = resolve_anchors(&scene).iter().map(|anchor| anchor.visible).collect();
        assert_eq!(visible, [false, false, false, true]);
    }

    #[test]
    fn an_object_cycle_terminates_rather_than_hanging() {
        let scene = scene_of(
            r#"[{"id":1,"parent":2,"origin":"1.0 0.0 0.0"},
                {"id":2,"parent":1,"origin":"10.0 0.0 0.0"}]"#,
        );
        let anchors = resolve_anchors(&scene);
        assert_eq!(anchors.len(), 2);
    }

    #[test]
    fn scene_y_is_measured_up_from_the_bottom() {
        let canvas = canvas(3840, 2160, None);
        // The bottom edge of the scene is the last row of the image.
        assert_eq!(to_pixels(&canvas, 0.0, 0.0), (0.0, 2160.0));
        assert_eq!(to_pixels(&canvas, 0.0, 2160.0), (0.0, 0.0));
        assert_eq!(to_pixels(&canvas, 1920.0, 1080.0), (1920.0, 1080.0));
    }

    #[test]
    fn a_target_resolution_scales_scene_units() {
        let canvas = canvas(3840, 2160, Some(Resolution { width: 1920, height: 1080 }));
        assert_eq!(canvas.scale, 0.5);
        assert_eq!(to_pixels(&canvas, 3840.0, 0.0), (1920.0, 1080.0));
    }

    #[test]
    fn an_empty_canvas_is_rejected() {
        assert!(canvas_for(Orthographic { width: 0, height: 1080 }, None, Framing::Whole).is_err());
        assert!(canvas_for(Orthographic { width: 1920, height: 0 }, None, Framing::Whole).is_err());
    }

    /// The wallpaper case (plan.md §14.6): a 16:9 canvas on the 3420x2214
    /// screen §14.4 was measured on. The target is the screen exactly, and the
    /// 516 canvas pixels that fall outside it are cropped away rather than
    /// rendered — so the scale is the *looser* ratio and the left edge of the
    /// canvas lands off-target at x = -258.
    #[test]
    fn covering_a_screen_crops_the_canvas_instead_of_rendering_past_it() {
        let screen = Resolution { width: 3420, height: 2214 };
        let canvas = canvas_for(Orthographic { width: 3840, height: 2160 }, Some(screen), Framing::Cover)
            .expect("a valid canvas");

        assert_eq!((canvas.width, canvas.height), (3420, 2214), "the target is the screen, 1:1");
        assert!((canvas.scale - 2214.0 / 2160.0).abs() < 1e-6, "{}", canvas.scale);
        assert!((canvas.offset.0 - 258.0).abs() < 0.5, "{:?}", canvas.offset);
        assert!(canvas.offset.1.abs() < 0.5, "height is the binding side, so no vertical crop");

        // The canvas's own left and right edges sit symmetrically outside it,
        // which is what "covered, with nothing rendered off-screen" means.
        let (left, _) = to_pixels(&canvas, 0.0, 0.0);
        let (right, _) = to_pixels(&canvas, 3840.0, 0.0);
        assert!(left < 0.0 && right > 3420.0, "{left} .. {right}");
        assert!((left + (right - 3420.0)).abs() < 1.0, "the crop is centred: {left} vs {right}");
    }

    /// `Cover` on a screen that *is* the canvas's shape must be a no-op, or
    /// every ordinary 16:9 display would be paying for a crop it does not need.
    #[test]
    fn covering_a_matching_aspect_crops_nothing() {
        let target = Resolution { width: 1920, height: 1080 };
        let canvas = canvas_for(Orthographic { width: 3840, height: 2160 }, Some(target), Framing::Cover)
            .expect("a valid canvas");
        assert!((canvas.scale - 0.5).abs() < 1e-6, "{}", canvas.scale);
        assert!(canvas.offset.0.abs() < 0.5 && canvas.offset.1.abs() < 0.5, "{:?}", canvas.offset);
        assert_eq!(to_pixels(&canvas, 3840.0, 0.0), (1920.0, 1080.0));
    }

    #[test]
    fn scale_multiplies_the_declared_size() {
        let object: Object = serde_json::from_str(
            r#"{"size":"1100.0 730.0 0.0","scale":"1.07707 1.07707 1.0"}"#,
        )
        .unwrap();
        let texture = RgbaImage::new(4, 4);
        let (width, height) = extent(&object, &own_anchor(&object), &texture);
        assert!((width - 1184.777).abs() < 0.01, "got {width}");
        assert!((height - 786.261).abs() < 0.01, "got {height}");
    }

    #[test]
    fn a_sizeless_object_takes_its_extent_from_the_texture() {
        let object: Object = serde_json::from_str(r#"{"image":"models/a.json"}"#).unwrap();
        let texture = RgbaImage::new(512, 256);
        assert_eq!(extent(&object, &own_anchor(&object), &texture), (512.0, 256.0));
    }

    #[test]
    fn tinting_is_skipped_when_it_would_change_nothing() {
        let mut layer = RgbaImage::from_pixel(1, 1, Rgba([10, 20, 30, 40]));
        apply_tint(&mut layer, Vec3::splat(1.0), 1.0, 1.0);
        assert_eq!(layer.get_pixel(0, 0).0, [10, 20, 30, 40]);
    }

    #[test]
    fn alpha_and_brightness_multiply_through() {
        let mut layer = RgbaImage::from_pixel(1, 1, Rgba([200, 100, 50, 200]));
        apply_tint(&mut layer, Vec3::splat(1.0), 0.5, 0.5);
        assert_eq!(layer.get_pixel(0, 0).0, [100, 50, 25, 100]);
    }

    /// Recorded: 3494616159's picture at every place but this one scores 2.5 dB worse or more.
    #[test]
    fn a_canvas_not_quite_the_screens_shape_covers_it() {
        let odd = canvas(8192, 4606, Some(Resolution { width: 1920, height: 1080 }));
        let (left, top) = to_pixels(&odd, 0.0, 4606.0);
        assert!((left + 0.417).abs() < 1e-2 && top.abs() < 1e-2, "{left} {top}");
        assert_eq!(super::effect_size((8192.0 * odd.scale, 4606.0 * odd.scale), (1.0 / odd.scale, 1.0 / odd.scale)).unwrap().0, (8192, 4606));
        let other = canvas(1920, 1080, Some(Resolution { width: 960, height: 960 }));
        assert!((other.scale - 0.5).abs() < 1e-6, "another shape is not cropped");
    }

    /// Effects run on the pixels the author drew, whichever way the screen scales them.
    #[test]
    fn effects_run_at_the_authored_size() {
        assert_eq!(super::effect_size((960.0, 540.0), (2.0, 2.0)), Some(((1920, 1080), (1.0, 1.0))));
        assert_eq!(super::effect_size((3000.0, 3000.0), (0.5, 0.5)), Some(((1500, 1500), (1.0, 1.0))));
        assert_eq!(super::effect_size((1000.0, 1000.0), (1.05, 1.05)), None);
        assert_eq!(super::effect_size((1920.0, 1080.0), (5.0, 1.0)), None, "past what every GPU can hold");
    }

    #[test]
    fn a_texture_shrinks_by_averaging_without_moving() {
        // Alternate black and white columns: half size is flat grey, and a third keeps its place about the middle.
        let stripes = RgbaImage::from_fn(12, 12, |x, _| Rgba([if x % 2 == 0 { 0 } else { 255 }; 4]));
        assert!(super::minified(stripes, (0.0, 0.0), (6.0, 6.0), (6, 6)).pixels().all(|pixel| pixel.0 == [128; 4]));
        let step = RgbaImage::from_fn(12, 12, |x, _| Rgba([if x < 6 { 0 } else { 255 }; 4]));
        let shrunk = super::minified(step, (0.0, 0.0), (4.0, 4.0), (4, 4));
        let row: Vec<u8> = (0..4).map(|x| shrunk.get_pixel(x, 1).0[0]).collect();
        assert!(row[1].abs_diff(255 - row[2]) <= 1, "{row:?}");
        assert!(row[0] == 0 && row[3] == 255, "{row:?}");
    }

    /// 3749558337's picture is 2162 units tall on a canvas of 2160: at half size half a pixel hangs over each edge.
    #[test]
    fn a_picture_lands_between_pixels() {
        let object: Object = crate::json::from_slice(b"{}").unwrap();
        // Black to white by 20 a pixel: half a pixel up, every row is 10 brighter.
        let ramp = RgbaImage::from_fn(4, 10, |_, y| Rgba([u8::try_from(y * 20).unwrap(), 0, 0, 255]));
        let (image, left, top) = super::placed_tinted(&object, ramp.clone(), (3.0, -0.5, 4.0, 10.0));
        assert_eq!((left, top, image.dimensions()), (3, -1, (4, 10)));
        assert_eq!((1..9).map(|y| image.get_pixel(0, y).0[0]).collect::<Vec<_>>(), [10, 30, 50, 70, 90, 110, 130, 150]);
        let (whole, _, top) = super::placed_tinted(&object, ramp.clone(), (3.0, 2.0, 4.0, 10.0));
        assert!(whole == ramp && top == 2, "one on whole pixels is itself");
    }

    #[test]
    fn particles_and_effects_are_reported_rather_than_silently_dropped() {
        let particle: Object =
            serde_json::from_str(r#"{"name":"Ember","particle":"particles/presets/ember.json"}"#)
                .unwrap();
        assert_eq!(
            omissions_for(&particle),
            vec!["Ember: particle system not rendered"]
        );

        let effected: Object = serde_json::from_str(
            r#"{"name":"bg","image":"models/a.json",
                "effects":[{"file":"e.json","visible":true},
                           {"file":"f.json","visible":false}]}"#,
        )
        .unwrap();
        assert_eq!(
            omissions_for(&effected),
            vec!["bg: 1 effect(s) not applied"]
        );
    }

    #[test]
    fn over_blit_matches_imageops_overlay() {
        let mut a = RgbaImage::from_pixel(2, 2, Rgba([10, 20, 30, 255]));
        let mut b = a.clone();
        let layer = RgbaImage::from_pixel(2, 2, Rgba([200, 100, 50, 128]));
        blit(&mut a, &layer, 0, 0, Blend::Over);
        imageops::overlay(&mut b, &layer, 0, 0);
        assert_eq!(a, b);
    }

    #[test]
    fn additive_blit_accumulates_and_saturates() {
        let mut canvas = RgbaImage::from_pixel(1, 1, Rgba([100, 0, 200, 0]));
        // src 128 at alpha 128: contributes 128 * (128/255) ≈ 64.25 per channel.
        blit(&mut canvas, &RgbaImage::from_pixel(1, 1, Rgba([128, 128, 128, 128])), 0, 0, Blend::Add);
        assert_eq!(canvas.get_pixel(0, 0).0, [164, 64, 255, 128]);
    }

    #[test]
    fn additive_blit_clips_to_the_canvas() {
        let mut canvas = RgbaImage::from_pixel(2, 2, Rgba([0, 0, 0, 255]));
        // Placed one pixel off the top-left: only the (1,1) texel lands.
        blit(&mut canvas, &RgbaImage::from_pixel(2, 2, Rgba([50, 50, 50, 255])), -1, -1, Blend::Add);
        assert_eq!(canvas.get_pixel(0, 0).0, [50, 50, 50, 255]);
        assert_eq!(canvas.get_pixel(1, 0).0, [0, 0, 0, 255]);
        assert_eq!(canvas.get_pixel(1, 1).0, [0, 0, 0, 255]);
    }

    #[test]
    fn a_plain_layer_has_nothing_to_report() {
        let object: Object = serde_json::from_str(r#"{"name":"bg","image":"models/a.json"}"#).unwrap();
        assert_eq!(omissions_for(&object), Vec::<String>::new());
    }

    #[test]
    fn a_layer_belongs_to_the_compositions_above_it() {
        let scene: Scene = serde_json::from_str(
            r#"{"camera": {}, "general": {}, "objects": [
                {"id": 1}, {"id": 2, "parent": 1}, {"id": 3, "parent": 2}, {"id": 4, "parent": 3},
                {"id": 5, "parent": 6}, {"id": 6, "parent": 5}
            ]}"#,
        )
        .expect("scene parses");
        let holders = HashMap::from([(1, 0), (3, 1)]);
        assert_eq!(holders_of(&scene.objects, 4, &holders), [3, 1], "through the plain group 2, nearest first");
        assert_eq!(holders_of(&scene.objects, 3, &holders), [1], "a composition does not hold itself");
        assert!(holders_of(&scene.objects, 5, &holders).is_empty(), "a parent cycle ends");
    }

    #[test]
    fn an_aligned_layer_hangs_from_its_origin_and_scales_about_it() {
        let canvas = Canvas { ortho: Orthographic { width: 1920, height: 1080 }, scale: 1.0, width: 1920, height: 1080, offset: (0.0, 0.0) };
        let object = |alignment: &str| -> Object {
            serde_json::from_str(&format!(r#"{{"image":"models/a.json","alignment":"{alignment}"}}"#)).expect("object parses")
        };
        let anchor = Anchor { origin: Vec3 { x: 100.0, y: 1000.0, z: 0.0 }, ..Anchor::default() };
        let corner = |alignment: &str| aligned_corner(&canvas, &object(alignment), &anchor, (40.0, 20.0));
        assert_eq!(corner("center"), (80.0, 70.0));
        assert_eq!(corner("topleft"), (100.0, 80.0));
        assert_eq!(corner("bottomright"), (60.0, 60.0));
        // A `left` progress bar scripted to three times its length keeps its left end where it was.
        let view = View::of(&canvas);
        assert_eq!(view.follow((120.0, 80.0), &anchor, &anchor, (3.0, 1.0)), (160.0, 80.0));
        // A quarter turn counter-clockwise swings it to run up from its origin.
        let turned = Anchor { roll: std::f32::consts::FRAC_PI_2, ..anchor };
        let (x, y) = view.follow((120.0, 80.0), &anchor, &turned, (1.0, 1.0));
        assert!((x - 100.0).abs() < 1e-3 && (y - 60.0).abs() < 1e-3, "({x}, {y})");
    }
}
