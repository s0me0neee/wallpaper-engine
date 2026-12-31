//! A live window that plays a whole scene in real time.
//!
//! Unlike `export`, which renders one frame with a throwaway headless context,
//! this attaches a GL context to a visible window and, every frame at
//! wall-clock `g_Time`:
//!
//! - re-skins each puppet-warp layer and re-simulates each particle system on
//!   the CPU, uploading the fresh image;
//! - runs every image layer's own compiled effect chain over its texture;
//! - composites the processed layers in z-order, honouring each layer's blend
//!   mode, into one canvas-sized target that is then blitted to the window.
//!
//! The decode/compile/parse groundwork (`compose::prepare_static`,
//! `render::prepare_effect_chain`) happens once when the window opens; only the
//! per-frame work above repeats. Scripts, the pointer, the song that is playing
//! and what the machine sounds like reach it each frame too, and `sound.rs`
//! plays the wallpaper's own music beside it. A video wallpaper is a scene of
//! one layer here (`scene::film`).

use crate::audio::Ear;
use crate::export::ffmpeg::Source;
use crate::desktop::{self, Presentation};
use crate::export::Resolution;
use crate::media::Media;
use crate::pkg::Archive;
use crate::render::{bloom, capture, mesh, particles, pass, skin, timer, yuv};
use crate::scene::compose::{self, StaticItem};
use crate::scene::mesh::Surface as Painted;
use crate::scene::model::{self, Blend, Scene};
use crate::scene::puppet::ClipPose;
use crate::scene::{light, particle, scripting, text, video};
use crate::scene::render::{self, EffectChain};
use crate::shader::shim;
use crate::sound::{self, Order, Player, Track, Wish};
use anyhow::{Context, Result, anyhow};
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, NotCurrentGlContext, PossiblyCurrentContext, Version};
use glutin::display::{GetGlDisplay, GlDisplay};
use glutin::surface::{GlSurface, Surface, SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use glutin_winit::{DisplayBuilder, GlWindow};
use glam::Mat4;
use image::RgbaImage;
use raw_window_handle::HasWindowHandle;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use rayon::prelude::*;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{Key, NamedKey};
use winit::monitor::MonitorHandle;
use winit::window::{Window, WindowId};

/// `--fps`, `--scale` and `--resolution`: `fps` `None` takes the display's refresh rate and `Some(0.0)`
/// uncaps; `scale` `None` fits the canvas to the display, or to `resolution` in its place.
#[derive(Clone, Copy)]
pub struct Pacing {
    pub fps: Option<f32>,
    pub scale: Option<f32>,
    pub resolution: Option<Resolution>,
    /// How loud the scene's own sounds are, 0 to 1; none are read at 0.
    pub volume: f32,
}

/// Open a window and play `scene` in it until it is closed.
///
/// `background` makes it the desktop background instead of a titled window;
/// everything below draws the same frames either way.
pub fn run(
    archive: &mut Archive,
    scene: &Scene,
    scripts: Option<scripting::ScriptHost>,
    assets: Option<&Path>,
    title: &str,
    (background, standing): (Option<desktop::Settings>, desktop::Standing),
    pacing: Pacing,
) -> Result<()> {
    // The groundwork is deliberately *not* done here: which resolution to
    // decode at depends on the monitor, and only an `ActiveEventLoop` can name
    // one. So does the unsimulated report, which depends on which layer chains
    // compile — both happen in `open_window`.
    let presentation = if background.is_some() { Presentation::Background } else { Presentation::Window };
    let event_loop = desktop::event_loop(presentation)?;
    let sounds = Sounds::open(archive, scene, pacing.volume);
    let mut app = App {
        title: title.to_string(),
        failed: None,
        archive,
        scene,
        assets: assets.map(Path::to_path_buf),
        presentation,
        background,
        standing,
        watch: None,
        paused: None,
        fps: pacing.fps,
        scale: pacing.scale,
        resolution: pacing.resolution,
        static_scene: None,
        headers: shim::headers(),
        start: Instant::now(),
        state: None,
        scripted: Scripted::new(scripts, scene),
        pointer: Pointer::new(scene),
        ear: None,
        sounds,
    };
    event_loop.run_app(&mut app).context("running the simulator window")?;
    app.failed.map_or(Ok(()), |error| Err(error).context("opening the simulator window"))
}

struct App<'a> {
    title: String,
    /// Why the window never opened.
    failed: Option<anyhow::Error>,
    archive: &'a mut Archive,
    scene: &'a Scene,
    assets: Option<PathBuf>,
    presentation: Presentation,
    background: Option<desktop::Settings>,
    standing: desktop::Standing,
    /// Looks after the window, from its first frame on.
    watch: Option<desktop::Watch>,
    /// Since when it has been paused.
    paused: Option<Instant>,
    /// `--fps`; `None` takes the display's refresh rate, `Some(0.0)` uncaps.
    fps: Option<f32>,
    /// `--scale`; `None` fits the canvas to the display.
    scale: Option<f32>,
    /// `--resolution`: the screen size to render for, in place of the display's.
    resolution: Option<Resolution>,
    /// Built by `open_window`, once the monitor it will render for is known.
    static_scene: Option<compose::StaticScene<'a>>,
    headers: HashMap<String, String>,
    start: Instant,
    state: Option<State>,
    scripted: Option<Scripted>,
    pointer: Pointer,
    /// Listens to what the machine is playing, when anything of the scene moves with it.
    ear: Option<Ear>,
    sounds: Option<Sounds>,
}

/// The scene's own music and ambience.
struct Sounds {
    player: Player,
    /// The objects they are, in the player's order.
    objects: Vec<usize>,
    volume: f32,
}

impl Sounds {
    /// `None` when there are none, nothing plays them here, or this is a dump.
    fn open(archive: &mut Archive, scene: &Scene, volume: f32) -> Option<Self> {
        if volume <= 0.0 || std::env::var_os("SIMULATE_DUMP").is_some() {
            return None;
        }
        let mut objects = Vec::new();
        let mut tracks = Vec::new();
        for (index, object) in scene.objects.iter().enumerate() {
            if let Some(film) = object.film.as_ref().filter(|film| film.sound) {
                objects.push(index);
                let period = (film.seconds > 0.0).then_some(film.seconds);
                tracks.push(Track { files: vec![film.source.clone()], order: Order::Loop, period });
            }
            let Some(files) = &object.sound else { continue };
            let files = files.iter().filter_map(|file| Some(Source::Held(archive.read(file).ok()?.into()))).collect();
            let order = match object.playbackmode.as_deref() {
                Some("random") => Order::Random(object.mintime, object.maxtime),
                Some("single") => Order::Single,
                _ => Order::Loop,
            };
            objects.push(index);
            tracks.push(Track { files, order, period: None });
        }
        if objects.is_empty() {
            return None;
        }
        let quiet = vec![Wish { volume: 0.0, state: sound::State::Waits, starts: 0, at: None }; objects.len()];
        Player::new(tracks, quiet).map(|player| Sounds { player, objects, volume })
    }

    /// Play them as the scripts have them now, or none while `paused`.
    fn play(&self, scene: &Scene, scripted: Option<&Scripted>, clock: f64, paused: bool) {
        let wish = |&index: &usize| {
            let object = &scene.objects[index];
            let layer = scripted.and_then(|scripted| scripted.layers.get(index));
            let (state, starts, volume) =
                layer.and_then(|layer| layer.sound).unwrap_or((if object.startsilent { 2 } else { 0 }, 0, object.volume));
            let seen = scripted.and_then(|scripted| scripted.now.get(index)).map_or(object.visible, |anchor| anchor.visible);
            let state = match state {
                2 => sound::State::Stopped,
                0 if seen && !paused => sound::State::Plays,
                _ => sound::State::Waits,
            };
            // A video's sound goes by the setting itself, and what a scene plays by its square (both recorded).
            let volume = if object.film.is_some() { self.volume.sqrt() } else { volume * self.volume };
            Wish { volume, state, starts, at: object.film.as_ref().map(|_| clock) }
        };
        self.player.wish(self.objects.iter().map(wish).collect());
    }
}

/// Tell the chains, the particles and the scripts what the machine is playing at `time`.
fn listen(ear: &mut Ear, layers: &mut [LiveLayer], scripted: Option<&Scripted>, time: f32) {
    let Some(heard) = ear.listen(time) else { return };
    if let Some(host) = scripted.and_then(|scripted| scripted.host.as_ref())
        && let Err(error) = host.listen(heard)
    {
        eprintln!("  {error:#}");
    }
    let heard = Arc::new(heard.clone());
    for layer in layers {
        if let LiveKind::Particle { placement, .. } | LiveKind::ParticleGpu { placement, .. } = &mut layer.kind {
            placement.heard = Some(Arc::clone(&heard));
        }
        if let Some(chain) = layer.chain.as_ref().filter(|chain| chain.listens()) {
            chain.heard.replace(Some(Arc::clone(&heard)));
            layer.drawn.set(false);
        }
    }
}

/// Whether anything of the scene moves with sound.
fn listens(scene: &Scene, layers: &[LiveLayer]) -> bool {
    let kind = |kind: &LiveKind| matches!(kind, LiveKind::Particle { presets, .. } | LiveKind::ParticleGpu { presets, .. } if particle::listens(presets));
    let scripts = || scene.objects.iter().flat_map(|object| &object.scripts).any(|script| script.script.contains("registerAudioBuffers"));
    layers.iter().any(|layer| kind(&layer.kind) || layer.chain.as_ref().is_some_and(EffectChain::listens)) || scripts()
}

/// Where the pointer is.
struct Pointer {
    /// In fractions of the canvas from its top left, once it has been over the window.
    at: Option<(f32, f32)>,
    /// What shaders and the camera's parallax make of it, and when that was last worked out.
    cursor: compose::Cursor,
    clock: f32,
    /// Whether its button is down.
    held: bool,
}

impl Pointer {
    fn new(scene: &Scene) -> Self {
        Pointer { at: compose::pinned_cursor(), cursor: compose::Cursor::of(scene), clock: 0.0, held: std::env::var_os("SIMULATE_CLICK").is_some() }
    }

    /// Let the parallax follow it until `time`, and tell the chains and the particles where it is.
    fn follow(&mut self, scene: &Scene, static_scene: &compose::StaticScene<'_>, layers: &mut [LiveLayer], time: f32) {
        let pointer = self.at.map_or(self.cursor.pointer, |(x, y)| [x, y]);
        let step = time - self.clock;
        let cursor = compose::Cursor { held: self.held, ..self.cursor.follow(&scene.general, pointer, step) };
        self.clock = time;
        let moved = cursor != std::mem::replace(&mut self.cursor, cursor);
        let place = self.at.zip(scene.general.orthographic).map(|((x, y), canvas)| {
            // The camera magnifies the finished frame about its middle.
            let [x, y] = [x, y].map(|at| (at - 0.5) / static_scene.zoom + 0.5);
            #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
            let (width, height) = (canvas.width as f32, canvas.height as f32);
            glam::Vec2::new(x * width, (1.0 - y) * height)
        });
        for layer in layers {
            if let LiveKind::Particle { placement, .. } | LiveKind::ParticleGpu { placement, .. } = &mut layer.kind {
                placement.pointer = place;
            }
            // At a pinned time no frame is any time after another.
            if let Some(chain) = layer.chain.as_ref().filter(|_| step > 0.0 && std::env::var_os("SIMULATE_TIME").is_none()) {
                chain.step.set(step);
            }
            if let Some(chain) = layer.chain.as_ref().filter(|_| moved) {
                chain.cursor.set(cursor);
                if chain.follows_pointer() {
                    layer.drawn.set(false);
                }
            }
        }
    }
}

/// What the pointer's button did since the scripts last heard of it.
#[derive(Clone, Copy, Default)]
struct Button {
    pressed: bool,
    released: bool,
}

/// What drives the scene's values frame to frame: its scripts, and what they last left the layers as, and
/// its keyframe tracks.
struct Scripted {
    host: Option<scripting::ScriptHost>,
    /// How far the scripts have been stepped.
    clock: f32,
    layers: Vec<scripting::LayerState>,
    /// The value of each script not bound to a layer field, by binding.
    values: Vec<serde_json::Value>,
    bloom: Option<scripting::SceneBloom>,
    /// Every object's anchor as prepared, and as the scripts have it now.
    base: Vec<compose::Anchor>,
    now: Vec<compose::Anchor>,
    /// Where every object stands in space now; empty in a scene with nothing in three dimensions.
    stands: Vec<Mat4>,
    /// `(child, parent)` for each object hung from a puppet's bone, which it follows (`compose::attachments`).
    hung: Vec<(usize, usize)>,
    /// The objects whose scripts hear of the pointer, where it is in fractions of the canvas from the top left, and what
    /// its button has done since they last heard.
    pressable: Vec<usize>,
    pointer: Option<(f32, f32)>,
    /// `compose::Cursor::focus`, for the camera's parallax.
    focus: [f32; 2],
    button: Button,
    /// What the media player plays, when the scene asks.
    media: Option<Media>,
    reported: bool,
    stopped: bool,
}

impl Scripted {
    /// `None` when nothing in the scene moves by script, with the pointer, or by a track `simulate` does not already play.
    fn new(host: Option<scripting::ScriptHost>, scene: &Scene) -> Option<Self> {
        let tracked = scene.objects.iter().flat_map(|object| &object.tracks).any(|track| track.path != "alpha");
        let hung = compose::attachments(&scene.objects);
        if let (Some(host), Some(pinned)) = (&host, compose::pinned_cursor()) {
            point_scripts(host, pinned);
        }
        let media = Media::open(scene);
        let leans = compose::Parallax::of(scene).is_some() && scene.general.cameraparallaxmouseinfluence != 0.0;
        (host.is_some() || tracked || !hung.is_empty() || media.is_some() || leans).then(|| Scripted {
            host,
            clock: 0.0,
            layers: Vec::new(),
            values: Vec::new(),
            bloom: None,
            base: compose::resolve_anchors(scene),
            now: compose::resolve_anchors(scene),
            stands: Vec::new(),
            hung,
            pressable: scripting::pressable(scene),
            pointer: compose::pinned_cursor(),
            focus: compose::Cursor::of(scene).focus,
            button: Button::default(),
            media,
            reported: false,
            stopped: false,
        })
    }
}

fn point_scripts(host: &scripting::ScriptHost, at: (f32, f32)) {
    if let Err(error) = host.point_at(at) {
        eprintln!("  {error:#}");
    }
}

/// Where `at`, in window pixels, is over a canvas of `content` shown whole in the window, in fractions of the canvas from
/// its top left. The bars beside it count as its edge.
fn over_canvas(at: (f64, f64), content: (u32, u32), window: (i32, i32), fit: pass::Fit) -> (f32, f32) {
    let (left, bottom, width, height) = pass::fit_rect(content, window, fit);
    let top = window.1 - bottom - height;
    let part = |at: f64, from: i32, size: i32| {
        #[expect(clippy::cast_possible_truncation, reason = "a fraction between 0 and 1")]
        let part = ((at - f64::from(from)) / f64::from(size.max(1))).clamp(0.0, 1.0) as f32;
        part
    };
    (part(at.0, left, width), part(at.1, top, height))
}

/// The clips `object` plays at `time`: what its scripts left them at, or as published in a scene without any.
fn clips_of<'l>(layers: &'l [scripting::LayerState], object_index: usize, object: &model::Object, time: f32) -> Cow<'l, [ClipPose]> {
    match (layers.get(object_index), &object.puppet) {
        (Some(state), _) => Cow::Borrowed(&state.clips),
        (None, Some(puppet)) => Cow::Owned(model::published_clips(object, puppet, time)),
        (None, None) => Cow::Borrowed(&[]),
    }
}

/// The frame track `track` of object `object_index` is on at `time`: where the scripts have it, or by the clock.
fn track_frame(layers: &[scripting::LayerState], object_index: usize, index: usize, track: &model::Track, time: f32) -> f32 {
    let played = layers.get(object_index).and_then(|state| state.tracks.get(index));
    played.copied().unwrap_or_else(|| model::frame_at(track, time))
}

/// The tracks that have the last word on their values, with their indices: those no script drives too.
fn plain_tracks(object: &model::Object) -> impl Iterator<Item = (usize, &model::PropertyTrack)> {
    object.tracks.iter().enumerate().filter(|(_, track)| !track.scripted)
}

/// Where and how strongly a layer lands this frame.
#[derive(Clone, Copy)]
struct Placement {
    rect: pass::Area,
    roll: f32,
    /// `compose::Anchor::slant`; not for a text, which draws its own glyphs turned, nor for what shows the frame.
    slant: f32,
    /// `LiveLayer::flip`, turned over again for each scale that a script has given the other sign.
    flip: (bool, bool),
    alpha: f32,
    /// The colour a script gives a layer drawn as it is (`LiveLayer::tinted`).
    tint: [f32; 3],
}

/// Which per-frame work a live layer needs before it is composited.
#[expect(clippy::large_enum_variant, reason = "one a layer, a few dozen in all, and never moved about")]
enum LiveKind {
    /// A plain image layer: texture uploaded once, never changes.
    Image,
    /// An animated texture: `static_scene.items[item]`'s sheet, cut and re-uploaded at `size` whenever the frame
    /// it is on differs from `shown`.
    Sheet { item: usize, shown: usize, size: (u32, u32) },
    /// A text layer whose string a script drives (a clock): redrawn in `style` into `frame`'s box whenever
    /// the script's string differs from `shown`. The rect follows the string, since it covers the ink too.
    Text { style: Box<text::Style>, shown: String, frame: text::Frame },
    /// A video texture, decoded on the scene clock and re-uploaded when its
    /// frame changes, then tinted the way `compose` tints a still layer. `gpu` converts a 4:2:0 frame's
    /// planes straight into the layer's texture; without it swscale converts on the CPU.
    Video { video: video::Playback, tint: (model::Vec3, f32, f32), gpu: Option<Box<yuv::Yuv>> },
    /// A puppet-warp layer: `static_scene.items[item]` is re-skinned each frame, on the GPU into `skin`.
    Puppet { item: usize, skin: Box<skin::Skin> },
    /// A composition layer: its input is the frame as composited so far,
    /// cropped to the layer's own rectangle into `region` each frame, then run
    /// through the layer's chain and drawn back over the same rectangle.
    Composition {
        region: pass::Target,
        /// It starts transparent instead of from the frame (`Object::copy_background`).
        isolated: bool,
        /// Indices of the layers stacked into it before its chain runs (`group_layers`).
        members: Vec<usize>,
    },
    /// A particle system re-simulated each frame and drawn on the GPU as
    /// instanced quads — no CPU fill and no per-frame upload, which is where
    /// the live frame budget went (plan.md §4.16, §4.17).
    ///
    /// `ground` decides where they land, and `placement` follows it: onto the
    /// frame itself at full canvas resolution, or into the shared scratch
    /// target at `particle_gpu_scale` of it. `presets` is parsed once so the
    /// redraw never re-reads the archive, and `sprites` is one texture per
    /// entry in `table`.
    ParticleGpu {
        placement: particle::Placement,
        preset_path: String,
        presets: HashMap<String, particle::Preset>,
        table: particle::SpriteTable,
        sprites: Vec<particles::Sprite>,
        /// Whether this system can blend straight onto the frame, or needs a
        /// scratch layer of its own first.
        ground: particles::Ground,
        /// Each particle's integration so far, so a frame only adds the steps since the last.
        cache: particle::SimCache,
    },
    /// A particle system that carries effects, and so still rasterizes on the
    /// CPU: its chain needs a straight-alpha texture of a fixed size, which is
    /// not what the GPU pass produces. No corpus scene has one — every
    /// particle object in all eight scenes declares zero effects — so this is
    /// the path that keeps a wallpaper that does have one rendering, at the
    /// old speed, rather than a shape the fast path has to bend around.
    ///
    /// `placement` may cover a fraction of the real canvas (soft glows survive
    /// a bilinear upscale, and a full-res tiny-skia raster every frame is what
    /// pins a big scene to single digits); the compositor stretches it back.
    Particle {
        placement: particle::Placement,
        preset_path: String,
        presets: HashMap<String, particle::Preset>,
        /// Recoloured sprites, kept for the life of the window: rebuilding
        /// them is a pass over every pixel of a 1024x1024 sprite, which costs
        /// more per frame than simulating the particles that use it.
        tints: particle::TintCache,
    },
    /// A 3D model, drawn straight into the frame.
    Model { shape: mesh::Shape, albedo: Option<glow::Texture>, masks: Option<glow::Texture>, surface: Painted },
}

/// Put a model on the GPU.
fn live_model(gl: &glow::Context, model: &compose::StaticModel<'_>) -> Result<LiveKind> {
    let upload = |texture: &Option<(RgbaImage, bool)>| {
        texture.as_ref().map(|(image, repeats)| mesh::upload_texture(gl, image, *repeats)).transpose()
    };
    Ok(LiveKind::Model {
        shape: mesh::shape_of(gl, &model.mesh)?,
        albedo: upload(&model.albedo)?,
        masks: upload(&model.masks)?,
        surface: model.mesh.surface.clone(),
    })
}

/// Parse a particle system once and draw its first frame, leaving behind the
/// state the per-frame redraw needs.
fn live_particle(
    archive: &mut Archive,
    assets: Option<&Path>,
    system: &compose::StaticParticle<'_>,
    sim_scale: f32,
) -> Result<(image::RgbaImage, LiveKind)> {
    let placement = scaled_placement(&system.place, sim_scale);
    let presets = particle::collect_system(archive, assets, &system.preset_path)
        .with_context(|| format!("loading {}", system.preset_path))?;
    let mut tints = particle::TintCache::new();
    let image = particle::render_system_from(&presets, &system.preset_path, &placement, 0.0, &mut tints)
        .with_context(|| format!("simulating {}", system.preset_path))?
        .image;
    let kind = LiveKind::Particle { placement, preset_path: system.preset_path.clone(), presets, tints };
    Ok((image, kind))
}

/// Parse a particle system once and upload one texture per sprite it draws
/// with, leaving every frame's work to the GPU pass.
fn gpu_particle(
    gl: &glow::Context,
    archive: &mut Archive,
    assets: Option<&Path>,
    system: &compose::StaticParticle<'_>,
    scale: f32,
    layered: bool,
    hdr: bool,
) -> Result<LiveKind> {
    let ceiling = if hdr { f32::MAX } else { 1.0 };
    let presets = particle::collect_system(archive, assets, &system.preset_path)
        .with_context(|| format!("loading {}", system.preset_path))?;
    let uniform = particle::uniform_blend(&presets) == Some(system.blend);
    let ground = if layered || !uniform { particles::Ground::Fresh } else { particles::Ground::Over };
    let table = particle::sprite_table(&presets);
    let mut sprites = Vec::with_capacity(particle::sprite_count(&table));
    for slot in 0..particle::sprite_count(&table) {
        // A preset with no sprite still takes a slot: the draw list indexes
        // this by number, so skipping one would shift every sprite after it.
        let (texture, size) = match particle::sprite_levels(&presets, &table, slot) {
            Some(levels @ [image, ..]) => (pass::upload_levels(gl, levels)?, image.dimensions()),
            _ => (pass::solid_texture(gl, [0, 0, 0, 0])?, (1, 1)),
        };
        let shading = particle::shading(&presets, &table, slot);
        let refraction = match &shading {
            Some(shading) if shading.refracts => {
                let upload = |(levels, zero)| anyhow::Ok((pass::upload_levels(gl, levels)?, zero));
                Some(particles::Refraction { normal: shading.normal.map(upload).transpose()?, amount: shading.amount })
            }
            _ => None,
        };
        let overbright = shading.map_or(1.0, |shading| shading.overbright);
        sprites.push(particles::Sprite { texture, size, overbright, ceiling, refraction });
    }
    // Drawing onto the frame means drawing at the frame's resolution — which
    // is also the sharpest these have ever been, the CPU raster having had to
    // shrink them to stay affordable at all.
    let placement = match ground {
        particles::Ground::Over => particle::Placement { max_sim_steps: LIVE_SIM_STEPS, ..system.place.clone() },
        particles::Ground::Fresh => scaled_placement(&system.place, scale),
    };
    Ok(LiveKind::ParticleGpu {
        placement,
        preset_path: system.preset_path.clone(),
        presets,
        table,
        sprites,
        ground,
        cache: particle::SimCache::default(),
    })
}

/// Size the shared scratch target at this fraction of the canvas.
///
/// Only a system that cannot blend straight onto the frame draws here — one
/// mixing `additive` and `translucent` presets, or whose layer carries a
/// `colorBlendMode` or an alpha track. Those pay a canvas-sized composite each,
/// which is what actually costs on a big scene (§4.17), so the target they
/// composite *from* is kept small; the tiers are far gentler than the CPU
/// raster's because the fill itself is no longer the constraint.
///
/// Soft additive sprites survive a bilinear upscale, which is what makes this
/// legitimate rather than a fudge: these presets are fog, smoke, rain and
/// embers, not line art.
fn particle_gpu_scale(canvas: (u32, u32), systems: usize) -> f32 {
    let base = match canvas.0.max(canvas.1) {
        0..=1999 => 1.0,
        2000..=3199 => 0.75,
        _ => 0.5,
    };
    let crowded = match systems {
        0..=8 => 1.0,
        9..=20 => 0.85,
        _ => 0.7,
    };
    base * crowded
}

/// Simulate particles into a canvas this fraction of the real one when the real
/// one is large. The soft additive sprites these presets use survive a bilinear
/// upscale, and the raster + per-frame texture upload both scale with the pixel
/// count, so a big scene drops to ~0.4 (≈1/6 the pixels).
///
/// `systems` halves it again past a handful, because every system pays the full
/// canvas cost — allocate, clear, raster, demultiply, upload — whether it
/// covers the screen or a corner of it. `scene_example8` has 35 of them over 4K
/// and spends its entire frame here; the same scene at half scale looks the
/// same, these being fog and smoke.
fn particle_sim_scale(canvas: (u32, u32), systems: usize) -> f32 {
    let base = match canvas.0.max(canvas.1) {
        0..=1999 => 1.0,
        2000..=3199 => 0.5,
        _ => 0.4,
    };
    let crowded = match systems {
        0..=8 => 1.0,
        9..=20 => 0.75,
        _ => 0.6,
    };
    base * crowded
}

/// Per-particle integration steps for the live sim.
///
/// The simulation is stateless — every frame re-integrates every live particle
/// from its birth — so this cap is what stops the per-frame cost climbing as
/// particles age. 90 steps spread over a particle's whole life is a coarse
/// `dt`, and invisible on the drifting sprites these presets use: fog, smoke
/// and embers under constant velocity plus gentle turbulence. It is the
/// difference between `scene_example8` settling at 22 fps and sliding from 14
/// down to 5 as its 35 systems fill up.
const LIVE_SIM_STEPS: u32 = 90;

/// `place` rescaled so a `scale`-of-canvas simulation lands in the same spots,
/// and capped to the live per-particle step budget.
fn scaled_placement(place: &particle::Placement, scale: f32) -> particle::Placement {
    let down = |side: u32| -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a wallpaper canvas side is a few thousand px; scaled down and rounded it stays a small positive integer"
        )]
        let scaled = (f64::from(side) * f64::from(scale)).round().max(1.0) as u32;
        scaled
    };
    particle::Placement {
        origin_px: place.origin_px * scale,
        px_per_unit: place.px_per_unit * scale,
        canvas_px: (down(place.canvas_px.0), down(place.canvas_px.1)),
        max_sim_steps: LIVE_SIM_STEPS,
        ..place.clone()
    }
}

impl LiveKind {
    /// See `LiveLayer::emitter`.
    fn emitter(&self) -> Option<(glam::Vec2, f32)> {
        match self {
            LiveKind::ParticleGpu { placement, .. } | LiveKind::Particle { placement, .. } => Some((placement.origin_px, placement.depth)),
            _ => None,
        }
    }
}

/// The texture(s) behind a layer: one uploaded once for a static image layer,
/// or a two-deep ring for a puppet / particle layer whose image is re-uploaded
/// every frame — alternating targets so a frame's upload never stalls behind
/// the previous frame still sampling the same texture.
struct LayerTextures {
    ring: Vec<glow::Texture>,
    next: usize,
    size: (u32, u32),
}

impl LayerTextures {
    fn once(gl: &glow::Context, image: &RgbaImage) -> Result<Self> {
        Ok(LayerTextures { ring: vec![pass::upload_texture(gl, image)?], next: 0, size: image.dimensions() })
    }

    fn ring(gl: &glow::Context, image: &RgbaImage) -> Result<Self> {
        Ok(LayerTextures {
            ring: vec![pass::upload_texture(gl, image)?, pass::upload_texture(gl, image)?],
            next: 0,
            size: image.dimensions(),
        })
    }

    fn current(&self) -> glow::Texture {
        self.ring[self.next]
    }

    /// Advance to the next texture in the ring and upload `image` into it,
    /// reallocating the whole ring only if the dimensions changed.
    fn refresh(&mut self, gl: &glow::Context, image: &RgbaImage) -> Result<()> {
        self.next = (self.next + 1) % self.ring.len();
        if image.dimensions() == self.size {
            pass::update_texture(gl, self.ring[self.next], image);
        } else {
            for texture in self.ring.drain(..) {
                pass::delete_texture(gl, texture);
            }
            self.ring = vec![pass::upload_texture(gl, image)?, pass::upload_texture(gl, image)?];
            self.next = 0;
            self.size = image.dimensions();
        }
        Ok(())
    }
}

/// A keyframed uniform of a layer's chain.
struct UniformTrack {
    /// Its place in `Object::tracks`.
    index: usize,
    track: model::Track,
    pass: usize,
    uniform: String,
    published: Vec<f32>,
}

/// One scene layer, in z-order, with everything the redraw loop needs.
struct LiveLayer {
    kind: LiveKind,
    /// The object's name, for the profile and roster lines.
    name: String,
    /// The object's index in `scene.objects`, id, and the ids of the other layers its chain samples.
    object_index: usize,
    id: i64,
    references: Vec<i64>,
    /// A hidden layer drawn only for another chain to sample (`StaticScene::sources`).
    source: bool,
    /// Scripted `constantshadervalues`: `(script binding, compiled pass, uniform)`, fed from
    /// `Scripted::values` each frame.
    uniform_scripts: Vec<(usize, usize, String)>,
    /// Keyframed `constantshadervalues`.
    uniform_tracks: Vec<UniformTrack>,
    /// The scripts that show and hide the layer's effects: `(script binding, effect)`.
    switches: Vec<(usize, usize)>,
    /// The album cover the layer shows in place of its own picture (`model::EffectPass::cover`).
    cover: Option<usize>,
    /// A script sets the layer's colour (`scripting::tinted`).
    tinted: bool,
    /// What `textures` was last painted with, for a cover or a colour that effects start from (`repaint`).
    painted: (u32, [f32; 3]),
    additive: bool,
    /// The layer's own effect chain, compiled once. `None` if it has no effects.
    chain: Option<EffectChain>,
    /// What a text's effects start from, or without them what is drawn (`model::text_buffered`): the frame beneath it with the
    /// glyphs on it, and none of the frame in its alpha.
    /// An effect that adds to a colour or parts its channels shows it (3354366708's date, 2582765611's clock).
    ink: Option<pass::Target>,
    /// `chain`'s output has been drawn, and so stays as it is when `still_chain`.
    drawn: Cell<bool>,
    /// The current image: a single texture for `Image`, a re-uploaded ring for
    /// `Puppet` / `Particle`. `None` for `ParticleGpu`, whose pixels are drawn
    /// straight into the shared particle target and never leave the GPU.
    textures: Option<LayerTextures>,
    /// Placement on the canvas — `(left, top, width, height)` in pixels and parts of them,
    /// measured from the top-left. Re-derived each frame for `Puppet`.
    rect: pass::Area,
    /// `scene.json`'s `colorBlendMode`, and the scratch target the frame
    /// beneath this layer is copied into so the compositor can blend against
    /// it. Both are inert at mode 0, which is every corpus layer but four.
    blend_mode: i32,
    /// Roll about the layer's own centre, in radians. Zero for a particle
    /// layer: its rect is the whole canvas, so rolling the quad would swing
    /// the entire field about the canvas centre instead of about the emitter —
    /// that rotation belongs in the placement and is applied there.
    roll: f32,
    slant: f32,
    /// See `compose::StaticImage::flip`.
    flip: (bool, bool),
    /// A keyframe track on the layer's alpha (and its place in `Object::tracks`), and the static value already
    /// baked into its pixels — the compositor multiplies by their ratio so a
    /// fading layer fades. `scene_example8`'s intro watermark is one.
    alpha_track: Option<(usize, model::Track)>,
    alpha_static: f32,
    /// `Object::gain`.
    gain: f32,
    /// The scene's camera shake as it moves this layer, when the scene shakes.
    camera: Option<LayerShake>,
    /// Where a particle layer's emitter was prepared, and how far out of the canvas, in its own placement's pixels: a
    /// particle field is moved by its emitter, since a system drawn straight onto the frame never reads its rect.
    emitter: Option<(glam::Vec2, f32)>,
}

/// Camera shake for one layer: the shake, and how much more than the camera this layer moves (its root's
/// parallax depth, `compose::camera_gains`).
#[derive(Clone, Copy)]
struct LayerShake {
    shake: compose::Shake,
    gain: (f32, f32),
}

impl LayerShake {
    fn of(shake: compose::Shake, gains: &[(f32, f32)], object_index: usize) -> Self {
        LayerShake { shake, gain: gains.get(object_index).copied().unwrap_or((1.0, 1.0)) }
    }

    /// How far the camera moves this layer's content at `time`, in output pixels at `px_per_unit` (y down).
    fn shift(self, time: f32, px_per_unit: f32) -> (f32, f32) {
        let (x, y) = self.shake.offset(time);
        (-x * self.gain.0 * px_per_unit, y * self.gain.1 * px_per_unit)
    }
}

/// The layer's alpha multiplier at `time`, relative to what is baked in.
fn track_alpha(layer: &LiveLayer, time: f32, layers: &[scripting::LayerState]) -> f32 {
    let Some((index, track)) = &layer.alpha_track else { return 1.0 };
    let frame = track_frame(layers, layer.object_index, *index, track, time);
    let Some(value) = model::sample_channel(track, 0, frame) else { return 1.0 };
    (value / layer.alpha_static.max(1e-3)).clamp(0.0, 1.0)
}

/// Where a layer lands this frame: `scripted_placement`, moved with the shaking camera. A particle layer's
/// field moves through its emitter instead (`refresh_one`), so its whole-canvas rect stays put.
fn placement(layer: &LiveLayer, time: f32, scripted: Option<&Scripted>, view: compose::View) -> Placement {
    let mut place = scripted_placement(layer, time, scripted, view);
    if let Some(camera) = layer.camera
        && layer.emitter.is_none()
    {
        let (x, y) = camera.shift(time, view.px_per_unit);
        place.rect = (place.rect.0 + x, place.rect.1 + y, place.rect.2, place.rect.3);
    }
    // One that shows the frame beneath reads it and draws it back: between pixels, each softened 3490034653 once more.
    if matches!(layer.kind, LiveKind::Composition { .. }) {
        let (left, top, width, height) = place.rect;
        place.rect = (left.round(), top.round(), width.round().max(1.0), height.round().max(1.0));
    }
    place
}

/// Where a layer lands this frame: as prepared, moved and scaled by however far its scripts have moved
/// its anchor (parents included), rolled by the change in roll, and faded by its scripted alpha over the
/// alpha baked into its pixels.
fn scripted_placement(layer: &LiveLayer, time: f32, scripted: Option<&Scripted>, view: compose::View) -> Placement {
    let states = scripted.map_or(&[][..], |scripted| scripted.layers.as_slice());
    let mut place = Placement { rect: layer.rect, roll: layer.roll, slant: layer.slant, flip: layer.flip, alpha: track_alpha(layer, time, states), tint: [1.0; 3] };
    let Some(scripted) = scripted else { return place };
    let (Some(base), Some(now)) = (scripted.base.get(layer.object_index), scripted.now.get(layer.object_index)) else {
        return place;
    };
    if let Some(state) = scripted.layers.get(layer.object_index) {
        place.alpha = (place.alpha * state.alpha / layer.alpha_static.max(1e-3)).clamp(0.0, 1.0);
        if layer.tinted && layer.chain.is_none() {
            place.tint = state.color;
        }
    }
    // A particle layer's quad is the whole canvas; its emitter moves inside the simulation, not here.
    if matches!(layer.kind, LiveKind::Particle { .. } | LiveKind::ParticleGpu { .. }) {
        return place;
    }
    let ratio = |now: f32, base: f32| if base.abs() > 1e-6 { (now / base).abs() } else { 1.0 };
    let (left, top, width, height) = layer.rect;
    let (center_x, center_y) = (left + width / 2.0, top + height / 2.0);
    let scale = (ratio(now.scale.x, base.scale.x), ratio(now.scale.y, base.scale.y));
    let texted = matches!(layer.kind, LiveKind::Text { .. });
    let turned = |now: f32, base: f32| !texted && base != 0.0 && (now < 0.0) != (base < 0.0);
    let over = (turned(now.scale.x, base.scale.x), turned(now.scale.y, base.scale.y));
    place.flip = (layer.flip.0 != over.0, layer.flip.1 != over.1);
    let signed = |over: bool, scale: f32| if over { -scale } else { scale };
    let (center_x, center_y) = view.follow((center_x, center_y), base, now, (signed(over.0, scale.0), signed(over.1, scale.1)));
    // Not rounded to whole pixels: WE does not, and a slow layer would go in steps.
    let (new_width, new_height) = ((width * scale.0).max(1.0), (height * scale.1).max(1.0));
    place.rect = (center_x - new_width / 2.0, center_y - new_height / 2.0, new_width, new_height);
    // Scaled to nothing, it draws nothing: the rectangle's one-pixel floor left a tick where 3438699689's seconds bar
    // is empty.
    if now.scale.x.abs().min(now.scale.y.abs()) < 1e-6 {
        place.alpha = 0.0;
    }
    place.roll = layer.roll + (now.roll - base.roll);
    place.slant = layer.slant + if matches!(layer.kind, LiveKind::Text { .. } | LiveKind::Composition { .. }) { 0.0 } else { now.slant - base.slant };
    place
}

/// The scripted `constantshadervalues` of object `object_index` that `chain` compiled a pass for.
fn uniform_scripts(
    chain: Option<&EffectChain>,
    bindings: &[(usize, String)],
    object_index: usize,
    lit: Option<&light::Lit>,
) -> Vec<(usize, usize, String)> {
    let Some(chain) = chain else { return Vec::new() };
    let own = bindings
        .iter()
        .enumerate()
        .filter(|(_, (index, _))| *index == object_index)
        .filter_map(|(binding, (_, path))| {
            let parts: Vec<&str> = path.split('.').collect();
            let ["effects", effect, "passes", pass, "constantshadervalues", key] = parts.as_slice() else { return None };
            let targets = chain.uniform_targets(effect.parse().ok()?, pass.parse().ok()?, key);
            Some(targets.into_iter().map(move |(compiled, uniform)| (binding, compiled, uniform)))
        })
        .flatten();
    // A lit layer is lit by its chain's first pass, as brightly as the lamps' own scripts say.
    let lamps = bindings.iter().enumerate().filter(|(_, (_, path))| path == "intensity").filter_map(|(binding, (index, _))| {
        let number = lit?.lights.iter().position(|light| light == index)?;
        Some((binding, 0, light::power(number)))
    });
    own.chain(lamps).collect()
}

/// `LiveLayer::switches`.
fn switches(bindings: &[(usize, String)], object_index: usize) -> Vec<(usize, usize)> {
    let own = bindings.iter().enumerate().filter(|(_, (index, _))| *index == object_index);
    own.filter_map(|(binding, (_, path))| Some((binding, path.strip_prefix("effects.")?.strip_suffix(".visible")?.parse().ok()?))).collect()
}

/// Hide the effects whose scripts say so.
fn switch_effects(state: &State, scripted: &Scripted) {
    for layer in state.layers.iter().filter(|layer| !layer.switches.is_empty()) {
        let hidden = |&(binding, effect): &(usize, usize)| (scripted.values.get(binding)?.as_bool() == Some(false)).then_some(effect);
        if layer.chain.as_ref().is_some_and(|chain| chain.hide(layer.switches.iter().filter_map(hidden).collect())) {
            layer.drawn.set(false);
        }
    }
}

/// Put a new song's cover, and the last one's, wherever effects show them.
fn show_covers(state: &mut State, scripted: &Scripted) -> Result<()> {
    let Some(media) = scripted.media.as_ref().filter(|media| media.turn != state.cover_turn) else { return Ok(()) };
    state.cover_turn = media.turn;
    let covers = media.covers.each_ref().map(|cover| cover.as_ref().map(|cover| &cover.image));
    for layer in &state.layers {
        if let Some(chain) = layer.chain.as_ref().filter(|chain| chain.shows_covers()) {
            chain.set_covers(&state.gl, covers)?;
            layer.drawn.set(false);
        }
    }
    Ok(())
}

/// Paint anew the pictures that a cover or a script's colour has changed, where the compositor cannot: under effects.
fn repaint(state: &mut State, scripted: &Scripted, static_scene: &compose::StaticScene<'_>) -> Result<()> {
    let turn = scripted.media.as_ref().map_or(0, |media| media.turn);
    for (layer, item) in state.layers.iter_mut().zip(&static_scene.items) {
        let (StaticItem::Image(image), LiveKind::Image, Some(textures)) = (item, &layer.kind, &mut layer.textures) else { continue };
        let colour = scripted.layers.get(layer.object_index).filter(|_| layer.tinted && layer.chain.is_some()).map(|state| state.color);
        let wanted = (layer.cover.map_or(0, |_| turn), colour.unwrap_or([1.0; 3]));
        if wanted == layer.painted {
            continue;
        }
        layer.painted = wanted;
        let own = if layer.chain.is_some() { chain_image(image, &layer.kind).0 } else { &image.image };
        let cover = layer.cover.and_then(|which| scripted.media.as_ref()?.covers[which].as_ref());
        let mut picture = cover.map_or_else(|| own.clone(), |cover| compose::covered(image.object, &cover.image, own.dimensions()));
        let [red, green, blue] = wanted.1;
        compose::apply_tint(&mut picture, model::Vec3 { x: red, y: green, z: blue }, 1.0, 1.0);
        textures.refresh(&state.gl, &picture)?;
        if let Some(chain) = layer.chain.as_ref().filter(|_| colour.is_some()) {
            let [red, green, blue] = wanted.1.map(|channel| channel * image.object.brightness);
            chain.tint.set(Some([red, green, blue, image.object.alpha]));
        }
        layer.drawn.set(false);
    }
    Ok(())
}

/// A particle object's `instanceoverride` this frame, from its tracks and scripts over the published one.
/// `None` when nothing drives it.
fn particle_overrides(scripted: &Scripted, scene: &Scene, object_index: usize, time: f32) -> Option<model::InstanceOverride> {
    let object = scene.objects.get(object_index)?;
    let published = object.instanceoverride.unwrap_or_default();
    let mut value = published;
    let mut driven = false;
    let mut set = |field: &str, sample: &dyn Fn(usize) -> Option<f32>, relative: bool| {
        let scalar = |target: &mut f32, base: f32| match sample(0) {
            Some(sample) => {
                *target = if relative { base + sample } else { sample };
                true
            }
            None => false,
        };
        driven |= match field {
            "count" => scalar(&mut value.count, published.count),
            "rate" => scalar(&mut value.rate, published.rate),
            "size" => scalar(&mut value.size, published.size),
            "speed" => scalar(&mut value.speed, published.speed),
            "alpha" => scalar(&mut value.alpha, published.alpha),
            "brightness" => scalar(&mut value.brightness, published.brightness),
            "colorn" => match (sample(0), sample(1), sample(2)) {
                (Some(x), Some(y), Some(z)) => {
                    value.colorn = Some(model::Vec3 { x, y, z });
                    true
                }
                _ => false,
            },
            _ => false,
        };
    };
    for (index, model::PropertyTrack { path, track, .. }) in plain_tracks(object) {
        if let Some(field) = path.strip_prefix("instanceoverride.") {
            let frame = track_frame(&scripted.layers, object_index, index, track, time);
            set(field, &|channel| model::sample_channel(track, channel, frame), track.relative);
        }
    }
    if let Some(host) = &scripted.host {
        for (binding, (index, path)) in host.bindings.iter().enumerate() {
            let (true, Some(field)) = (*index == object_index, path.strip_prefix("instanceoverride.")) else { continue };
            let Some(floats) = scripted.values.get(binding).and_then(scripting::floats) else { continue };
            set(field, &|channel| floats.get(channel).copied(), false);
        }
    }
    driven.then_some(value)
}

/// The keyframed `constantshadervalues` of `object` that `chain` compiled a pass for, each with its
/// published value to be relative to.
fn uniform_tracks(chain: &EffectChain, object: &model::Object) -> Vec<UniformTrack> {
    plain_tracks(object)
        .filter_map(|(index, model::PropertyTrack { path, track, .. })| {
            let parts: Vec<&str> = path.split('.').collect();
            let targets = match parts.as_slice() {
                ["effects", effect, "passes", pass, "constantshadervalues", key] => {
                    chain.uniform_targets(effect.parse().ok()?, pass.parse().ok()?, key)
                }
                // A lamp's haze, as bright as the lamp is.
                ["intensity"] if object.light.is_some() => vec![(0, light::power(0))],
                _ => return None,
            };
            Some(targets.into_iter().filter_map(move |(pass, uniform)| {
                let published = chain.uniform_value(pass, &uniform)?;
                Some(UniformTrack { index, track: track.clone(), pass, uniform, published })
            }))
        })
        .flatten()
        .collect()
}

/// Step the scripts up to `time` and re-resolve every anchor from what they left, with the keyframe tracks
/// played over it.
fn advance_scripts(scripted: &mut Scripted, scene: &Scene, time: f32) {
    if time <= scripted.clock && !scripted.layers.is_empty() {
        return;
    }
    if let Some(host) = scripted.host.take() {
        if !scripted.stopped {
            step_scripts(scripted, &host, scene, time);
        }
        scripted.host = Some(host);
    } else if let Some(media) = &mut scripted.media {
        // For the covers alone.
        media.news(time);
    }
    scripted.clock = time;
    let layers = &scripted.layers;
    let vector = |v: [f32; 3]| model::Vec3 { x: v[0], y: v[1], z: v[2] };
    let bones: HashMap<usize, Option<(f32, f32, f32)>> = scripted
        .hung
        .iter()
        .map(|&(child, parent)| {
            let clips = clips_of(layers, parent, &scene.objects[parent], time);
            (child, compose::attachment_place(&scene.objects, child, parent, Some(&clips)))
        })
        .collect();
    let node = |index: usize, object: &model::Object| {
        let mut node = match layers.get(index) {
            Some(state) => compose::Node {
                origin: vector(state.origin),
                scale: vector(state.scale),
                roll: state.angles[2],
                tilt: (state.angles[0], state.angles[1]),
                visible: state.visible,
                bone: None,
                depth: model::Vec3 { x: state.depth[0], y: state.depth[1], z: 0.0 },
            },
            None => compose::Node::of(object),
        };
        node.bone = bones.get(&index).copied().flatten();
        apply_tracks(&mut node, object, |track, keys| track_frame(layers, index, track, keys, time));
        node
    };
    let parallax = compose::Parallax::toward(scene, scripted.focus);
    let stands = if has_depth(scene) { compose::stands_from(&scene.objects, parallax, node) } else { Vec::new() };
    scripted.now = compose::anchors_from(&scene.objects, parallax, node);
    scripted.stands = stands;
}

/// Whether anything of the scene is drawn in three dimensions: a model, or all of it.
fn has_depth(scene: &Scene) -> bool {
    scene.general.orthographic.is_none() || scene.objects.iter().any(|object| object.mesh.is_some())
}

/// An object's `origin`, `scale` and `angles` keyframes at the `frame` each is on, over whatever its node
/// already holds.
fn apply_tracks(node: &mut compose::Node, object: &model::Object, frame: impl Fn(usize, &model::Track) -> f32) {
    let sample = |value: &mut model::Vec3, published: model::Vec3, index: usize, track: &model::Track| {
        let frame = frame(index, track);
        for (channel, (component, base)) in
            [(&mut value.x, published.x), (&mut value.y, published.y), (&mut value.z, published.z)].into_iter().enumerate()
        {
            if let Some(sample) = model::sample_channel(track, channel, frame) {
                *component = if track.relative { base + sample } else { sample };
            }
        }
    };
    for (index, model::PropertyTrack { path, track, .. }) in plain_tracks(object) {
        match path.as_str() {
            "origin" => sample(&mut node.origin, object.origin, index, track),
            "scale" => sample(&mut node.scale, object.scale, index, track),
            "angles" => {
                let mut angles = model::Vec3 { x: node.tilt.0, y: node.tilt.1, z: node.roll };
                sample(&mut angles, object.angles, index, track);
                node.tilt = (angles.x, angles.y);
                node.roll = angles.z;
            }
            _ => {}
        }
    }
}

/// Step the scripts from `scripted.clock` to `time`, at 30 Hz when time has jumped.
fn step_scripts(scripted: &mut Scripted, host: &scripting::ScriptHost, scene: &Scene, time: f32) {
    let mut clock = scripted.clock;
    // The first step runs even at `time` 0: WE runs every script's `init` and first `update` before its first
    // frame (3326873240's first captured frame is already its night layer, with every clock drawn), where
    // skipping it left the published, daytime values on our frame 0.
    let mut first = scripted.layers.is_empty();
    while clock < time || first {
        first = false;
        let next = if time - clock > 0.1 { clock + 1.0 / 30.0 } else { time };
        for news in scripted.media.as_mut().map_or_else(Vec::new, |media| media.news(next)) {
            if let Err(error) = host.hear(&news) {
                eprintln!("  {error:#}");
            }
        }
        match scripting::step(host, next, next - clock) {
            Ok(frame) => {
                if !scripted.reported {
                    scripted.reported = true;
                    let failed: Vec<String> = frame
                        .failures
                        .iter()
                        .zip(&host.bindings)
                        .filter_map(|(failure, (index, path))| {
                            Some(format!("{}.{path}: {}", model::label(&scene.objects[*index]), failure.as_ref()?))
                        })
                        .chain(host.load_failures.iter().cloned())
                        .collect();
                    println!("  {} script(s), {} failed", host.bindings.len() + host.load_failures.len(), failed.len());
                    for note in failed.iter().take(8) {
                        println!("    - {note}");
                    }
                }
                if std::env::var_os("SIMULATE_TRACE").is_some() && next >= time {
                    for message in &frame.messages {
                        eprintln!("    script console: {message}");
                    }
                    for ((index, path), value) in host.bindings.iter().zip(&frame.values) {
                        let layer = &frame.layers[*index];
                        eprintln!(
                            "    script {} {path} at {next:.2}: value {value} visible {} alpha {:.3} origin {:?} text {:?}",
                            model::label(&scene.objects[*index]),
                            layer.visible,
                            layer.alpha,
                            layer.origin,
                            layer.text
                        );
                    }
                }
                scripted.layers = frame.layers;
                scripted.values = frame.values;
                scripted.bloom = frame.bloom;
            }
            Err(error) => {
                println!("  scripts stopped: {error:#}");
                scripted.stopped = true;
                break;
            }
        }
        clock = next;
    }
}

/// Everything that only exists once the window itself does.
struct State {
    window: Window,
    /// The desktop background's own way to the screen, and the quad that draws it top row first.
    #[cfg(windows)]
    canvas: Option<(desktop::Canvas, pass::Quad)>,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    gl: Arc<glow::Context>,
    display_quad: pass::Quad,
    blit: pass::BlitProgram,
    compositor: pass::LayerCompositor,
    /// Lifts a rectangle back out of `composite`, for composition layers.
    region_copy: pass::RegionCopy,
    /// Canvas-sized accumulator the layers are stacked into each frame.
    composite: pass::Target,
    /// `None` when no layer draws through the instanced particle pass.
    particles: Option<LiveParticles>,
    /// Scene-wide bloom over the finished frame, when `general.bloom` is on.
    bloom: Option<(bloom::Bloom, bloom::Settings)>,
    /// The camera transform over the finished frame, when it is not the
    /// identity. `None` costs nothing per frame.
    camera: Option<Camera>,
    /// What draws the scene's models and, where it is laid out in space, its layers.
    space: Option<mesh::Space>,
    /// The scene's own pixel dimensions — every layer and the composite match
    /// this, so the window letterboxes to it rather than stretching.
    content_size: (u32, u32),
    /// How `content_size` meets a window of a different shape.
    fit: pass::Fit,
    /// The window server says nothing of this window is visible — a maximized
    /// window over the desktop, another Space, a sleeping display. Rendering
    /// into it produces pixels nobody can see, so the loop stops asking for
    /// frames and sleeps until that changes, and the scene's clock stops with it.
    occluded: bool,
    /// Shortest gap between frames, or `None` to draw as fast as the scene
    /// allows. Vsync does not enforce this for us — measured at 120 fps on a
    /// display that cannot show them — so the loop sleeps instead.
    min_frame: Option<Duration>,
    /// When the next frame is due: a fixed grid `min_frame` apart, so a late wake-up does not push every
    /// later frame back with it (measured as 59 fps against a 60 Hz cap).
    next_due: Instant,
    background: [f32; 4],
    layers: Vec<LiveLayer>,
    /// Indices of the layers stacked straight onto the frame: the rest belong to a composition layer.
    roots: Vec<usize>,
    /// One canvas-sized target per level of nested compositions, for stacking their children into.
    groups: Vec<pass::Target>,
    /// A copy of the frame beneath the layer being drawn, for those with a `colorBlendMode`.
    backdrop: Option<pass::Target>,
    /// Which `Media::turn` the album covers on the GPU are of.
    cover_turn: u32,
    /// Indices of the layers another chain samples, each after whatever it samples in turn.
    sampled_order: Vec<usize>,
    /// `g_Time` as finely after days as at the start, which an `f32` is not: past 36 hours its steps are 8 ms.
    clock: f64,
    /// Rolling frame counter and per-phase timings for the once-a-second line.
    frames_since: FrameStats,
    /// Frames drawn since the window opened, for `SIMULATE_DUMP`'s warm-up.
    /// Separate from `frames_since.frames`, which the fps line resets every
    /// second: a scene slower than 1 fps never reached the warm-up count.
    frames_drawn: u32,
    /// GPU time per layer and pass, when `SIMULATE_PROFILE` is set.
    timers: Option<RefCell<timer::Timers>>,
}

/// Open a GPU timing span called `label`, closing the one before it, when profiling.
fn mark(state: &State, label: impl FnOnce() -> String) {
    if let Some(timers) = &state.timers {
        timer::mark(&state.gl, &mut timers.borrow_mut(), label());
    }
}

/// The resolution to render this canvas at, or `None` to keep it as authored.
///
/// Wallpaper Engine renders at the display, not at the authored canvas: a
/// capture of `scene_example8` from a real install on a 1080p machine comes
/// back 1920x1080 against its 4K canvas. Doing the same is the single largest
/// performance lever there is, because a layer's effect chain is sized from the
/// image it was compiled against — quartering the pixel count is worth 16 % if
/// the chains stay at 4K and 4x if they do not (plan.md §4.18).
///
/// Uniform, so the aspect ratio is preserved and `canvas_for`'s letterboxing
/// arm never fires, and capped at 1.0 — a small canvas on a big monitor is not
/// worth upscaling before the blit already does it.
///
/// `fit` has to match the one the blit will use, or the two disagree about
/// which side is the binding one and the background renders a target it then
/// has to magnify: a 16:9 canvas on the 3420x2214 screen of §14.4 renders at
/// 3420x1924 under `Contain` and is blown back up to 3936x2214 to cover.
///
/// `--scale`, or `SIMULATE_SCALE=<factor>`, overrides it. Both stay a fraction
/// of the *authored canvas* in either mode, because §4.22's whole comparison
/// method is pinned to `SIMULATE_SCALE=1` meaning the authored canvas — so an
/// explicit scale also gives up the background's crop, and renders the parts
/// of the canvas that fall off-screen like the window does.
fn render_resolution(
    canvas: (u32, u32),
    monitor: Option<(u32, u32)>,
    presentation: Presentation,
    scale: Option<f32>,
) -> Option<Resolution> {
    let requested = scale.or_else(|| std::env::var("SIMULATE_SCALE").ok().and_then(|value| value.parse().ok()));
    if let Some(scale) = requested {
        return scaled_resolution(canvas, scale);
    }
    let (monitor_w, monitor_h) = monitor?;
    match presentation {
        // The screen, exactly: one rendered pixel per pixel it can show, and
        // `Framing::Cover` crops away the rest of the canvas rather than
        // drawing it to be thrown out at the window's edge.
        Presentation::Background => Some(Resolution { width: monitor_w, height: monitor_h }),
        // A window is free to letterbox, so the whole canvas is kept and
        // scaled down to fit inside the display.
        Presentation::Window => {
            scaled_resolution(canvas, fit_scale(canvas, (monitor_w, monitor_h)))
        }
    }
}

/// How the render target relates to the canvas, per mode — the sizing half of
/// `screen_fit`'s presentation half, and it has to agree with it.
fn framing(presentation: Presentation) -> compose::Framing {
    match presentation {
        Presentation::Window => compose::Framing::Whole,
        Presentation::Background => compose::Framing::Cover,
    }
}

/// The uniform scale that fits all of `canvas` inside `monitor` — the tighter
/// of the two ratios, so the aspect ratio survives on a canvas that is not the
/// display's (`scene_example5` is 5824x3264, which is not 16:9).
///
/// Only the window wants this. A background does not scale the canvas to the
/// screen at all; it takes the screen as its target and lets `Framing::Cover`
/// crop the canvas to it (§14.6), which is why there is no `Cover` arm here.
#[expect(clippy::cast_precision_loss, reason = "display and canvas dimensions, nowhere near 2^24")]
fn fit_scale((canvas_w, canvas_h): (u32, u32), (mon_w, mon_h): (u32, u32)) -> f32 {
    if canvas_w == 0 || canvas_h == 0 {
        return 1.0;
    }
    (mon_w as f32 / canvas_w as f32).min(mon_h as f32 / canvas_h as f32)
}

/// `canvas` at `scale`, or `None` when that is not a reduction worth making.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a canvas side scaled down and rounded stays a small positive integer"
)]
fn scaled_resolution(canvas: (u32, u32), scale: f32) -> Option<Resolution> {
    if canvas.0 == 0 || canvas.1 == 0 || !scale.is_finite() || scale <= 0.0 || scale >= 1.0 {
        return None;
    }
    let side = |side: u32| -> u32 { ((side as f32 * scale).round() as u32).max(1) };
    Some(Resolution { width: side(canvas.0), height: side(canvas.1) })
}

/// The shortest gap between frames, from an explicit `--fps` or, failing that,
/// the display's own refresh rate.
///
/// Defaulting to the refresh rate is not a quality tradeoff: a frame drawn
/// between two refreshes is never scanned out, so the work that made it is
/// discarded in full. `scene_example2` at quarter scale measured 120 fps on a
/// 60 Hz panel — half of every frame's GPU time and power spent on pixels the
/// display had no opportunity to show. `Some(0.0)` asks for no cap at all.
fn frame_interval(requested: Option<f32>, screen: Option<&MonitorHandle>) -> Option<Duration> {
    let hz = match requested {
        Some(fps) if fps <= 0.0 => return None,
        Some(fps) => fps,
        #[expect(clippy::cast_precision_loss, reason = "a refresh rate in millihertz, nowhere near 2^24")]
        None => screen?.refresh_rate_millihertz()? as f32 / 1000.0,
    };
    (hz > 0.0).then(|| Duration::from_secs_f32(1.0 / hz))
}

/// How a canvas that is not the screen's shape meets the screen.
///
/// A window may letterbox — the user chose its size, and black bars there are
/// honest. A wallpaper may not: it has to reach every corner, so it overflows
/// off two edges instead, which is what every wallpaper picker does with a
/// mismatched image.
fn screen_fit(presentation: Presentation) -> pass::Fit {
    match presentation {
        Presentation::Window => pass::Fit::Contain,
        Presentation::Background => pass::Fit::Cover,
    }
}

/// A window with a current GL 3.3 core context on it.
struct Windowed {
    window: Window,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    gl: Arc<glow::Context>,
    /// What shows the frames of a desktop background, for whose window swapping does nothing.
    #[cfg(windows)]
    canvas: Option<(desktop::Canvas, pass::Quad)>,
}

/// How often a desktop background is drawn unless told otherwise.
const BACKGROUND_FPS: f32 = 60.0;

/// Open the window `presentation` calls for and make a GL context current on
/// it. `render_size` is the render target's size, which a simulator window matches
/// exactly and a desktop background merely holds.
fn open_gl_window(
    event_loop: &ActiveEventLoop,
    (background, standing): (Option<&desktop::Settings>, &desktop::Standing),
    title: &str,
    render_size: (u32, u32),
    screen: Option<MonitorHandle>,
    fps: Option<f32>,
) -> Result<Windowed> {
    let attributes = Window::default_attributes().with_title(title.to_string());
    let attributes = if background.is_some() {
        // The background covers its whole screen and never moves; the render
        // target inside it stays whatever `render_resolution` chose, and
        // `blit_to_screen` letterboxes a canvas that is not the screen's shape.
        let screen = screen.context("no monitor to put a wallpaper on")?;
        attributes
            .with_inner_size(screen.size())
            .with_position(screen.position())
            .with_decorations(false)
            .with_resizable(false)
            // On Windows it is shown once it is where it belongs.
            .with_visible(!cfg!(windows))
    } else {
        desktop::placed(attributes.with_inner_size(winit::dpi::PhysicalSize::new(render_size.0, render_size.1)), standing)
    };

    let template = ConfigTemplateBuilder::new().with_alpha_size(8);
    let (window, config) = DisplayBuilder::new()
        .with_window_attributes(Some(attributes))
        .build(event_loop, template, |mut configs| {
            configs.next().expect("the platform reports at least one GL config")
        })
        .map_err(|error| anyhow!("opening the window's GL display: {error}"))?;
    let window = window.context("glutin-winit did not create a window")?;
    if let Some(background) = background {
        // As early as possible: winit has already ordered the window front, so
        // anything between here and the attach is an ordinary window sitting
        // over whatever the user was looking at.
        desktop::attach(&window, &background.name)?;
    } else {
        desktop::mark(&window, standing);
    }

    let display = config.display();
    let raw_window_handle = window.window_handle().ok().map(|handle| handle.as_raw());
    let context_attributes = ContextAttributesBuilder::new()
        .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
        .build(raw_window_handle);
    // Safety: `config` and `raw_window_handle` both come from the window and
    // display created just above, which outlive this call.
    let not_current = unsafe { display.create_context(&config, &context_attributes) }
        .context("creating a GL 3.3 core context")?;

    let surface_attributes = window
        .build_surface_attributes(SurfaceAttributesBuilder::<WindowSurface>::new())
        .map_err(|error| anyhow!("building the window's surface attributes: {error}"))?;
    // Safety: the surface attributes were just built from this same window.
    let surface = unsafe { display.create_window_surface(&config, &surface_attributes) }
        .context("attaching the GL context to the window")?;

    let context = not_current.make_current(&surface).context("making the GL context current")?;
    let one = NonZeroU32::new(1).context("1 is non-zero")?;
    // `--fps 0` asks how fast the scene can go, which vsync would hide behind the refresh rate.
    let interval = if fps.is_some_and(|fps| fps <= 0.0) { SwapInterval::DontWait } else { SwapInterval::Wait(one) };
    surface.set_swap_interval(&context, interval).context("setting the swap interval")?;

    let gl = unsafe {
        glow::Context::from_loader_function(|name| {
            let name = CString::new(name).unwrap_or_default();
            display.get_proc_address(&name).cast()
        })
    };

    let gl = Arc::new(gl);
    #[cfg(windows)]
    let canvas = if background.is_some() {
        let size = window.inner_size();
        let find = |name: &std::ffi::CStr| display.get_proc_address(name).cast();
        let paced = fps.is_none_or(|fps| fps > 0.0);
        let canvas = desktop::Canvas::open(desktop::explorer::handle(&window)?, &gl, &find, (size.width, size.height), paced)?;
        Some((canvas, pass::build_quad(&gl)?))
    } else {
        None
    };
    Ok(Windowed {
        window,
        surface,
        context,
        gl,
        #[cfg(windows)]
        canvas,
    })
}

impl App<'_> {
    /// Stop drawing, the clock and the sounds, or go on from there.
    fn pause(&mut self, paused: bool) {
        let Some(state) = self.state.as_mut().filter(|state| state.occluded != paused) else { return };
        state.occluded = paused;
        if paused {
            self.paused = Some(Instant::now());
        } else if let Some(since) = self.paused.take() {
            self.start += since.elapsed();
            state.next_due = Instant::now();
            state.frames_since = FrameStats::from(Instant::now());
        }
        // The fps line stops while paused, so say why rather than
        // leaving it looking hung.
        println!("  {}", if paused { "hidden — paused" } else { "visible — resumed" });
        if let Some(sounds) = &self.sounds {
            sounds.play(self.scene, self.scripted.as_ref(), self.start.elapsed().as_secs_f64(), paused);
        }
    }

    /// The pointer is at `position` in the window.
    fn point(&mut self, position: (f64, f64)) {
        let Some(state) = self.state.as_ref().filter(|_| compose::pinned_cursor().is_none()) else { return };
        let size = state.window.inner_size();
        #[expect(clippy::cast_possible_wrap, reason = "window dimensions are nowhere near i32::MAX")]
        let window = (size.width as i32, size.height as i32);
        let at = over_canvas(position, state.content_size, window, state.fit);
        self.pointer.at = Some(at);
        if let Some(scripted) = &mut self.scripted {
            scripted.pointer = Some(at);
            if let Some(host) = &scripted.host {
                point_scripts(host, at);
            }
        }
    }

    fn press(&mut self, pressed: bool) {
        self.pointer.held = pressed;
        if let Some(scripted) = &mut self.scripted {
            scripted.button.pressed |= pressed;
            scripted.button.released |= !pressed;
        }
    }

    /// What to render at for a screen of `monitor`'s size.
    fn resolution_on(&self, monitor: Option<(u32, u32)>) -> Option<Resolution> {
        if let Some(ortho) = self.scene.general.orthographic {
            let resolution = render_resolution((ortho.width, ortho.height), monitor, self.presentation, self.scale);
            if let Some(resolution) = resolution {
                println!("  rendering at {resolution} for a {}x{} canvas", ortho.width, ortho.height);
            }
            resolution
        } else {
            // Seen through a camera, the scene fits any screen.
            let (width, height) = monitor.unwrap_or((1920, 1080));
            let resolution = render_resolution((width, height), monitor, self.presentation, self.scale).unwrap_or(Resolution { width, height });
            println!("  rendering a 3D scene at {resolution}");
            Some(resolution)
        }
    }

    fn open_window(&mut self, event_loop: &ActiveEventLoop) -> Result<State> {
        // Wayland has no primary monitor; without one the canvas renders at its full authored size, uncapped.
        let screen = event_loop.primary_monitor().or_else(|| event_loop.available_monitors().next());
        let monitor = self.resolution.map(|resolution| (resolution.width, resolution.height)).or_else(|| {
            screen.as_ref().map(|screen| {
                let size = screen.size();
                (size.width, size.height)
            })
        });
        let fit = screen_fit(self.presentation);
        // A wallpaper is there all day, beside whatever the machine is for.
        let fps = self.fps.or(self.background.as_ref().map(|_| BACKGROUND_FPS));
        let min_frame = frame_interval(fps, screen.as_ref());
        match min_frame {
            Some(gap) => println!("  capped at {:.0} fps", 1.0 / gap.as_secs_f32()),
            None => println!("  uncapped — drawing frames the display may never show"),
        }
        let resolution = self.resolution_on(monitor);
        let static_scene =
            compose::prepare_static(self.archive, self.scene, self.assets.as_deref(), resolution, framing(self.presentation))?;
        // Everything the window and its targets need is read out here, before
        // the scene is parked: `build_layers` below takes `self` mutably.
        let (width, height) = (static_scene.width, static_scene.height);
        let (hdr, scene_bloom, zoom) = (static_scene.hdr, static_scene.bloom, static_scene.zoom);
        let background = normalized_rgba(static_scene.background);
        self.static_scene = Some(static_scene);
        let Windowed {
            window,
            surface,
            context,
            gl,
            #[cfg(windows)]
            canvas,
        } = open_gl_window(event_loop, (self.background.as_ref(), &self.standing), &self.title, (width, height), screen, self.fps)?;
        // Which GPU the context landed on: offload variables decide it, and nothing else says so.
        println!("  GL renderer {}", pass::renderer(&gl));

        let display_quad = pass::build_display_quad(&gl)?;
        let blit = pass::compile_blit_program(&gl)?;
        let compositor = pass::compile_layer_compositor(&gl)?;
        let region_copy = pass::compile_region_copy(&gl)?;
        let format = target_format(hdr);
        let composite = pass::Target::with_format(&gl, width, height, format)
            .context("allocating the composite target")?;
        let bloom = compile_bloom(&gl, scene_bloom, width, height, format)?;
        let camera = build_camera(&gl, zoom, width, height, format)?;
        let space = has_depth(self.scene).then(|| mesh::attach_depth(&gl, &composite).and_then(|()| mesh::compile(&gl))).transpose()?;

        let Built { mut layers, omissions, particle_scale } = self.build_layers(&gl)?;
        let (mut roots, nesting) = group_layers(&self.scene.objects, &mut layers);
        if self.scene.general.orthographic.is_none() {
            roots.sort_by_key(|&index| !matches!(&layers[index].kind, LiveKind::Model { surface, .. } if surface.opaque));
        }
        let groups = (0..nesting)
            .map(|_| pass::Target::with_format(&gl, width, height, format).context("allocating a composition's target"))
            .collect::<Result<Vec<_>>>()?;
        let blended = layers.iter().any(|layer| layer.blend_mode != 0);
        let backdrop = blended.then(|| pass::Target::with_format(&gl, width, height, format)).transpose()?;
        let particles = compile_particles(&gl, &layers, (width, height), particle_scale, format)?;
        for note in &omissions {
            println!("  not simulated: {note}");
        }
        report_layer_roster(&layers);
        let still = layers.iter().filter(|layer| layer.chain.as_ref().is_some_and(|chain| still_chain(layer, chain))).count();
        if still > 0 {
            println!("  {still} effect chain(s) drawn once: nothing in them moves");
        }
        let reduced = static_scene_effects(self.static_scene.as_ref());
        if reduced > 0 {
            println!("  {reduced} effect chain(s) run at WE's effect resolution, not the layer's on screen");
        }
        let sampled_order = sampled_order(&layers);

        window.request_redraw();
        Ok(State {
            window,
            surface,
            #[cfg(windows)]
            canvas,
            context,
            gl,
            display_quad,
            blit,
            compositor,
            region_copy,
            composite,
            particles,
            bloom,
            camera,
            space,
            content_size: (width, height),
            fit,
            occluded: false,
            min_frame,
            next_due: Instant::now(),
            background,
            layers,
            roots,
            groups,
            backdrop,
            cover_turn: 0,
            sampled_order,
            clock: 0.0,
            frames_since: FrameStats::from(Instant::now()),
            frames_drawn: 0,
            timers: std::env::var_os("SIMULATE_PROFILE").map(|_| RefCell::new(timer::new())),
        })
    }

    /// Build one `LiveLayer` per static item: take its t=0 image, upload it,
    /// and — if the layer carries effects — compile its chain over that image.
    /// A layer whose chain will not compile (an unimplemented effect helper, a
    /// missing engine texture) still renders, just unprocessed, exactly as the
    /// still exporter degrades it.
    fn build_layers(&mut self, gl: &glow::Context) -> Result<Built> {
        let App { archive, static_scene, headers, scene, scripted, .. } = self;
        let static_scene = static_scene.as_ref().context("build_layers runs after the scene is prepared")?;
        let assets = static_scene.assets.as_deref();
        let bindings = scripted.as_ref().and_then(|scripted| scripted.host.as_ref()).map_or(&[][..], |host| host.bindings.as_slice());
        let mut layers = Vec::with_capacity(static_scene.items.len());
        let shake = compose::Shake::of(scene);
        let gains = shake.as_ref().map_or_else(Vec::new, |_| compose::camera_gains(scene));

        // Start from what the static pass could not settle, then drop every
        // "N effect(s) not applied" note — a chain either runs below or re-adds
        // its own "skipped" note, the same handoff `render_frame` does.
        let mut omissions: Vec<String> = settled_notes(&static_scene.omissions);

        let systems = static_scene.items.iter().filter(|item| matches!(item, StaticItem::Particle(_))).count();
        let sim_scale = particle_sim_scale((static_scene.width, static_scene.height), systems);
        let gpu_scale = particle_gpu_scale((static_scene.width, static_scene.height), systems);
        let full_rect = compose::whole_place((0, 0), (static_scene.width, static_scene.height));

        for (index, item) in static_scene.items.iter().enumerate() {
            // `image` is the layer's t=0 pixels, which a chain compiles against
            // and a texture ring is sized from. A GPU particle layer has
            // neither.
            let (image, rect, blend, mut kind, object, texel_scale) = match item {
                StaticItem::Image(layer) => {
                    note_warp_error(&mut omissions, layer);
                    let kind = match &layer.object.sheet {
                        Some(_) => LiveKind::Sheet { item: index, shown: 0, size: layer.image.dimensions() },
                        None => image_kind(gl, archive, assets, layer, scene)?,
                    };
                    let (image, texel_scale) = chain_image(layer, &kind);
                    (Some(image.clone()), layer.place, layer.blend, kind, layer.object, texel_scale)
                }
                StaticItem::Puppet(puppet) => {
                    omissions.retain(|note| {
                        *note != format!("{}: keyframe animation not applied", model::label(puppet.object))
                    });
                    let (image, left, top) = compose::warp_frame(puppet, 0.0);
                    let rect = compose::whole_place((left, top), image.dimensions());
                    let skin = Box::new(skin::build(gl, &puppet.puppet, &puppet.texture, image.dimensions())?);
                    let kind = LiveKind::Puppet { item: index, skin };
                    (Some(image), rect, puppet.blend, kind, puppet.object, puppet.texel_scale)
                }
                // Effects are what decides the path: a chain wants a
                // straight-alpha texture of a fixed size, which is not what the
                // instanced pass leaves behind.
                StaticItem::Particle(system) if model::live_effects(system.object).next().is_none() => {
                    // A colorBlendMode needs the frame beneath readable and an
                    // alpha track scales the layer as a whole, so both need the
                    // system on a layer of its own before it meets the frame.
                    let layered = system.object.color_blend_mode != 0 || alpha_track(system.object).is_some();
                    let kind = gpu_particle(gl, archive, assets, system, gpu_scale, layered, static_scene.hdr)?;
                    (None, full_rect, system.blend, kind, system.object, (1.0, 1.0))
                }
                StaticItem::Model(item) => {
                    let (blend, kind) = (item.mesh.surface.blend, live_model(gl, item)?);
                    (None, full_rect, blend, kind, item.object, (1.0, 1.0))
                }
                StaticItem::Particle(system) => {
                    let (image, kind) = live_particle(archive, assets, system, sim_scale)?;
                    (Some(image), full_rect, system.blend, kind, system.object, (1.0, 1.0))
                }
            };

            // Only a layer drawn as its own quad: a mesh or another chain reads the output as the layer itself.
            let room = matches!(kind, LiveKind::Image | LiveKind::Sheet { .. } | LiveKind::Video { .. }) && !static_scene.sources.contains(&object.id);
            let flat = if let StaticItem::Puppet(puppet) = item { compose::chain_base(puppet) } else { None };
            let base = flat.as_ref().map(|(image, scale)| (image, *scale)).or(image.as_ref().map(|image| (image, texel_scale)));
            let mut chain = base.and_then(|(image, texel_scale)| {
                compile_chain(
                    gl,
                    archive,
                    headers,
                    object,
                    render::ChainBase { image, texel_scale, object, room, shown: last_size(item, static_scene) },
                    target_format(static_scene.hdr),
                    &mut omissions,
                )
            });
            if let Some(chain) = &mut chain {
                chain.show_in(scene);
            }

            let object_index = scene.objects.iter().position(|candidate| std::ptr::eq(candidate, object)).unwrap_or(0);

            let rect = spread_rect(rect, chain.as_ref().map_or(1.0, |chain| chain.spread));
            let image = if chain.is_none() { drawn_image(item, image) } else { image };
            let textures = layer_textures(gl, image.as_ref(), &mut kind)?;
            let camera = shake.map(|shake| LayerShake::of(shake, &gains, object_index));
            layers.push(LiveLayer {
                emitter: kind.emitter(),
                kind,
                name: model::label(object),
                object_index,
                uniform_scripts: uniform_scripts(chain.as_ref(), bindings, object_index, object.lit.as_deref()),
                uniform_tracks: chain.as_ref().map_or_else(Vec::new, |chain| uniform_tracks(chain, object)),
                switches: switches(bindings, object_index),
                cover: object.instance.as_ref().and_then(|instance| instance.cover(0)).filter(|_| matches!(item, StaticItem::Image(_))),
                tinted: scripting::tinted(object),
                painted: (0, [1.0; 3]),
                id: object.id,
                references: compose::layer_references(object).collect(),
                source: static_scene.sources.contains(&object.id),
                additive: blend == Blend::Add,
                ink: ink_region(gl, item, static_scene.hdr)?,
                chain,
                drawn: Cell::new(false),
                textures,
                rect,
                blend_mode: object.color_blend_mode,
                roll: item_roll(item),
                slant: if leans(item) { static_scene.slants[object_index] } else { 0.0 },
                flip: if let StaticItem::Image(layer) = item { layer.flip } else { (false, false) },
                alpha_track: alpha_track(object),
                alpha_static: object.alpha,
                gain: object.gain,
                camera,
            });
        }

        Ok(Built { layers, omissions, particle_scale: gpu_scale })
    }
}

/// `omissions` without the effects and the slants the static pass did not apply, which the live layers have.
fn settled_notes(omissions: &[String]) -> Vec<String> {
    omissions.iter().filter(|note| !(note.ends_with("effect(s) not applied") || note.ends_with(compose::UPRIGHT))).cloned().collect()
}

/// The keyframe track that fades an object, and its place in `Object::tracks`.
fn alpha_track(object: &model::Object) -> Option<(usize, model::Track)> {
    plain_tracks(object).find(|(_, track)| track.path == "alpha").map(|(index, track)| (index, track.track.clone()))
}

/// Say that a layer's puppet was not warped, and why, in place of the static pass's note about it.
fn note_warp_error(omissions: &mut [String], layer: &compose::StaticImage) {
    if let Some(error) = &layer.warp_error {
        let name = model::label(layer.object);
        swap_note(
            omissions,
            &format!("{name}: keyframe animation not applied"),
            format!("{name}: puppet warp skipped ({error})"),
        );
    }
}

/// A layer's rectangle grown about its centre, for a chain whose output reaches past it.
fn spread_rect((left, top, width, height): pass::Area, spread: f32) -> pass::Area {
    let (wide, high) = (width * spread, height * spread);
    (left - (wide - width) / 2.0, top - (high - height) / 2.0, wide, high)
}

/// How many still layers carry an image of another size for their chain (`StaticImage::effect`).
fn static_scene_effects(static_scene: Option<&compose::StaticScene<'_>>) -> usize {
    static_scene.map_or(0, |scene| {
        scene.items.iter().filter(|item| matches!(item, StaticItem::Image(layer) if layer.effect.is_some())).count()
    })
}

/// What size a composition layer's last pass draws at, when its others are not that size (`render::ChainBase::shown`). On a
/// picture the difference does not show (twelve scenes, 0.1 dB at most), and most lie between pixels, where it would blur.
fn last_size(item: &StaticItem, scene: &compose::StaticScene<'_>) -> Option<(u32, u32)> {
    match item {
        StaticItem::Image(layer) if layer.composition && layer.effect.is_some() && !scene.sources.contains(&layer.object.id) => {
            Some(layer.image.dimensions())
        }
        _ => None,
    }
}

/// The pixels a layer's chain starts from, and their texel scale: a still layer's chain runs at WE's own
/// effect resolution, the authored size, and the compositor fits its output into the rect on screen.
fn chain_image<'i>(layer: &'i compose::StaticImage, kind: &LiveKind) -> (&'i RgbaImage, (f32, f32)) {
    match &layer.effect {
        Some((image, scale)) if matches!(kind, LiveKind::Image | LiveKind::Sheet { .. } | LiveKind::Text { .. } | LiveKind::Composition { .. }) => (image, *scale),
        _ => (&layer.image, layer.texel_scale),
    }
}

/// The buffer a text is drawn by way of (`LiveLayer::ink`), if it is.
fn ink_region(gl: &glow::Context, item: &StaticItem, hdr: bool) -> Result<Option<pass::Target>> {
    let StaticItem::Image(compose::StaticImage { text: Some(_), effect: Some((image, _)), .. }) = item else { return Ok(None) };
    pass::Target::with_format(gl, image.width(), image.height(), target_format(hdr)).map(Some)
}

/// What a layer without a chain draws: its full-size pixels, not the ones a chain would have run on.
fn drawn_image(item: &StaticItem, image: Option<RgbaImage>) -> Option<RgbaImage> {
    match item {
        StaticItem::Image(layer) if layer.effect.is_some() && layer.text.is_none() => Some(layer.image.clone()),
        _ => image,
    }
}

/// A layer's texture: uploaded once for a still image, a re-uploaded ring for anything that changes.
fn layer_textures(gl: &glow::Context, image: Option<&RgbaImage>, kind: &mut LiveKind) -> Result<Option<LayerTextures>> {
    // Its later frames are cut to whichever size the layer turned out to be drawn or chained at.
    if let (LiveKind::Sheet { size, .. }, Some(image)) = (&mut *kind, image) {
        *size = image.dimensions();
    }
    Ok(match image {
        Some(image) if matches!(kind, LiveKind::Image) => Some(LayerTextures::once(gl, image)?),
        // What it shows is its region, or what its chain made of that.
        Some(_) if matches!(kind, LiveKind::Composition { .. }) => Some(LayerTextures::once(gl, &RgbaImage::new(1, 1))?),
        // Drawn into in place every frame, so one texture is the whole ring.
        Some(image) if let LiveKind::Puppet { skin, .. } = kind => {
            Some(LayerTextures { ring: vec![skin.target.texture], next: 0, size: image.dimensions() })
        }
        Some(image) if let LiveKind::Video { gpu: Some(gpu), .. } = kind => {
            Some(LayerTextures { ring: vec![gpu.target.texture], next: 0, size: image.dimensions() })
        }
        Some(image) => Some(LayerTextures::ring(gl, image)?),
        None => None,
    })
}

/// What a static image layer needs per frame: nothing, the frame beneath it, or its video.
fn image_kind(
    gl: &glow::Context,
    archive: &mut Archive,
    assets: Option<&Path>,
    layer: &compose::StaticImage,
    scene: &Scene,
) -> Result<LiveKind> {
    let label = model::label(layer.object);
    // Its own script, or any other's: 3689822347 writes its day and date from the script on their group.
    let driven = || {
        let writes = |script: &str| [".text", ".horizontalalign", ".verticalalign"].iter().any(|field| script.contains(field));
        let writes_text = |object: &model::Object| object.scripts.iter().any(|script| writes(&script.script));
        layer.object.scripts.iter().any(|script| script.path == "text") || scene.objects.iter().any(writes_text)
    };
    if let Some(frame) = layer.text
        && driven()
        && let Ok(style) = text::style(archive, assets, layer.object)
    {
        let shown = layer.object.text.clone().unwrap_or_default();
        return Ok(LiveKind::Text { style: Box::new(style), shown, frame });
    }
    if layer.composition {
        // As deep as the frame it copies: clamped to white, an HDR scene has nothing left to bloom.
        let (width, height) = layer.effect.as_ref().map_or(&layer.image, |(image, _)| image).dimensions();
        let region = pass::Target::with_format(gl, width, height, target_format(scene.general.hdr))
            .with_context(|| format!("allocating {label}'s region"))?;
        let isolated = layer.object.copy_background == Some(false);
        return Ok(LiveKind::Composition { region, isolated, members: Vec::new() });
    }
    let Some(mp4) = &layer.video else { return Ok(LiveKind::Image) };
    let video = video::open(mp4, layer.image.dimensions()).with_context(|| format!("opening {label}'s video"))?;
    let tint = (layer.object.color, layer.object.brightness, layer.object.alpha);
    let gpu = match video::source(&video) {
        (source, Some(planar)) => Some(Box::new(yuv::build(gl, source, layer.image.dimensions(), planar)?)),
        (_, None) => None,
    };
    let exact = std::env::var_os("SIMULATE_DUMP").is_some();
    let video = video::Playback::start(video, gpu.is_some(), exact).with_context(|| format!("playing {label}'s video"))?;
    Ok(LiveKind::Video { video, tint, gpu })
}

/// Compile one layer's effect chain, recording whatever it could not build.
///
/// A chain that fails to compile is not fatal: the layer still renders, just
/// unprocessed, and the reason lands in the omissions.
fn compile_chain(
    gl: &glow::Context,
    archive: &mut Archive,
    headers: &HashMap<String, String>,
    object: &model::Object,
    base: render::ChainBase,
    format: pass::Format,
    omissions: &mut Vec<String>,
) -> Option<EffectChain> {
    let effects: Vec<_> = model::live_effects(object).collect();
    if effects.is_empty() && render::own_material(archive, object).is_none() {
        return None;
    }
    match render::prepare_effect_chain(gl, archive, &effects, base, headers, format) {
        Ok(chain) => {
            let name = model::label(object);
            omissions.extend(chain.skipped.iter().map(|note| format!("{name}: {note}")));
            Some(chain)
        }
        Err(error) => {
            omissions.push(format!("{}: effect chain skipped ({error:#})", model::label(object)));
            None
        }
    }
}

/// Render-target format for this scene: floating point when it says `hdr`.
fn target_format(hdr: bool) -> pass::Format {
    if hdr { pass::Format::Hdr } else { pass::Format::Ldr }
}

/// The instanced-quad program and the one scratch target every GPU particle
/// layer draws into, in turn, before being composited.
///
/// Sharing one target works because a layer's particles are consumed by the
/// composite immediately after they are drawn, and it keeps a 35-system scene
/// from allocating 35 canvases.
struct LiveParticles {
    program: particles::Particles,
    /// `None` when every particle layer blends straight onto the frame, which
    /// is the common case and costs no memory at all.
    target: Option<pass::Target>,
    /// The frame as it stood before a refracting system, for its particles to show; `None` when none refracts.
    behind: Option<pass::Target>,
    /// The target's size as a fraction of the canvas, so a rectangle in target
    /// pixels can be scaled back up to scissor the composite.
    scale: f32,
}

/// Compile the instanced particle pass and its scratch target, if any layer
/// draws through it.
///
/// The target is `Ldr` on purpose even in an HDR scene: it holds one system's
/// particles, which is exactly what the CPU raster it replaces produced as an
/// 8-bit image, and `Plus` clipping at 1.0 is part of how a dense additive
/// system is meant to look.
fn compile_particles(
    gl: &glow::Context,
    layers: &[LiveLayer],
    (width, height): (u32, u32),
    scale: f32,
    format: pass::Format,
) -> Result<Option<LiveParticles>> {
    if !layers.iter().any(|layer| matches!(layer.kind, LiveKind::ParticleGpu { .. })) {
        return Ok(None);
    }
    let program = particles::compile(gl).context("compiling the particle pass")?;
    let layered = layers.iter().any(|layer| {
        matches!(layer.kind, LiveKind::ParticleGpu { ground: particles::Ground::Fresh, .. })
    });
    let refracts = layers
        .iter()
        .any(|layer| matches!(&layer.kind, LiveKind::ParticleGpu { sprites, .. } if particles::refracts(sprites)));
    let behind = refracts
        .then(|| pass::Target::with_format(gl, width, height, format).context("allocating the frame refracting particles show"))
        .transpose()?;
    if !layered {
        return Ok(Some(LiveParticles { program, target: None, behind, scale }));
    }
    let scaled = |side: u32| -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a wallpaper canvas side scaled down and rounded stays a small positive integer"
        )]
        let side = (f64::from(side) * f64::from(scale)).round().max(1.0) as u32;
        side
    };
    let target = pass::Target::new(gl, scaled(width), scaled(height))
        .context("allocating the particle target")?;
    Ok(Some(LiveParticles { program, target: Some(target), behind, scale }))
}

/// Compile the scene's bloom post-process, when it asks for one.
fn compile_bloom(
    gl: &glow::Context,
    settings: Option<bloom::Settings>,
    width: u32,
    height: u32,
    format: pass::Format,
) -> Result<Option<(bloom::Bloom, bloom::Settings)>> {
    let Some(settings) = settings else { return Ok(None) };
    let compiled = bloom::compile(gl, width, height, format).context("compiling the scene bloom")?;
    Ok(Some((compiled, settings)))
}

/// The scene camera's effect on the finished frame, plus the scratch target the
/// resample needs: its zoom. Shake and parallax move layers by different amounts
/// (each by its root's depth), so they are applied per layer instead: parallax in
/// `compose::anchors_from`, shake in `placement` (`LayerShake`).
struct Camera {
    zoom: f32,
    scratch: pass::Target,
}

/// Build the camera, or `None` when it would be the identity.
///
/// `SIMULATE_ZOOM=<factor>` overrides the scene's own, which is how the
/// direction of the magnification was settled against a capture rather than
/// assumed — WE's slider reads "zoom in" for values above 1.
fn build_camera(gl: &glow::Context, scene_zoom: f32, width: u32, height: u32, format: pass::Format) -> Result<Option<Camera>> {
    let zoom = std::env::var("SIMULATE_ZOOM").ok().and_then(|value| value.parse().ok()).unwrap_or(scene_zoom);
    if !zoom.is_finite() || (zoom - 1.0).abs() < 1e-4 {
        return Ok(None);
    }
    let scratch = pass::Target::with_format(gl, width.max(1), height.max(1), format)
        .context("allocating the camera's scratch target")?;
    Ok(Some(Camera { zoom: zoom.max(1e-3), scratch }))
}

/// Apply `general.zoom` to the finished frame.
///
/// Wallpaper Engine's camera zoom magnifies about the canvas centre, so a zoom
/// of `z` shows `1/z` of the frame filled back out to the whole canvas. It runs
/// after the bloom because it is a property of the camera, not of the picture:
/// zooming first would magnify the bloom's own spread with it.
///
/// The frame cannot be resampled in place — that is a feedback loop — so it goes
/// out to a scratch target and back. Both passes are skipped entirely at zoom
/// 1.0, which is every corpus scene but `scene_example8`.
fn apply_camera(state: &State) {
    let Some(camera) = &state.camera else { return };
    let (width, height) = state.content_size;
    #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
    let (full_w, full_h) = (width as f32, height as f32);
    let (view_w, view_h) = (full_w / camera.zoom, full_h / camera.zoom);

    let window = ((full_w - view_w) / 2.0, (full_h - view_h) / 2.0, view_w, view_h);
    let whole = (0.0, 0.0, full_w, full_h);
    pass::copy_region(&state.gl, &state.region_copy, &camera.scratch, state.composite.texture, state.content_size, window, 0.0, false);
    pass::copy_region(
        &state.gl,
        &state.region_copy,
        &state.composite,
        camera.scratch.texture,
        (camera.scratch.width, camera.scratch.height),
        whole,
        0.0,
        false,
    );
}

/// A layer's rectangle as its quad is drawn: from the far side back, along each axis it is mirrored on
/// (`compose::StaticImage::flip`).
fn mirrored((left, top, width, height): pass::Area, (across, down): (bool, bool)) -> pass::Area {
    let (left, width) = if across { (left + width, -width) } else { (left, width) };
    let (top, height) = if down { (top + height, -height) } else { (top, height) };
    (left, top, width, height)
}

/// Draw one finished layer into the composite under its blend mode.
///
/// `premultiplied` is true for what was drawn onto transparent black: the
/// particle pass's target and a puppet's skinned mesh. Every other layer
/// texture holds straight alpha, the way `upload_texture` left it.
fn composite_one(
    state: &State,
    target: &pass::Target,
    layer: &LiveLayer,
    source: glow::Texture,
    place: Placement,
    premultiplied: bool,
) {
    // A blend-mode layer needs the frame beneath it readable, so lift that
    // rectangle out before overwriting it. The rectangle is the rolled quad's
    // own bounding box, not the layer rect — see `pass::backdrop_rect`.
    let backdrop = state.backdrop.as_ref().filter(|_| layer.blend_mode != 0);
    if let Some(backdrop) = backdrop {
        pass::copy_area(&state.gl, target, backdrop, pass::backdrop_rect(place.rect, (place.roll, place.slant), state.content_size));
    }
    // A text's own buffer has it on the glyphs already, and not on the frame between them.
    let gain = if layer.ink.is_some() { 1.0 } else { layer.gain };
    pass::composite_layer_blended(
        &state.gl,
        &state.compositor,
        target,
        source,
        mirrored(place.rect, place.flip),
        layer.additive,
        layer.blend_mode,
        backdrop.map(|target| target.texture),
        (place.roll, place.slant),
        (place.alpha, place.tint.map(|channel| channel * gain)),
        premultiplied,
    );
}

/// Draw one particle layer's shapes and composite the result.
///
/// The composite is scissored to the rectangle the particles actually cover:
/// a system filling one corner of a 4K canvas should not cost a full-canvas
/// blend, and `scene_example8` has 35 of them.
fn composite_particles(
    state: &State,
    onto: &pass::Target,
    layer: &LiveLayer,
    sprites: &[particles::Sprite],
    ground: particles::Ground,
    shapes: Option<&particle::DrawList>,
    place: Placement,
) {
    let (Some(live), Some(list)) = (&state.particles, shapes) else { return };
    let alpha = place.alpha;
    let behind = live.behind.as_ref().filter(|_| particles::refracts(sprites));
    if let Some(behind) = behind {
        let all = compose::whole_place((0, 0), state.content_size);
        pass::copy_region(&state.gl, &state.region_copy, behind, onto.texture, state.content_size, all, 0.0, false);
    }
    let behind = behind.map(|target| target.texture);

    // Straight onto the frame: the particles *are* the composite, so there is
    // no second pass and the layer's alpha rides on each quad instead.
    if ground == particles::Ground::Over {
        particles::draw(&state.gl, &live.program, onto, list, sprites, alpha, ground, behind);
        return;
    }

    let Some(target) = &live.target else { return };
    let Some(rect) = particles::draw(&state.gl, &live.program, target, list, sprites, 1.0, ground, behind) else {
        return;
    };
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let height = onto.height as i32;
    pass::set_scissor(&state.gl, canvas_rect(rect, live.scale), height);
    composite_one(state, onto, layer, target.texture, place, true);
    pass::clear_scissor(&state.gl);
}

/// A rectangle in particle-target pixels, back in canvas pixels — rounded
/// outwards, so the bilinear upscale's edge taps stay inside the scissor.
fn canvas_rect((left, top, width, height): particles::Rect, scale: f32) -> particles::Rect {
    if scale >= 1.0 {
        return (left, top, width, height);
    }
    let up = 1.0 / scale;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "canvas coordinates, nowhere near 2^24"
    )]
    let scaled = |value: i32, round_up: bool| -> i32 {
        let scaled = value as f32 * up;
        if round_up { scaled.ceil() as i32 + 1 } else { scaled.floor() as i32 - 1 }
    };
    let (right, bottom) = (scaled(left + width, true), scaled(top + height, true));
    let (left, top) = (scaled(left, false), scaled(top, false));
    (left, top, right - left, bottom - top)
}

/// Roll for the composited quad.
///
/// A particle layer gets zero: its rect is the whole canvas, so rolling the
/// quad would swing the whole field about the canvas centre rather than about
/// the emitter. That rotation is applied to the placement instead.
fn item_roll(item: &StaticItem) -> f32 {
    match item {
        StaticItem::Image(layer) => layer.roll,
        StaticItem::Puppet(puppet) => puppet.roll,
        StaticItem::Particle(_) | StaticItem::Model(_) => 0.0,
    }
}

/// Whether a layer is drawn slanted when its group is (`Placement::slant`).
fn leans(item: &StaticItem) -> bool {
    match item {
        StaticItem::Image(layer) => layer.text.is_none() && !layer.composition,
        StaticItem::Puppet(_) => true,
        StaticItem::Particle(_) | StaticItem::Model(_) => false,
    }
}

/// What a layer's per-frame CPU work produced, before the GL context gets it.
enum Refreshed {
    /// Fresh pixels and where they sit: a redrawn text or video frame, or a particle system that still
    /// rasterizes on the CPU.
    Image(RgbaImage, pass::Area),
    /// A text's new words, where they sit, and with a chain how large a pixel of them is in WE.
    Text(RgbaImage, pass::Area, Option<(f32, f32)>),
    /// A puppet's deformed mesh, for its skin to draw.
    Mesh(compose::WarpMesh),
    /// A video's next decoded frame, for its `yuv` converter to draw.
    Frame(ffmpeg_next::frame::Video),
    /// A particle system's shapes for this frame, for the instanced pass.
    Shapes(particle::DrawList),
}

/// `build_layers`' output: the z-ordered layers and the reconciled list of what is still not simulated.
struct Built {
    layers: Vec<LiveLayer>,
    omissions: Vec<String>,
    /// What fraction of the canvas the shared particle target covers.
    particle_scale: f32,
}

/// Replace `stale` with `replacement` in `notes`, if present.
fn swap_note(notes: &mut [String], stale: &str, replacement: String) {
    if let Some(slot) = notes.iter_mut().find(|note| *note == stale) {
        *slot = replacement;
    }
}

/// A layer's pixels this frame: its chain's output, or its own texture when it has no chain. `None` for
/// a kind that owns no texture (`ParticleGpu`). `place` is where it lands on a flat canvas.
fn layer_output(
    state: &State,
    layer: &LiveLayer,
    place: Option<Placement>,
    finished: &HashMap<i64, glow::Texture>,
    scripted: Option<&Scripted>,
    time: f32,
) -> Result<Option<glow::Texture>> {
    let Some(textures) = &layer.textures else { return Ok(None) };
    let Some(chain) = &layer.chain else {
        return Ok(Some(match &layer.kind {
            // Nothing processed it, so it is what was stacked into it.
            LiveKind::Composition { region, isolated: true, .. } => region.texture,
            _ => layer.ink.as_ref().map_or(textures.current(), |ink| ink.texture),
        }));
    };
    let still = still_chain(layer, chain);
    if still
        && layer.drawn.get()
        && let Some(output) = chain.output()
    {
        return Ok(Some(skinned(state, layer, output)));
    }
    // A static image's chain keeps its baked-in base, and a puppet's the flat texture its mesh draws after;
    // a text or particle layer's image changed this frame, so re-feed it.
    let base = match &layer.kind {
        _ if layer.ink.is_some() => layer.ink.as_ref().map(|ink| ink.texture),
        LiveKind::Image if layer.cover.is_some() || layer.tinted => Some(textures.current()),
        LiveKind::Image | LiveKind::Puppet { .. } => None,
        LiveKind::Composition { region, .. } => Some(region.texture),
        LiveKind::Text { .. } | LiveKind::Sheet { .. } => Some(textures.current()),
        LiveKind::Video { .. } | LiveKind::Particle { .. } | LiveKind::ParticleGpu { .. } | LiveKind::Model { .. } => {
            Some(textures.current())
        }
    };
    let (layers, values) = scripted.map_or((&[][..], &[][..]), |scripted| (&scripted.layers, &scripted.values));
    let tracked = layer.uniform_tracks.iter().map(|UniformTrack { index, track, pass, uniform, published }| {
        let frame = track_frame(layers, layer.object_index, *index, track, time);
        let value = published
            .iter()
            .enumerate()
            .map(|(channel, &base)| match model::sample_channel(track, channel, frame) {
                Some(sample) if track.relative => base + sample,
                Some(sample) => sample,
                None => base,
            })
            .collect();
        (*pass, uniform.clone(), value)
    });
    let scripted = layer
        .uniform_scripts
        .iter()
        .filter_map(|(binding, pass, uniform)| Some((*pass, uniform.clone(), scripting::floats(values.get(*binding)?)?)));
    let uniforms: Vec<(usize, String, Vec<f32>)> = tracked.chain(scripted).collect();
    if let Some(place) = place {
        chain.unproject.set(from_canvas(Placement { rect: mirrored(place.rect, place.flip), ..place }, chain.spread, state.content_size));
    }
    if chain.remembers() && !layer.drawn.get() && std::env::var_os("SIMULATE_DUMP").is_some() {
        // A dump is of one moment, and what this shows there is made of the frames before.
        for past in (1..=PAST_FRAMES).rev() {
            let then = time - f32::from(past) * chain.step.get();
            if then > 0.0 {
                chain.render_with(&state.gl, base, finished, &uniforms, then)?;
            }
        }
    }
    chain.render_with(&state.gl, base, finished, &uniforms, time)?;
    layer.drawn.set(true);
    Ok(chain.output().map(|output| skinned(state, layer, output)))
}

/// How many frames a dump draws first of an effect that builds on its last frame: five seconds of them.
const PAST_FRAMES: u16 = 300;

/// A layer's processed pixels as they go on the canvas: a puppet's drawn through its mesh, any other's as they are.
fn skinned(state: &State, layer: &LiveLayer, processed: glow::Texture) -> glow::Texture {
    let LiveKind::Puppet { skin, .. } = &layer.kind else { return processed };
    skin::draw(&state.gl, skin, Some(processed), [1.0; 3], 1.0);
    skin.target.texture
}

/// Whether `chain`'s output never changes: a still image or a puppet's flat texture, no `g_Time`, no scripted or keyframed uniform,
/// no other layer sampled. Such a chain is drawn once.
fn still_chain(layer: &LiveLayer, chain: &EffectChain) -> bool {
    matches!(layer.kind, LiveKind::Image | LiveKind::Puppet { .. })
        && layer.ink.is_none()
        && !chain.animated()
        && layer.uniform_scripts.is_empty()
        && layer.uniform_tracks.is_empty()
        && layer.references.is_empty()
}

/// `State::sampled_order`: the layers some chain samples, in an order that finishes each before its samplers.
fn sampled_order(layers: &[LiveLayer]) -> Vec<usize> {
    let ids: Vec<i64> = layers.iter().map(|layer| layer.id).collect();
    let references: Vec<Vec<i64>> = layers.iter().map(|layer| layer.references.clone()).collect();
    let sampled: HashSet<i64> = references.iter().flatten().copied().collect();
    compose::source_order(&ids, &references)
        .into_iter()
        .filter(|&index| sampled.contains(&ids[index]) && !matches!(layers[index].kind, LiveKind::Composition { .. }))
        .collect()
}

/// Tell the scripts which layers the pointer is over, as they were last placed, and what its button did. Hidden layers
/// count: 3509243656 finds the pointer with transparent squares it never shows.
fn press_layers(scripted: &mut Scripted, state: &State, static_scene: &compose::StaticScene<'_>, scene: &Scene) {
    let (Some(host), Some(pointer)) = (&scripted.host, scripted.pointer) else { return };
    if scripted.pressable.is_empty() || scripted.stopped {
        return;
    }
    let eye = static_scene.spatial.then(|| compose::Eye::of(scene, &scripted.stands).projection(state.content_size));
    let over: Vec<usize> = state
        .layers
        .iter()
        .filter(|layer| scripted.pressable.contains(&layer.object_index))
        .filter(|layer| {
            let quad = match eye.filter(|_| !matches!(layer.kind, LiveKind::Composition { .. })) {
                Some(eye) => scripted.stands.get(layer.object_index).map(|&stand| eye * stand * flat_place(layer.rect, state.content_size)),
                None => Some(on_canvas(scripted_placement(layer, 0.0, Some(scripted), static_scene.view), state.content_size)),
            };
            quad.is_some_and(|quad| covers(quad, pointer))
        })
        .map(|layer| layer.object_index)
        .collect();
    if let Err(error) = host.press(&over, scripted.button.pressed, scripted.button.released) {
        eprintln!("  {error:#}");
    }
    scripted.button = Button::default();
}

/// The unit square about the origin as a rectangle of a scene laid out in space, which was prepared about the middle of
/// the canvas, y down.
#[expect(clippy::cast_precision_loss, reason = "a canvas of a few thousand units")]
fn flat_place((left, top, width, height): pass::Area, (across, down): (u32, u32)) -> Mat4 {
    let middle = glam::Vec3::new(left + width / 2.0 - across as f32 / 2.0, down as f32 / 2.0 - top - height / 2.0, 0.0);
    Mat4::from_translation(middle) * Mat4::from_scale(glam::Vec3::new(width, height, 1.0))
}

/// The unit square about the origin as a layer lands on a flat canvas, in clip space, y up.
#[expect(clippy::cast_precision_loss, reason = "canvas coordinates, nowhere near 2^24")]
fn on_canvas(place: Placement, content: (u32, u32)) -> Mat4 {
    let half = glam::Vec3::new(content.0 as f32 / 2.0, content.1 as f32 / 2.0, 1.0);
    Mat4::from_scale(1.0 / half) * {
        let (left, top, width, height) = place.rect;
        let middle = glam::Vec3::new(left + width / 2.0 - half.x, half.y - top - height / 2.0, 0.0);
        let lean = Mat4::from_cols(glam::Vec4::X, glam::Vec4::new(place.slant, 1.0, 0.0, 0.0), glam::Vec4::Z, glam::Vec4::W);
        Mat4::from_translation(middle) * Mat4::from_rotation_z(place.roll) * lean * Mat4::from_scale(glam::Vec3::new(width, height, 1.0))
    }
}

/// From the canvas to a layer that lands on it at `place`, both from -1 to 1, y up. Its chain's picture may reach
/// `spread` times past the layer itself.
fn from_canvas(place: Placement, spread: f32, content: (u32, u32)) -> [f32; 16] {
    (Mat4::from_scale(glam::Vec3::new(2.0 * spread, 2.0 * spread, 1.0)) * on_canvas(place, content).inverse()).to_cols_array()
}

/// Whether the unit square about the origin, seen through `seen`, covers a point given in fractions from the top left.
fn covers(seen: Mat4, (x, y): (f32, f32)) -> bool {
    let point = glam::Vec2::new(x * 2.0 - 1.0, 1.0 - y * 2.0);
    let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(x, y)| seen * glam::Vec4::new(x, y, 0.0, 1.0));
    if corners.iter().any(|corner| corner.w <= 0.0) {
        return false;
    }
    let corners = corners.map(|corner| corner.truncate().truncate() / corner.w);
    let sides = [0, 1, 2, 3].map(|side| (corners[(side + 1) % 4] - corners[side]).perp_dot(point - corners[side]));
    sides.iter().all(|&side| side > 0.0) || sides.iter().all(|&side| side < 0.0)
}

/// Whether a layer shows this frame: visible, and not faded out entirely. The compositor scales a layer by
/// its alpha under every blend mode, so one at zero changes nothing.
fn shows(layer: &LiveLayer, scripted: Option<&Scripted>, time: f32, view: compose::View) -> bool {
    let visible = match scripted {
        Some(scripted) => scripted.now.get(layer.object_index).is_some_and(|anchor| anchor.visible),
        None => !layer.source,
    };
    visible && placement(layer, time, scripted, view).alpha > 0.0
}

/// One frame's layers, ready to be stacked onto the composite or into a composition layer.
struct Stack<'a> {
    state: &'a State,
    scripted: Option<&'a Scripted>,
    shown: &'a [bool],
    shapes: &'a [Option<particle::DrawList>],
    only: Option<HashSet<usize>>,
    view: compose::View,
    time: f32,
    depth: Option<Depth<'a>>,
}

/// What a frame's drawing in three dimensions needs.
struct Depth<'a> {
    space: &'a mesh::Space,
    /// Where every object stands, and scene space to clip space.
    stands: Vec<Mat4>,
    eye: Mat4,
    /// The whole scene is laid out in space, not just its models.
    spatial: bool,
    general: &'a model::General,
}

impl Stack<'_> {
    /// Stack `members`, in scene order, onto `target`, inside `depth` nested compositions. `finished` holds the
    /// outputs other chains sample.
    fn draw(&self, members: &[usize], target: &pass::Target, depth: usize, finished: &mut HashMap<i64, glow::Texture>) -> Result<()> {
        let state = self.state;
        for &index in members {
            let layer = &state.layers[index];
            if !self.shown[index] || self.only.as_ref().is_some_and(|wanted| !wanted.contains(&index)) {
                continue;
            }
            let place = placement(layer, self.time, self.scripted, self.view);

            // A GPU particle layer draws its own pixels and composites them under
            // a scissor, so it never touches a layer texture at all.
            if let LiveKind::ParticleGpu { sprites, ground, .. } = &layer.kind {
                mark(state, || format!("{} particles", layer.name));
                composite_particles(state, target, layer, sprites, *ground, self.shapes[index].as_ref(), place);
                continue;
            }

            if let LiveKind::Model { shape, albedo, masks, surface } = &layer.kind {
                mark(state, || format!("{} model", layer.name));
                // One painted with another layer is as faint as that layer is by now: 3509243656's compass ring wears a
                // hidden dot whose script brings it up only while the button is held.
                let worn = || layer.references.iter().find_map(|id| Some((*finished.get(id)?, self.alpha_of(*id))));
                if let Some((texture, alpha)) = albedo.map(|texture| (texture, 1.0)).or_else(worn) {
                    self.model(layer, target, (shape, surface), (texture, *masks), place.alpha * alpha);
                }
                continue;
            }

            self.gather(layer, place, target, depth, finished)?;
            mark(state, || format!("{} chain", layer.name));
            let source = match finished.get(&layer.id) {
                Some(&texture) => texture,
                None => match layer_output(state, layer, self.depth.as_ref().is_none_or(|depth| !depth.spatial).then_some(place), finished, self.scripted, self.time)? {
                    Some(texture) => texture,
                    None => continue,
                },
            };
            // `sampled_order` cannot finish a composition early, since it needs the frame beneath it.
            if matches!(layer.kind, LiveKind::Composition { .. }) {
                finished.insert(layer.id, source);
            }
            mark(state, || format!("{} composite", layer.name));
            let premultiplied = matches!(layer.kind, LiveKind::Puppet { .. });
            // A text's own alpha is in what its chain made of it.
            let place = if layer.ink.is_some() { Placement { alpha: 1.0, ..place } } else { place };
            if !self.rectangle(layer, target, source, place.alpha, premultiplied) {
                composite_one(state, target, layer, source, place, premultiplied);
            }
        }
        Ok(())
    }

    /// How opaque the layer of this id is now.
    fn alpha_of(&self, id: i64) -> f32 {
        let named = self.state.layers.iter().find(|layer| layer.id == id);
        named.map_or(1.0, |layer| placement(layer, self.time, self.scripted, self.view).alpha)
    }

    /// Draw a model, painted with `(colour, masks)`.
    fn model(
        &self,
        layer: &LiveLayer,
        target: &pass::Target,
        (shape, surface): (&mesh::Shape, &Painted),
        (texture, masks): (glow::Texture, Option<glow::Texture>),
        alpha: f32,
    ) {
        let Some(depth) = &self.depth else { return };
        let Some(&world) = depth.stands.get(layer.object_index) else { return };
        let general = depth.general;
        let white = model::Vec3::splat(1.0);
        let paint = mesh::Paint {
            texture,
            masks,
            color: surface.color,
            alpha: surface.alpha * alpha * layer.alpha_static,
            brightness: surface.brightness,
            emissive: surface.emissive,
            emissive_brightness: surface.emissive_brightness,
            ambient: if surface.lighting { (general.ambientcolor, general.skylightcolor) } else { (white, white) },
            hdr: general.hdr,
            premultiplied: false,
            opaque: surface.opaque,
            additive: layer.additive,
            both_sides: surface.both_sides,
        };
        mesh::draw(&self.state.gl, depth.space, target, Some(shape), world, depth.eye, &paint);
    }

    /// Draw a layer of a scene laid out in space as the rectangle it is there. `false` for one that belongs flat on the
    /// screen: every layer of a flat scene, and a full-screen layer of any.
    fn rectangle(&self, layer: &LiveLayer, target: &pass::Target, source: glow::Texture, alpha: f32, premultiplied: bool) -> bool {
        let Some(depth) = self.depth.as_ref().filter(|depth| depth.spatial) else { return false };
        if matches!(layer.kind, LiveKind::Composition { .. }) {
            return false;
        }
        let Some(&stand) = depth.stands.get(layer.object_index) else { return true };
        // A layer without effects is read as its texture is, mipmaps and all; what a chain drew has none.
        if layer.chain.is_none() {
            mesh::shrink_smoothly(&self.state.gl, source, matches!(layer.kind, LiveKind::Image) && layer.drawn.replace(true));
        }
        let world = stand * flat_place(mirrored(layer.rect, layer.flip), self.state.content_size);
        let blend = if layer.additive { Blend::Add } else { Blend::Over };
        mesh::draw(&self.state.gl, depth.space, target, None, world, depth.eye, &mesh::Paint::flat(source, alpha, blend, premultiplied));
        true
    }

    /// Fill a composition layer's region: the frame beneath it, or nothing when it is isolated, with its own
    /// children over that, cut to its rectangle. Its effects therefore reach the children too — 3438699689
    /// hides its player controls by fading the composition holding them.
    fn gather(
        &self,
        layer: &LiveLayer,
        place: Placement,
        beneath: &pass::Target,
        depth: usize,
        finished: &mut HashMap<i64, glow::Texture>,
    ) -> Result<()> {
        let state = self.state;
        if layer.ink.is_some() {
            let flat = self.depth.as_ref().is_none_or(|depth| !depth.spatial);
            ink(state, layer, place, flat.then_some(beneath));
        }
        let LiveKind::Composition { region, isolated, members } = &layer.kind else { return Ok(()) };
        let gl = &state.gl;
        let mut content = beneath;
        if let Some(group) = state.groups.get(depth).filter(|_| *isolated || !members.is_empty()) {
            if *isolated {
                pass::clear_target(gl, group, [0.0; 4]);
            } else {
                let whole = compose::whole_place((0, 0), (group.width, group.height));
                pass::copy_region(gl, &state.region_copy, group, beneath.texture, state.content_size, whole, 0.0, false);
            }
            self.draw(members, group, depth + 1, finished)?;
            content = group;
        }
        mark(state, || format!("{} copy", layer.name));
        // Read as mirrored as it will be drawn: the frame comes back the right way round, and only the effects are turned.
        let rect = mirrored(place.rect, place.flip);
        pass::copy_region(gl, &state.region_copy, region, content.texture, state.content_size, rect, place.roll, *isolated);
        Ok(())
    }
}

/// Fill what a text's effects start from (`LiveLayer::ink`), over nothing when it is finished before the frame `beneath` it.
fn ink(state: &State, layer: &LiveLayer, place: Placement, beneath: Option<&pass::Target>) {
    let (Some(region), Some(textures)) = (&layer.ink, &layer.textures) else { return };
    let gl = &state.gl;
    match beneath {
        Some(beneath) => {
            let spread = layer.chain.as_ref().map_or(1.0, |chain| chain.spread);
            let rect = mirrored(spread_rect(place.rect, 1.0 / spread), place.flip);
            pass::copy_region(gl, &state.region_copy, region, beneath.texture, state.content_size, rect, place.roll, false);
        }
        None => pass::clear_target(gl, region, [0.0; 4]),
    }
    pass::ink_region(gl, &state.region_copy, region, textures.current(), (place.alpha, layer.gain));
}

/// Hand every layer to the composition that holds it (`LiveKind::Composition::members`); returns the layers no
/// composition holds and how deep the compositions nest.
fn group_layers(objects: &[model::Object], layers: &mut [LiveLayer]) -> (Vec<usize>, usize) {
    // A composition with no chain that copies its background draws the same picture as its children alone do.
    let holders: HashMap<i64, usize> = layers
        .iter()
        .enumerate()
        .filter(|(_, layer)| match layer.kind {
            LiveKind::Composition { isolated, .. } => isolated || layer.chain.is_some(),
            _ => false,
        })
        .map(|(index, layer)| (layer.id, index))
        .collect();
    let ids: Vec<i64> = layers.iter().map(|layer| layer.id).collect();
    let held: Vec<Vec<i64>> = ids.iter().map(|&id| compose::holders_of(objects, id, &holders)).collect();
    let mut roots = Vec::new();
    for (index, held) in held.iter().enumerate() {
        match held.first().map(|id| holders[id]) {
            Some(holder) => {
                if let LiveKind::Composition { members, .. } = &mut layers[holder].kind {
                    members.push(index);
                }
            }
            None => roots.push(index),
        }
    }
    let depth = holders.keys().map(|&id| 1 + compose::holders_of(objects, id, &holders).len()).max().unwrap_or(0);
    (roots, depth)
}

/// The bloom this frame: as published, unless a script has changed it. Scripts reach the plain pair, which an HDR
/// scene does not read.
fn bloom_now(published: bloom::Settings, scene: &Scene, scripted: Option<&Scripted>) -> Option<bloom::Settings> {
    match scripted.and_then(|scripted| scripted.bloom) {
        None => scene.general.bloom.then_some(published),
        Some(driven) if scene.general.hdr => driven.on.then_some(published),
        Some(driven) => {
            driven.on.then_some(bloom::Settings { strength: driven.strength, threshold: driven.threshold, ..published })
        }
    }
}

/// Returns `true` when the caller should close the window (the debug dump hook
/// asks for this after writing its frame).
fn redraw(app: &mut App, time: f32) -> Result<bool> {
    let App { static_scene, state, scripted, scene, pointer, ear, sounds, .. } = app;
    let (Some(state), Some(static_scene)) = (state.as_mut(), static_scene.as_ref()) else {
        return Ok(false);
    };
    pointer.follow(scene, static_scene, &mut state.layers, time);
    if let Some(ear) = ear {
        listen(ear, &mut state.layers, scripted.as_ref(), time);
    }
    if let Some(scripted) = scripted.as_mut() {
        scripted.focus = pointer.cursor.focus;
        // `SIMULATE_CLICK`: a press of the pinned pointer at that moment, so that what it brings up can be dumped.
        let click = std::env::var("SIMULATE_CLICK").ok().and_then(|value| value.parse::<f32>().ok());
        if let Some(at) = click.filter(|&at| scripted.clock < at && at <= time) {
            advance_scripts(scripted, scene, at);
            scripted.button = Button { pressed: true, released: true };
        }
        press_layers(scripted, state, static_scene, scene);
        advance_scripts(scripted, scene, time);
        show_covers(state, scripted)?;
        repaint(state, scripted, static_scene)?;
        switch_effects(state, scripted);
    }
    if let Some(sounds) = sounds {
        sounds.play(scene, scripted.as_ref(), state.clock, false);
    }

    let shown: Vec<bool> = state.layers.iter().map(|layer| shows(layer, scripted.as_ref(), time, static_scene.view)).collect();
    // A layer nobody sees and no chain samples skips its CPU work: a day/night scene's four hidden videos
    // decoded every frame (3326873240).
    let active: Vec<bool> =
        shown.iter().enumerate().map(|(index, &shown)| shown || state.sampled_order.contains(&index)).collect();
    let shapes = refresh_layers(state, static_scene, scripted.as_ref().map(|scripted| (scripted, &**scene)), &active, time)?;

    // Stack the layers into the composite target, each under its blend mode.
    let gpu_start = Instant::now();
    mark(state, || "clear".to_string());
    pass::clear_target(&state.gl, &state.composite, state.background);

    // A layer another chain samples is finished first, so the chain sampling it sees this frame's pixels.
    let mut finished: HashMap<i64, glow::Texture> = HashMap::new();
    for &index in &state.sampled_order {
        let layer = &state.layers[index];
        mark(state, || format!("{} chain", layer.name));
        let place = placement(layer, time, scripted.as_ref(), static_scene.view);
        ink(state, layer, place, None);
        let place = (!static_scene.spatial).then_some(place);
        if let Some(texture) = layer_output(state, layer, place, &finished, scripted.as_ref(), time)? {
            finished.insert(layer.id, texture);
        }
    }

    let stack = Stack {
        state,
        scripted: scripted.as_ref(),
        shown: &shown,
        shapes: &shapes,
        only: layer_filter(),
        view: static_scene.view,
        time,
        depth: state.space.as_ref().map(|space| {
            mesh::clear_depth(&state.gl, &state.composite);
            let stands = match &scripted {
                Some(scripted) => scripted.stands.clone(),
                None => compose::stands_from(&scene.objects, compose::Parallax::of(scene), |_, object| compose::Node::of(object)),
            };
            let eye = if static_scene.spatial {
                compose::Eye::of(scene, &stands).projection(state.content_size)
            } else {
                compose::straight_on(static_scene.view, state.content_size)
            };
            Depth { space, stands, eye, spatial: static_scene.spatial, general: &scene.general }
        }),
    };
    stack.draw(&state.roots, &state.composite, 0, &mut finished)?;

    // Scene bloom runs over the finished stack, the way WE post-processes the
    // whole frame rather than any one layer.
    if let Some((compiled, settings)) = &state.bloom
        && let Some(settings) = bloom_now(*settings, scene, scripted.as_ref())
    {
        mark(state, || "bloom".to_string());
        bloom::apply(&state.gl, compiled, &state.composite, settings);
    }

    // The camera acts on the finished frame, after every layer and the bloom,
    // which is the one point where the whole picture exists in canvas pixels.
    mark(state, || "camera".to_string());
    apply_camera(state);

    state.frames_since.gpu += gpu_start.elapsed();

    // Debug hook: `SIMULATE_DUMP=<path>` writes the composited frame (the live
    // pipeline's own output, before the window blit) and exits, so the
    // per-layer chains + GPU compositing can be eyeballed headlessly.
    // Pair with `SIMULATE_TIME=<secs>` to pin `g_Time`.
    if let Ok(path) = std::env::var("SIMULATE_DUMP") {
        state.frames_drawn += 1;
        if state.frames_drawn >= 2 {
            let frame = capture::read_rgba(
                &state.gl,
                state.composite.framebuffer,
                state.composite.width,
                state.composite.height,
            )?;
            frame.save(&path).with_context(|| format!("writing {path}"))?;
            println!("  wrote {path}");
            return Ok(true);
        }
    }

    present(state)?;
    Ok(false)
}

/// Blit the finished frame to the window, swap, and report the frame rate.
fn present(state: &mut State) -> Result<()> {
    let present_start = Instant::now();
    let size = state.window.inner_size();
    let sized = present_start.elapsed();
    #[expect(clippy::cast_possible_wrap, reason = "window dimensions are nowhere near i32::MAX")]
    let window = (size.width as i32, size.height as i32);
    mark(state, || "blit".to_string());
    let blit = |screen, quad: &pass::Quad| {
        pass::blit_to_screen(&state.gl, (screen, window), &state.blit, quad, state.composite.texture, state.content_size, state.fit);
    };
    #[cfg(windows)]
    if let Some((canvas, quad)) = &mut state.canvas {
        canvas.show(|screen| blit(Some(screen), quad))?;
    } else {
        blit(None, &state.display_quad);
    }
    #[cfg(not(windows))]
    blit(None, &state.display_quad);
    if let Some(timers) = &state.timers {
        timer::end_frame(&state.gl, &mut timers.borrow_mut());
    }
    // Timed separately from `gpu` above, which only counts issuing the commands
    // — GL runs them asynchronously, so this is where the GPU is actually
    // waited on, and where vsync sleeps. The two together are what says whether
    // a slow frame is real work or an idle wait for the display.
    let swap_start = Instant::now();
    state.frames_since.present += swap_start - present_start;
    state.frames_since.sized += sized;
    #[cfg(windows)]
    let swaps = state.canvas.is_none();
    #[cfg(not(windows))]
    let swaps = true;
    if swaps {
        state.surface.swap_buffers(&state.context).context("swapping buffers")?;
    }
    state.frames_since.swap += swap_start.elapsed();

    // The background goes on for days, and what it says is kept.
    let every = if state.fit == pass::Fit::Cover { 60 } else { 1 };
    if report_fps(&mut state.frames_since, every)
        && let Some(timers) = &state.timers
    {
        let (spans, total) = timer::take(&mut timers.borrow_mut(), 8);
        let spans: Vec<String> = spans.iter().map(|(label, ms)| format!("{label} {ms:.2}")).collect();
        println!("    gpu {total:.2} ms: {}", spans.join(", "));
        let cpu: Vec<String> =
            timer::take_cpu(&mut timers.borrow_mut(), 5).iter().map(|(label, ms)| format!("{label} {ms:.2}")).collect();
        println!("    cpu by layer: {}", cpu.join(", "));
    }
    Ok(())
}

/// Every layer's per-frame CPU work, and the uploads that follow it.
///
/// Returns each layer's particle shapes, for the composite to draw in z-order:
/// they cannot be drawn here, because this thread owns the GL context and the
/// draw has to happen between the layers beneath and above them.
fn refresh_layers(
    state: &mut State,
    static_scene: &compose::StaticScene<'_>,
    driven: Option<(&Scripted, &Scene)>,
    active: &[bool],
    time: f32,
) -> Result<Vec<Option<particle::DrawList>>> {
    let texts: &[scripting::LayerState] = driven.map_or(&[], |(scripted, _)| scripted.layers.as_slice());
    // Worked out here rather than in the parallel pass below: the script host is not `Sync`.
    let eye = driven.filter(|_| static_scene.spatial).map(|(scripted, scene)| compose::Eye::of(scene, &scripted.stands));
    let driven: Vec<(Option<model::InstanceOverride>, Option<Moved>)> = state
        .layers
        .iter()
        .map(|layer| match driven.filter(|_| layer.emitter.is_some()) {
            Some((scripted, scene)) => {
                let index = layer.object_index;
                (particle_overrides(scripted, scene, index, time), Moved::of(scripted, scene, index, eye))
            }
            None => (None, None),
        })
        .collect();
    // Per-frame CPU work: re-skin puppets, re-simulate particles, then upload
    // each fresh image into the next texture in its ring.
    // Each layer's own image is independent of every other layer's, so the two
    // halves are split: raster across all cores, then upload on this thread,
    // which is the one that owns the GL context. `scene_example8` has 35
    // particle systems and spent 230 ms a frame here doing them one at a time.
    let cpu_start = Instant::now();
    let clock = state.clock;
    let refreshed = state
        .layers
        .par_iter_mut()
        .zip(driven.par_iter())
        .zip(active.par_iter())
        .map(|((layer, (overrides, moved)), &active)| {
            if !active {
                return (Ok(None), Duration::ZERO);
            }
            let started = Instant::now();
            let refreshed = refresh_one(layer, overrides.as_ref(), *moved, static_scene, texts, (time, clock));
            (refreshed, started.elapsed())
        })
        .collect::<Vec<_>>();
    if let Some(timers) = &state.timers {
        let spans = state.layers.iter().zip(&refreshed).map(|(layer, (_, spent))| (layer.name.as_str(), *spent));
        timer::add_cpu(&mut timers.borrow_mut(), spans);
    }
    let refreshed = refreshed.into_iter().map(|(refreshed, _)| refreshed).collect::<Result<Vec<_>>>()?;

    // Shapes cannot be drawn here — this thread owns the GL context, and the
    // composite below needs them in z-order — so they ride along to it.
    let upload_start = Instant::now();
    let mut shapes = Vec::with_capacity(state.layers.len());
    for (layer, refreshed) in state.layers.iter_mut().zip(refreshed) {
        match refreshed {
            Some(Refreshed::Image(image, rect)) => {
                layer.rect = rect;
                if let Some(textures) = &mut layer.textures {
                    textures.refresh(&state.gl, &image)?;
                }
                shapes.push(None);
            }
            Some(Refreshed::Text(image, rect, scale)) => {
                layer.rect = rect;
                if let Some(textures) = &mut layer.textures {
                    textures.refresh(&state.gl, &image)?;
                }
                if let Some(ink) = &mut layer.ink {
                    ink.resize(&state.gl, image.dimensions());
                }
                if let Some((chain, scale)) = layer.chain.as_mut().zip(scale) {
                    chain.resize(&state.gl, image.dimensions(), scale);
                }
                shapes.push(None);
            }
            Some(Refreshed::Mesh(mesh)) => {
                if let LiveKind::Puppet { skin, .. } = &layer.kind {
                    skin::pose(&state.gl, skin, &mesh.positions, mesh.alphas.as_deref());
                    // With a chain, `layer_output` draws it once the chain has run.
                    if layer.chain.is_none() {
                        skin::draw(&state.gl, skin, None, mesh.tint, mesh.alpha);
                    }
                }
                shapes.push(None);
            }
            Some(Refreshed::Frame(frame)) => {
                if let LiveKind::Video { gpu: Some(gpu), tint: (color, brightness, alpha), .. } = &layer.kind {
                    let tint = [color.x, color.y, color.z].map(|channel| (channel * brightness).max(0.0));
                    let planes = [0, 1, 2].map(|plane| (frame.data(plane), frame.stride(plane)));
                    yuv::draw(&state.gl, gpu, planes, tint, alpha.clamp(0.0, 1.0));
                }
                shapes.push(None);
            }
            Some(Refreshed::Shapes(list)) => shapes.push(Some(list)),
            None => shapes.push(None),
        }
    }
    state.frames_since.upload += upload_start.elapsed();

    state.frames_since.cpu += cpu_start.elapsed();
    Ok(shapes)
}

/// Where scripts and keyframes have taken a particle system since it was prepared.
#[derive(Clone, Copy)]
enum Moved {
    Flat {
        /// In scene units, y up.
        by: glam::Vec3,
        turn: particle::Turn,
    },
    /// In a scene laid out in space: the system's space as the camera sees it, and the tangent of half its view.
    Seen(Mat4, f32),
}

impl Moved {
    fn of(scripted: &Scripted, scene: &Scene, object_index: usize, eye: Option<compose::Eye>) -> Option<Self> {
        if let Some(eye) = eye {
            return Some(Moved::Seen(eye.view * *scripted.stands.get(object_index)?, eye.half_view));
        }
        let object = scene.objects.get(object_index)?;
        let (base, now) = (scripted.base.get(object_index)?, scripted.now.get(object_index)?);
        let by = glam::Vec3::new(now.origin.x - base.origin.x, now.origin.y - base.origin.y, now.origin.z - base.origin.z);
        Some(Moved::Flat { by, turn: particle::Turn::new(model::Vec3 { z: now.roll, ..object.angles }, now.scale) })
    }
}

/// Put a particle system's emitter, and with it every particle, where its scripts and the shaking camera have it at
/// `time`. 3448877775's `zzz` belongs at the pointer; left where the file has it, it lay over the girl's head.
fn place_emitter(
    placement: &mut particle::Placement,
    (rest, depth): (glam::Vec2, f32),
    moved: Option<Moved>,
    camera: Option<LayerShake>,
    time: f32,
) {
    let unit = placement.px_per_unit;
    placement.origin_px = rest;
    match moved {
        Some(Moved::Flat { by, turn }) => {
            placement.origin_px += glam::Vec2::new(by.x, -by.y) * unit;
            placement.depth = depth + by.z;
            placement.turn = turn;
        }
        Some(Moved::Seen(seen, half_view)) => placement.stand(seen, half_view),
        None => {}
    }
    if let Some(camera) = camera {
        let (x, y) = camera.shift(time, unit);
        placement.origin_px += glam::Vec2::new(x, y);
    }
}

/// Have a particle system emit what a script asked it to.
fn release(placement: &mut particle::Placement, state: Option<&scripting::LayerState>) {
    if let Some(state) = state.filter(|state| state.released.as_slice() != &*placement.released) {
        placement.released = Arc::from(state.released.as_slice());
    }
}

/// One layer's per-frame CPU work: what it needs uploaded or drawn this frame, if anything.
fn refresh_one(
    layer: &mut LiveLayer,
    overrides: Option<&model::InstanceOverride>,
    moved: Option<Moved>,
    static_scene: &compose::StaticScene<'_>,
    texts: &[scripting::LayerState],
    (time, clock): (f32, f64),
) -> Result<Option<Refreshed>> {
    let (emitter, camera) = (layer.emitter.unwrap_or_default(), layer.camera);
    match &mut layer.kind {
        // A composition layer's input is produced on the GPU during the
        // composite pass below, not here.
        LiveKind::Image | LiveKind::Composition { .. } | LiveKind::Model { .. } => Ok(None),
        LiveKind::Sheet { item, shown, size } => {
            let StaticItem::Image(image) = &static_scene.items[*item] else {
                unreachable!("a Sheet LiveKind always points at an Image item")
            };
            let Some(sheet) = &image.object.sheet else { return Ok(None) };
            let wanted = texts.get(layer.object_index).and_then(|state| state.sheet).unwrap_or_else(|| sheet.frame_at(time));
            if wanted == *shown {
                return Ok(None);
            }
            *shown = wanted;
            let cell = compose::sheet_frame(image, sheet, wanted, *size)
                .with_context(|| format!("cutting frame {wanted} of {}'s texture", layer.name))?;
            Ok(Some(Refreshed::Image(cell, layer.rect)))
        }
        LiveKind::Text { style, shown, frame } => {
            let state = texts.get(layer.object_index);
            let moved = state.and_then(|state| state.align.as_ref()).is_some_and(|align| style.realign(align));
            let wanted = state.and_then(|state| state.text.as_ref());
            let Some(wanted) = wanted.filter(|wanted| (moved || *wanted != shown) && text::drawable(wanted)) else {
                return Ok(None);
            };
            let drawn = text::draw(style, wanted, frame);
            shown.clone_from(wanted);
            let rect = compose::whole_place((drawn.left, drawn.top), drawn.image.dimensions());
            let (image, scale) = drawn.effect.map_or((drawn.image, None), |(image, scale)| (image, Some(scale)));
            Ok(Some(Refreshed::Text(image, rect, scale)))
        }
        LiveKind::Video { video, tint: (color, brightness, alpha), .. } => {
            let played = texts.get(layer.object_index).and_then(|state| state.video).map_or(clock, f64::from);
            let frame = video.frame_at(played).with_context(|| format!("playing {}'s video", layer.name))?;
            Ok(frame.map(|picture| match picture {
                video::Picture::Planes(planes) => Refreshed::Frame(planes),
                video::Picture::Pixels(mut image) => {
                    compose::apply_tint(&mut image, *color, *brightness, *alpha);
                    Refreshed::Image(image, layer.rect)
                }
            }))
        }
        LiveKind::Puppet { item, .. } => {
            let StaticItem::Puppet(puppet) = &static_scene.items[*item] else {
                unreachable!("a Puppet LiveKind always points at a Puppet item")
            };
            let clips = clips_of(texts, layer.object_index, puppet.object, time);
            Ok(Some(Refreshed::Mesh(compose::warp_mesh(puppet, &clips))))
        }
        LiveKind::ParticleGpu { placement, preset_path, presets, table, cache, .. } => {
            if let Some(overrides) = overrides {
                placement.overrides = *overrides;
            }
            release(placement, texts.get(layer.object_index));
            place_emitter(placement, emitter, moved, camera, time);
            let list = particle::build_draw_list(presets, table, preset_path, placement, time, Some(cache))
                .with_context(|| format!("simulating {preset_path}"))?;
            Ok(Some(Refreshed::Shapes(list)))
        }
        LiveKind::Particle { placement, preset_path, presets, tints } => {
            if let Some(overrides) = overrides {
                placement.overrides = *overrides;
            }
            release(placement, texts.get(layer.object_index));
            place_emitter(placement, emitter, moved, camera, time);
            let image = particle::render_system_from(presets, preset_path, placement, time, tints)
                .with_context(|| format!("simulating {preset_path}"))?
                .image;
            Ok(Some(Refreshed::Image(image, layer.rect)))
        }
    }
}

/// `SIMULATE_LAYERS=0,4,7-9` composites only those layers, so a defect can be
/// bisected down to the layer that carries it. `all` keeps every layer and just
/// prints the roster, which is how the indices are discovered. Unset means every
/// layer, silently.
fn layer_filter() -> Option<HashSet<usize>> {
    let spec = std::env::var("SIMULATE_LAYERS").ok()?;
    if spec.trim() == "all" {
        return None;
    }
    let mut wanted = HashSet::new();
    for part in spec.split(',').map(str::trim).filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((first, last)) => {
                if let (Ok(first), Ok(last)) = (first.trim().parse(), last.trim().parse::<usize>()) {
                    wanted.extend(first..=last);
                }
            }
            None => {
                if let Ok(index) = part.parse() {
                    wanted.insert(index);
                }
            }
        }
    }
    Some(wanted)
}

/// Frame rate plus where the frame went, split at the one seam that matters:
/// the CPU half re-skins puppets and re-simulates particles, the GPU half runs
/// the effect chains and composites. A scene that is slow is almost always slow
/// in one of the two, and guessing which is what a profiler is for.
struct FrameStats {
    since: Instant,
    frames: u32,
    cpu: Duration,
    upload: Duration,
    gpu: Duration,
    swap: Duration,
    present: Duration,
    sized: Duration,
    /// The whole of `redraw`, so whatever the four buckets above do not cover
    /// is attributable rather than just missing.
    frame: Duration,
    /// When the frame before this one was done, and the longest wait between two: an average hides a stutter, such as a
    /// video's return to its start.
    last: Instant,
    longest: Duration,
}

impl FrameStats {
    /// Statistics from `last` on, the moment the frame before was done.
    fn from(last: Instant) -> Self {
        FrameStats {
            since: last,
            last,
            longest: Duration::ZERO,
            frames: 0,
            cpu: Duration::ZERO,
            upload: Duration::ZERO,
            gpu: Duration::ZERO,
            swap: Duration::ZERO,
            present: Duration::ZERO,
            sized: Duration::ZERO,
            frame: Duration::ZERO,
        }
    }
}

/// Print a frame-rate line about every `seconds` so a slow scene is visible
/// without a profiler.
fn report_fps(stats: &mut FrameStats, seconds: u64) -> bool {
    stats.frames += 1;
    let now = Instant::now();
    stats.longest = stats.longest.max(now - stats.last);
    stats.last = now;
    let elapsed = now - stats.since;
    if elapsed.as_secs() < seconds {
        return false;
    }
    let frames = f64::from(stats.frames);
    let fps = frames / elapsed.as_secs_f64();
    let cpu = stats.cpu.as_secs_f64() * 1000.0 / frames;
    let gpu = stats.gpu.as_secs_f64() * 1000.0 / frames;
    let upload = stats.upload.as_secs_f64() * 1000.0 / frames;
    let swap = stats.swap.as_secs_f64() * 1000.0 / frames;
    // Whatever the frame period is that `redraw` did not spend: the event
    // loop's own round trip.
    let loop_ms = (elapsed.as_secs_f64() - stats.frame.as_secs_f64()) * 1000.0 / frames;
    let present = stats.present.as_secs_f64() * 1000.0 / frames;
    let sized = stats.sized.as_secs_f64() * 1000.0 / frames;
    println!(
        "  {fps:.0} fps  (cpu {cpu:.1}, upload {upload:.1}, gpu {gpu:.1}, present {present:.1} [sized {sized:.1}], swap {swap:.1}, loop {loop_ms:.1} ms), longest {:.1} ms",
        stats.longest.as_secs_f64() * 1000.0
    );
    *stats = FrameStats::from(now);
    true
}

/// The composite order, so `SIMULATE_LAYERS` can name an index.
fn report_layer_roster(layers: &[LiveLayer]) {
    if std::env::var_os("SIMULATE_LAYERS").is_none() {
        return;
    }
    for (index, layer) in layers.iter().enumerate() {
        let kind = match layer.kind {
            LiveKind::Image => "image",
            LiveKind::Model { .. } => "model",
            LiveKind::Text { .. } => "text",
            LiveKind::Sheet { .. } => "sheet",
            LiveKind::Video { .. } => "video",
            LiveKind::Composition { .. } => "composition",
            LiveKind::Puppet { .. } => "puppet",
            LiveKind::Particle { .. } => "particle",
            LiveKind::ParticleGpu { .. } => "particle/gl",
        };
        let chain = if layer.chain.is_some() { "chain" } else { "     " };
        let (left, top, width, height) = layer.rect;
        println!(
            "  [{index:2}] {kind:11} blend {:2} {chain} rect {left:.2},{top:.2} {width:.2}x{height:.2} roll {:.3}  {}",
            layer.blend_mode, layer.roll, layer.name
        );
    }
}

/// A scene background pixel as a normalized RGBA clear colour.
fn normalized_rgba(pixel: image::Rgba<u8>) -> [f32; 4] {
    pixel.0.map(|channel| f32::from(channel) / 255.0)
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        match self.open_window(event_loop) {
            Ok(state) => {
                self.ear = listens(self.scene, &state.layers).then(Ear::open).flatten();
                self.state = Some(state);
                // Opening takes half a second, which would be missing from the start of a video.
                self.start = Instant::now();
            }
            Err(error) => {
                self.failed = Some(error);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if self.state.is_none() {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && event.logical_key == Key::Named(NamedKey::Escape) =>
            {
                event_loop.exit();
            }
            WindowEvent::Occluded(occluded) => {
                self.pause(occluded);
            }
            // Explorer ended, and the window on its desktop with it.
            WindowEvent::Destroyed if self.background.is_some() => {
                self.failed = desktop::again().err();
                event_loop.exit();
            }
            WindowEvent::CursorMoved { position, .. } => self.point((position.x, position.y)),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => self.press(state.is_pressed()),
            WindowEvent::Resized(size) => {
                if let (Some(width), Some(height), Some(state)) =
                    (NonZeroU32::new(size.width), NonZeroU32::new(size.height), &mut self.state)
                {
                    state.surface.resize(&state.context, width, height);
                    #[cfg(windows)]
                    if let Some((canvas, _)) = &mut state.canvas
                        && let Err(error) = canvas.resize((size.width, size.height))
                    {
                        eprintln!("  {error:#}");
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let clock = std::env::var("SIMULATE_TIME").ok().and_then(|value| value.parse().ok()).unwrap_or_else(|| self.start.elapsed().as_secs_f64());
                #[expect(clippy::cast_possible_truncation, reason = "what shaders and scripts take")]
                let time = clock as f32;
                if let Some(state) = &mut self.state {
                    state.clock = clock;
                }
                let started = Instant::now();
                let drawn = redraw(self, time);
                if let Some(state) = &mut self.state {
                    state.frames_since.frame += started.elapsed();
                    if let Some(gap) = state.min_frame {
                        // A frame more than a whole gap late restarts the grid rather than bursting to catch up.
                        let next = state.next_due + gap;
                        state.next_due = if started > next { started + gap } else { next };
                    }
                }
                match drawn {
                    Ok(true) => event_loop.exit(),
                    Ok(false) => {
                        if let Some(state) = self.state.as_ref().filter(|_| self.watch.is_none()) {
                            self.watch = desktop::Watch::new(&state.window, self.background.as_ref().map(|background| background.pause), Some(&self.standing));
                        }
                    }
                    Err(error) => {
                        eprintln!("Error: drawing a frame\nCaused by: {error:#}");
                        event_loop.exit();
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(hidden) = self.watch.as_mut().and_then(desktop::Watch::hidden) {
            self.pause(hidden);
        }
        let Some(state) = &self.state else { return };
        if state.occluded {
            // This actually sleeps the thread, where `Poll` would spin
            // through the run loop for frames nobody would see. Where there is
            // an un-occlusion event it wakes the loop; elsewhere `watch` looks.
            event_loop.set_control_flow(ControlFlow::wait_duration(desktop::LOOK_EVERY));
            return;
        }
        // Sleeping until the next frame is due is the whole saving: `Poll`
        // would return here immediately and draw a frame the display cannot
        // show, at full GPU cost.
        if state.min_frame.is_some() && Instant::now() < state.next_due {
            event_loop.set_control_flow(ControlFlow::WaitUntil(state.next_due));
            return;
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        state.window.request_redraw();
        if let Some((at, pressed)) = self.watch.as_mut().and_then(desktop::Watch::pointer) {
            self.point((f64::from(at.0), f64::from(at.1)));
            if pressed != self.pointer.held {
                self.press(pressed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    /// A layer half the canvas wide, a quarter turned, about a point right of the middle.
    #[test]
    fn a_click_lands_on_the_layer_drawn_there() {
        let place = super::Placement { rect: (1200.0, 440.0, 400.0, 200.0), roll: std::f32::consts::FRAC_PI_2, slant: 0.0, flip: (false, false), alpha: 1.0, tint: [1.0; 3] };
        let on = |x: f32, y: f32| super::covers(super::on_canvas(place, (1920, 1080)), (x / 1920.0, y / 1080.0));
        assert!(on(1400.0, 540.0) && on(1400.0, 730.0) && on(1310.0, 540.0));
        assert!(!on(1250.0, 540.0) && !on(1400.0, 750.0));
        // Behind the camera, nothing is.
        let behind = super::Mat4::from_cols_array(&[1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., -1.]);
        assert!(!super::covers(behind, (0.5, 0.5)));
    }

    #[test]
    fn an_effect_finds_the_pointer_on_its_layer() {
        // The layer covers the canvas's right half; mirrored, its own left is on the canvas's right.
        let seen = |rect, (x, y): (f32, f32), on_layer: (f32, f32)| {
            let place = super::Placement { rect, roll: 0.0, slant: 0.0, flip: (false, false), alpha: 1.0, tint: [1.0; 3] };
            let at = super::Mat4::from_cols_array(&super::from_canvas(place, 1.0, (1920, 1080))) * glam::Vec4::new(x, y, 0.0, 1.0);
            at.abs_diff_eq(glam::Vec4::new(on_layer.0, on_layer.1, 0.0, 1.0), 1e-5)
        };
        assert!(seen((960.0, 0.0, 960.0, 1080.0), (0.5, 1.0), (0.0, 1.0)));
        assert!(seen((960.0, 0.0, 960.0, 1080.0), (1.0, 0.0), (1.0, 0.0)));
        assert!(seen(super::mirrored((960.0, 0.0, 960.0, 1080.0), (true, false)), (1.0, 0.0), (-1.0, 0.0)));
    }

    #[test]
    fn the_pointer_is_measured_on_the_canvas_not_the_bars_beside_it() {
        let at = |x, y| super::over_canvas((x, y), (1920, 1080), (1920, 1280), super::pass::Fit::Contain);
        assert_eq!(at(960.0, 640.0), (0.5, 0.5));
        assert_eq!(at(480.0, 100.0), (0.25, 0.0));
        assert_eq!(at(1920.0, 370.0), (1.0, 0.25));
    }

    use super::{Presentation, fit_scale, framing, frame_interval, render_resolution, scaled_resolution, screen_fit};
    use crate::render::pass::Fit;
    use crate::scene::compose::Framing;

    #[test]
    fn a_4k_canvas_on_a_1080p_display_renders_at_the_display() {
        let scale = fit_scale((3840, 2160), (1920, 1080));
        assert!((scale - 0.5).abs() < 1e-6, "{scale}");
        let resolution = scaled_resolution((3840, 2160), scale).expect("a reduction");
        assert_eq!((resolution.width, resolution.height), (1920, 1080));
    }

    /// `scene_example5`'s canvas is 5824x3264, which is wider than 16:9: fitting
    /// it by width alone would push it off the bottom of the display.
    #[test]
    fn a_canvas_that_is_not_the_display_aspect_fits_by_its_tighter_side() {
        let scale = fit_scale((5824, 3264), (1920, 1080));
        assert!((scale - 1920.0 / 5824.0).abs() < 1e-6, "{scale}");
        let resolution = scaled_resolution((5824, 3264), scale).expect("a reduction");
        assert_eq!(resolution.width, 1920);
        assert!(resolution.height <= 1080, "{resolution}");
    }

    /// The two modes size their target from different things entirely: the
    /// window from the canvas (fitted into the display), the background from
    /// the display itself. On the 3420x2214 screen §14.4 was measured on, that
    /// is 3420x1924 against 3420x2214 — the background renders fewer pixels
    /// than the 3840x2160 canvas *and* shows them 1:1, because `Framing::Cover`
    /// throws the off-screen part away instead of rendering it (§14.6).
    #[test]
    fn a_background_renders_the_screen_and_a_window_renders_the_canvas() {
        let screen = Some((3420, 2214));
        let canvas = (3840, 2160);

        let background = render_resolution(canvas, screen, Presentation::Background, None).expect("a target");
        assert_eq!((background.width, background.height), (3420, 2214), "the screen, exactly");
        assert!(background.width * background.height < canvas.0 * canvas.1, "fewer pixels than the canvas");

        let window = render_resolution(canvas, screen, Presentation::Window, None).expect("a target");
        assert_eq!(window.width, 3420, "the canvas fitted by its tighter side");
        assert!(window.height < 2214, "which leaves the bar the window is allowed to have");
    }

    /// An explicit scale gives up the crop — it is a fraction of the authored
    /// canvas in both modes, because §4.22's method depends on that meaning.
    #[test]
    fn an_explicit_scale_is_a_fraction_of_the_canvas_in_either_mode() {
        let screen = Some((3420, 2214));
        for mode in [Presentation::Background, Presentation::Window] {
            let target = render_resolution((3840, 2160), screen, mode, Some(0.5)).expect("a target");
            assert_eq!((target.width, target.height), (1920, 1080));
        }
    }

    #[test]
    fn only_the_background_crops() {
        assert!(framing(Presentation::Window) == Framing::Whole);
        assert!(framing(Presentation::Background) == Framing::Cover);
    }

    /// `--fps 0` is the documented way to ask for no cap, and must not be
    /// confused with "no `--fps` given", which takes the display's rate.
    #[test]
    fn an_explicit_zero_fps_means_uncapped() {
        assert!(frame_interval(Some(0.0), None).is_none());
        assert!(frame_interval(Some(-1.0), None).is_none());
    }

    #[test]
    fn an_explicit_rate_is_its_own_reciprocal() {
        let gap = frame_interval(Some(30.0), None).expect("a cap");
        assert!((gap.as_secs_f32() - 1.0 / 30.0).abs() < 1e-6, "{gap:?}");
    }

    /// With no flag and no monitor to ask, there is nothing to derive a cap
    /// from — the loop must draw rather than stall on a zero-length interval.
    #[test]
    fn no_flag_and_no_monitor_leaves_the_rate_uncapped() {
        assert!(frame_interval(None, None).is_none());
    }

    #[test]
    fn only_the_background_covers() {
        assert!(screen_fit(Presentation::Window) == Fit::Contain);
        assert!(screen_fit(Presentation::Background) == Fit::Cover);
    }

    #[test]
    fn a_canvas_the_display_can_already_show_is_left_alone() {
        assert!(scaled_resolution((1920, 1080), fit_scale((1920, 1080), (3840, 2160))).is_none());
        assert!(scaled_resolution((1920, 1080), fit_scale((1920, 1080), (1920, 1080))).is_none());
    }

    #[test]
    fn a_scale_that_is_not_a_reduction_is_refused_rather_than_upscaled() {
        for scale in [1.0, 2.0, 0.0, -0.5, f32::NAN] {
            assert!(scaled_resolution((3840, 2160), scale).is_none(), "{scale}");
        }
    }

    /// Rounding must not produce a zero-sided target for a scale small enough
    /// to take a side below half a pixel.
    #[test]
    fn a_tiny_scale_still_leaves_at_least_one_pixel_a_side() {
        let resolution = scaled_resolution((3840, 2160), 0.0001).expect("a reduction");
        assert_eq!((resolution.width, resolution.height), (1, 1));
    }
}
