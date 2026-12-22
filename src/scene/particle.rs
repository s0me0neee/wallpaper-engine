//! CPU particle systems.
//!
//! A WE particle object names a JSON *preset* (`particles/presets/*.json`):
//! an emitter, a list of initializers that roll each particle's birth state,
//! a list of operators that evolve it, a renderer, and optional child systems.
//! This module parses that, simulates it as a pure function of `time`, and
//! rasterizes the result into one RGBA layer the scene compositor drops in at
//! the object's z-order. Presets use a `genericparticle` material, but not all
//! of them additively — twenty of the corpus's fifty-one are `translucent`, and
//! each preset draws its own particles with its own blend.
//!
//! Determinism without frame-to-frame state: each particle's whole trajectory
//! is re-integrated from its birth on every call, and its random rolls come
//! from a PCG stream seeded off its global emission index. The sprite texture
//! (`particle/halo*`) ships with the engine, not the package, so it is
//! synthesized as a soft radial gradient.
//!
//! Exact fidelity to WE's own simulation is not recoverable — the drag law,
//! turbulence basis and several magic constants are undocumented — so the
//! tuning here aims for a plausible match in motion and density, with every
//! operator/initializer type in these presets contributing.

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bounded particle counts, ages and pixel coordinates; see module docs"
)]

use super::model::{self, InstanceOverride, Material};
use crate::pkg::Archive;
use anyhow::{Context, Result};
use glam::{Mat2, Mat3, Mat4, Vec2, Vec3};
use image::RgbaImage;
use noise::{NoiseFn, Perlin};
use rayon::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64Mcg;
use serde::Deserialize;
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::Path;
use super::sprite;
use tiny_skia::{
    BlendMode, FilterQuality, Paint, Pattern, Pixmap, PremultipliedColorU8, Rect, SpreadMode, Transform,
};

/// Resolve an initializer's optional bounds: an absent `max` is fixed at `min`,
/// and an absent `min` is the initializer's own neutral value.
/// Alpha's bounds, which unlike a size or a lifetime have a natural range.
///
/// An absent `min` is 0 and an absent `max` is 1 — the whole range — because
/// the corpus only makes sense read that way. Three presets write `{"max": 1}`
/// and one writes `{"max": 0.3}`; treating the absent `min` as 1.0 would make
/// the first a no-op and the second an inverted range, and `alpharandom` is
/// not something a scene serializes to do nothing. `{"min": 0.8}` still pins
/// both ends, which is the same "absent max is fixed at min" rule as
/// everywhere else.
fn alpha_bounds(min: Option<f32>, max: Option<f32>) -> (f32, f32) {
    (min.unwrap_or(0.0), max.or(min).unwrap_or(1.0))
}

fn bounds<T: Copy>(min: Option<T>, max: Option<T>, neutral: T) -> (T, T) {
    let low = min.unwrap_or(neutral);
    (low, max.or(min).unwrap_or(neutral))
}

/// Simulation step rate for trajectory integration.
const SIM_HZ: f32 = 60.0;
/// Default cap on integration steps for one particle: enough that a particle
/// living the full `MAX_STEPS / SIM_HZ` seconds still integrates at the true
/// 60 Hz step. The still exporter keeps this; the live simulator lowers it via
/// `Placement::max_sim_steps` so an old firefly does not cost 1000+ steps a
/// frame (once the cap bites, the step count is fixed and the path stays
/// frame-to-frame stable, just coarser).
const MAX_STEPS: u32 = 18_000;
/// Recursion cap for child systems: WE's own `rain_screen_4k` nests two levels.
const MAX_DEPTH: u32 = 3;
/// What a preset's `size` has to be divided by to land on screen, beyond the
/// object's own scale and the scene's pixels-per-unit: a quad is half its
/// `size` across.
///
/// Read off native captures (plan.md §4.20, §4.38). 3689822347's bokeh is
/// authored 512 to 1025 across a disc that fills 62% of its sprite, so 2 draws
/// discs of 80 to 160 px at 1080p; Wallpaper Engine's run from about 90 to 140,
/// where the 3.22 this used to be could reach only 99. 3749558337's rain
/// disturbs 3.1% of the picture there, 3.2% here at 2 and 2.1% at 2.5.
///
/// The 3.22 was the smallest value at which none of WE's own preset showcases
/// overflows its frame, but a fog bank wider than its frame is just fog.
const SIZE_DIVISOR: f32 = 2.0;

// ---------------------------------------------------------------------------
// Preset schema
// ---------------------------------------------------------------------------

/// A `REFRACT` material's own values.
#[derive(Debug)]
struct Refraction {
    /// `None` without a normal map, where the particle tints what is straight behind it.
    normal: Option<sprite::NormalMap>,
    amount: f32,
}

#[derive(Debug, Deserialize)]
pub struct Preset {
    #[serde(default)]
    emitter: Vec<Emitter>,
    #[serde(default)]
    initializer: Vec<Initializer>,
    #[serde(default)]
    operator: Vec<Operator>,
    #[serde(default)]
    renderer: Vec<Renderer>,
    #[serde(default)]
    children: Option<Vec<Child>>,
    /// The system's own control points, which an instance can override.
    #[serde(default)]
    controlpoint: Vec<ControlPoint>,
    #[serde(default)]
    material: String,
    /// Bit 2 (4) draws the system in perspective, as 88 of the library's 502 presets ask.
    #[serde(default)]
    flags: u32,
    #[serde(default = "one")]
    maxcount: f32,
    /// How long the system has already been running when the scene opens. Read as a delay, it left 3490034653's sky
    /// without snow for 15 s; WE shows a system's particles, spread through their lives, from the first frame.
    #[serde(default)]
    starttime: f32,
    /// Blend the preset's own material asks for, resolved at collect time.
    ///
    /// Not every system is additive, and drawing a `translucent` one as if it
    /// were is what turns `scene_example6`'s rain into saturated white blobs:
    /// summing overlapping drops clips to white instead of letting the nearest
    /// one cover the rest. Twenty of the corpus's fifty-one particle materials
    /// are `translucent`.
    #[serde(skip, default = "additive")]
    blend: model::Blend,
    /// How fast the sprite sheet cycles, relative to the frame times the
    /// texture itself declares. Explicitly `null` in ten corpus presets, so
    /// this cannot be a plain `f32` with a serde default.
    #[serde(default)]
    sequencemultiplier: Option<f32>,
    /// `"randomframe"` freezes each particle on a cell of its own; anything
    /// else (including the corpus's explicit `null`) cycles with age.
    #[serde(default)]
    animationmode: Option<String>,
    /// The sprite each of this preset's particles is drawn with, resolved at
    /// collect time from the material's first texture slot.
    #[serde(skip)]
    sprite: Option<sprite::Sprite>,
    /// Set when the material refracts the frame behind each particle.
    #[serde(skip)]
    refraction: Option<Refraction>,
    /// `g_Overbright`, which scales the colour and not the alpha.
    #[serde(skip, default = "one")]
    overbright: f32,
}

fn additive() -> model::Blend {
    model::Blend::Add
}

#[derive(Debug, Deserialize)]
struct Child {
    name: String,
    /// What starts it: nothing (it runs beside its parent system), or each of the parent's particles by being alive
    /// (`eventfollow`), being born (`eventspawn`) or dying (`eventdeath`).
    #[serde(default)]
    r#type: Option<String>,
    /// Where it sits in its parent's space. 3307673833's magic circle nests the same swirl twice, once at 0.55.
    #[serde(default)]
    origin: Option<model::Vec3>,
    #[serde(default)]
    scale: Option<model::Vec3>,
    #[serde(default)]
    angles: Option<model::Vec3>,
    /// How often its event starts it.
    #[serde(default)]
    probability: Option<f32>,
}

impl Child {
    /// Its placement when it starts at `at`, a point of its parent system's space.
    fn place(&self, parent: &Placement, at: Vec3) -> Placement {
        let own = Turn::new(self.angles.unwrap_or_default(), self.scale.unwrap_or(model::Vec3::splat(1.0)));
        let origin = parent.world(at + self.origin.map_or(Vec3::ZERO, xyz));
        Placement {
            origin_px: origin.truncate(),
            depth: origin.z / parent.px_per_unit.max(1e-6),
            turn: Turn { space: parent.turn.space * own.space, facing: parent.turn.facing * own.facing },
            ..parent.clone()
        }
    }
}

/// A named point the operators can steer particles toward.
///
/// `offset` is local to the system. `flags` bit 0 links the point to the
/// cursor and bit 1 makes the offset a scene coordinate instead; every point
/// in the corpus has `flags: 0`, so neither is implemented — a set flag is
/// reported through `unsupported` rather than guessed at.
#[derive(Debug, Deserialize)]
struct ControlPoint {
    #[serde(default)]
    id: usize,
    #[serde(default)]
    offset: model::Vec3,
    #[serde(default)]
    flags: i64,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
/// `audioprocessingmode` ties an emitter's rate, or an operator's strength, to what the machine is playing. We play
/// every scene as if in silence, where such an element does nothing: 3450697231's red `reactive Stars` are not there
/// in a muted capture.
enum Emitter {
    /// `directions` scales the random unit direction per axis, so the emission
    /// sphere becomes an ellipse: twenty-five of the corpus's thirty-five
    /// sphere emitters set it, and `"1 0.2 0"` is a flat horizontal band that
    /// comes out as a circle if it is ignored.
    SphereRandom {
        #[serde(default)]
        origin: model::Vec3,
        #[serde(default)]
        distancemin: model::Vec3,
        #[serde(default = "vec3_one")]
        distancemax: model::Vec3,
        #[serde(default = "in_plane")]
        directions: model::Vec3,
        /// Per axis, which side of the origin to stay on: `0 0 1` puts the snow between the canvas and the viewer. Only 1
        /// and -1 say a side: 2994243715's rain asks for `10 10 10` and in its preview falls on every side, half as
        /// thick as when kept to one (3.1 % of the picture lit by more than 4 levels, ours 3.1 % and before that 7.7 %).
        #[serde(default)]
        sign: model::Vec3,
        /// How fast a particle leaves the middle, any way as likely as any other: `directions` shapes the sphere and not
        /// this. 3749558337's drops, from one of `0.2 1 0`, fan out to either side.
        #[serde(default)]
        speedmin: f32,
        #[serde(default)]
        speedmax: f32,
        #[serde(default = "emitter_rate")]
        rate: f32,
        #[serde(default)]
        instantaneous: f32,
        #[serde(default)]
        audioprocessingmode: u32,
    },
    BoxRandom {
        #[serde(default)]
        origin: model::Vec3,
        #[serde(default = "box_extent")]
        distancemax: model::Vec3,
        #[serde(default = "vec3_one")]
        directions: model::Vec3,
        #[serde(default = "emitter_rate")]
        rate: f32,
        #[serde(default)]
        instantaneous: f32,
        #[serde(default)]
        audioprocessingmode: u32,
    },
    #[serde(other)]
    Unknown,
}

/// A box emitter's `distancemax` when it names none. No preset of the library's 174 writes 256 out, and at 256 the shooting
/// stars of 3497595750 come down all over its sky, as in its preview; 2911866381's all fell down one line at 1.
fn box_extent() -> model::Vec3 {
    model::Vec3::splat(256.0)
}

/// A sphere emitter naming no `directions` fills a disc.
fn in_plane() -> model::Vec3 {
    model::Vec3 { x: 1.0, y: 1.0, z: 0.0 }
}

impl Emitter {
    /// Whether it waits for sound, which never comes.
    fn is_silent(&self) -> bool {
        match self {
            Emitter::SphereRandom { audioprocessingmode, .. } | Emitter::BoxRandom { audioprocessingmode, .. } => {
                *audioprocessingmode != 0
            }
            Emitter::Unknown => false,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
/// Every `*random` initializer's bounds are optional, because Wallpaper Engine
/// omits a field that still holds its default. Eight presets across
/// `scene_example3` and `scene_example4` write `colorrandom` as bare
/// `min: "255 255 255"` (`shootingstarglow` writes both halves of that same
/// white), and `scene_example8`'s `wet_snow1` writes `alpharandom` with neither
/// bound at all. An absent `max` means "fixed at `min`"; an absent `min` means
/// the neutral value for what it initialises — 1.0 for a lifetime, size or
/// alpha, white for a colour, still for a velocity. Reading either as zero
/// turns the particles black, or invisible, or dead on arrival.
enum Initializer {
    LifeTimeRandom {
        #[serde(default)]
        min: Option<f32>,
        #[serde(default)]
        max: Option<f32>,
        #[serde(default = "one")]
        exponent: f32,
    },
    SizeRandom {
        #[serde(default)]
        min: Option<f32>,
        #[serde(default)]
        max: Option<f32>,
        #[serde(default = "one")]
        exponent: f32,
    },
    AlphaRandom {
        #[serde(default)]
        min: Option<f32>,
        #[serde(default)]
        max: Option<f32>,
        #[serde(default = "one")]
        exponent: f32,
    },
    ColorRandom {
        #[serde(default)]
        min: Option<model::Vec3>,
        #[serde(default)]
        max: Option<model::Vec3>,
    },
    VelocityRandom {
        #[serde(default)]
        min: Option<model::Vec3>,
        #[serde(default)]
        max: Option<model::Vec3>,
    },
    /// A launch in a cone about straight up: `scale` 1 opens it to the horizontal on every side, and `offset` turns
    /// the whole of it, in radians. The stock embers (`0.1`, `-0.5`) climb at a slant and the stock leaves (`0.5`,
    /// `3`) come down.
    TurbulentVelocityRandom {
        #[serde(default = "one")]
        scale: f32,
        #[serde(default)]
        offset: f32,
        #[serde(default = "launch_min")]
        speedmin: f32,
        #[serde(default = "launch_max")]
        speedmax: f32,
        #[serde(default)]
        audioprocessingmode: u32,
    },
    /// Initial roll about z, in radians.
    ///
    /// A bare `rotationrandom` — no `min`, no `max` — is eleven of the corpus's
    /// sixteen, and it is also exactly what Wallpaper Engine's own element
    /// preview scene for `rotationrandom` contains. A preview whose whole
    /// purpose is to show the element working cannot be a no-op, so the absent
    /// bounds are a full random turn, not the neutral zero every other
    /// initializer defaults to. One corpus preset writes that turn out in full
    /// (`min: "1 0 0"`, `max: "1 0 6.283"`).
    RotationRandom {
        #[serde(default)]
        min: Option<model::Vec3>,
        #[serde(default)]
        max: Option<model::Vec3>,
    },
    /// Initial spin about z, in radians per second. Bare in WE's own preview
    /// too, where it drives a bare `angularmovement`; the corpus writes
    /// `-1 .. 1` twice, which is the gentle spin such a default has to be.
    AngularVelocityRandom {
        #[serde(default)]
        min: Option<model::Vec3>,
        #[serde(default)]
        max: Option<model::Vec3>,
    },
    #[serde(other)]
    Unknown,
}

/// A bare `rotationrandom` spans a whole turn.
const FULL_TURN: (f32, f32) = (0.0, TAU);

/// A bare `angularvelocityrandom` spans ±1 rad/s.
const DEFAULT_SPIN: (f32, f32) = (-1.0, 1.0);

/// An angular initializer's draw about each axis, z first.
///
/// Both bounds absent means `default` about z — the one place the neutral-value rule
/// does not hold, because Wallpaper Engine's own element previews write these
/// two initializers bare and a preview cannot be a no-op. A named `min` alone
/// still pins both ends, and a named `max` alone still starts from zero.
fn angles_between(rng: &mut Pcg64Mcg, min: Option<model::Vec3>, max: Option<model::Vec3>, default: (f32, f32)) -> Vec3 {
    let (low, high) = match (min, max) {
        (None, None) => (Vec3::Z * default.0, Vec3::Z * default.1),
        (min, max) => (min.map_or(Vec3::ZERO, xyz), max.or(min).map_or(Vec3::ZERO, xyz)),
    };
    let z = rrange(rng, low.z, high.z);
    let mut tilt = |low: f32, high: f32| if low == 0.0 && high == 0.0 { 0.0 } else { rrange(rng, low, high) };
    Vec3::new(tilt(low.x, high.x), tilt(low.y, high.y), z)
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
enum Operator {
    Movement {
        #[serde(default)]
        gravity: model::Vec3,
        #[serde(default)]
        drag: f32,
    },
    /// Both times are fractions of the particle's life: it fades in until the first and out from the second to its
    /// death. None of the library's 457 goes past 1, and 3307673833's glyph (`0.1`, `0.1`, two seconds) flares for
    /// 0.2 s in WE and wanes for the other 1.8.
    AlphaFade {
        #[serde(default = "half")]
        fadeintime: f32,
        #[serde(default = "half")]
        fadeouttime: f32,
    },
    OscillateAlpha {
        #[serde(default)]
        frequencymin: f32,
        #[serde(default = "one")]
        frequencymax: f32,
        #[serde(default)]
        scalemin: f32,
        #[serde(default = "one")]
        scalemax: f32,
    },
    OscillatePosition {
        #[serde(default)]
        frequencymin: f32,
        #[serde(default = "one")]
        frequencymax: f32,
        #[serde(default)]
        scalemin: f32,
        #[serde(default = "one")]
        scalemax: f32,
        /// Which axes the wobble is allowed on, as per-axis weights. Five
        /// corpus presets flatten it — `"1 0.5 0"` is a mostly-horizontal
        /// drift, and applying it isotropically instead makes fog bob.
        #[serde(default = "vec3_one")]
        mask: model::Vec3,
        #[serde(default)]
        phasemin: f32,
        #[serde(default = "one")]
        phasemax: f32,
    },
    OscillateSize {
        #[serde(default)]
        frequencymin: f32,
        #[serde(default = "one")]
        frequencymax: f32,
        #[serde(default = "one")]
        scalemin: f32,
        #[serde(default = "one")]
        scalemax: f32,
    },
    /// A push of `speed` units/s² in the direction a flow field has where the particle is. `phase` sets particles
    /// apart in the field, `timescale` scrolls it.
    Turbulence {
        #[serde(default = "vec3_one")]
        mask: model::Vec3,
        #[serde(default = "flow_scale")]
        scale: f32,
        #[serde(default = "flow_speed_min")]
        speedmin: f32,
        #[serde(default = "flow_speed_max")]
        speedmax: f32,
        #[serde(default)]
        phasemin: f32,
        #[serde(default)]
        phasemax: f32,
        #[serde(default = "flow_timescale")]
        timescale: f32,
        #[serde(default)]
        audioprocessingmode: u32,
    },
    ControlPointAttract {
        /// Which control point to pull toward. Every one of the corpus's seven
        /// control-point operators names a point other than 0, so defaulting
        /// this to "the system origin" pins the particles where they spawned.
        #[serde(default)]
        controlpoint: usize,
        #[serde(default)]
        origin: model::Vec3,
        #[serde(default)]
        scale: f32,
        #[serde(default = "one")]
        threshold: f32,
    },
    SizeChange {
        #[serde(default)]
        starttime: f32,
        #[serde(default = "one")]
        endtime: f32,
        #[serde(default = "one")]
        startvalue: f32,
        #[serde(default)]
        endvalue: f32,
    },
    /// `sizechange`'s shape applied to alpha. WE's own preview writes
    /// `startvalue: 0, endvalue: 1` — a fade *in* — so neither end is fixed and
    /// both have to be read.
    AlphaChange {
        #[serde(default)]
        starttime: f32,
        #[serde(default = "one")]
        endtime: f32,
        #[serde(default = "one")]
        startvalue: f32,
        #[serde(default)]
        endvalue: f32,
    },
    /// The same ramp on colour. Unlike `colorrandom`, whose bounds are 0..255,
    /// these are 0..1 floats — the corpus writes `"1 0.835 0.573"` and WE's
    /// preview `"1 0 0"`. An absent end is white, so naming only one end ramps
    /// from or to the untinted particle.
    ColorChange {
        #[serde(default)]
        starttime: f32,
        #[serde(default = "one")]
        endtime: f32,
        #[serde(default = "vec3_one")]
        startvalue: model::Vec3,
        #[serde(default = "vec3_one")]
        endvalue: model::Vec3,
    },
    /// Spin about the system origin: tangential speed interpolated from
    /// `speedinner` at `distanceinner` to `speedouter` at `distanceouter`.
    Vortex {
        #[serde(default)]
        distanceinner: f32,
        #[serde(default = "one")]
        distanceouter: f32,
        #[serde(default)]
        speedinner: f32,
        #[serde(default)]
        speedouter: f32,
        #[serde(default)]
        audioprocessingmode: u32,
    },
    /// Angular acceleration about z, in radians per second squared.
    AngularMovement {
        #[serde(default)]
        force: model::Vec3,
        #[serde(default)]
        drag: f32,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
enum Renderer {
    Sprite,
    /// The sprite turned along the particle's velocity and stretched by its speed times `length`, held between
    /// `minlength` and `maxlength` (`ComputeParticleTrailTangents`).
    SpriteTrail {
        #[serde(default = "default_trail_length")]
        length: f32,
        #[serde(default = "default_trail_max")]
        maxlength: f32,
        #[serde(default)]
        minlength: f32,
    },
    /// A trail through the particle's own recent path rather than straight back
    /// along its velocity, so a curving particle leaves a curve. `length` is in
    /// seconds of history.
    RopeTrail {
        #[serde(default = "one")]
        length: f32,
        #[serde(default = "default_segments")]
        segments: u32,
    },
    /// One ribbon through all the system's particles, from each to the next: a mouse trail, a spark's bolt.
    Rope,
    #[serde(other)]
    Unknown,
}

fn default_segments() -> u32 {
    16
}

fn default_trail_length() -> f32 {
    0.05
}

fn default_trail_max() -> f32 {
    10.0
}

// What the two turbulences do with a value left out. 3778592720's embers name no launch speed and no flow scale, and
// climb as high and as many as in its capture with these; the flow's speeds and timescale are assumed.
fn launch_min() -> f32 {
    100.0
}

fn launch_max() -> f32 {
    250.0
}

fn flow_scale() -> f32 {
    0.01
}

fn flow_speed_min() -> f32 {
    500.0
}

fn flow_speed_max() -> f32 {
    1000.0
}

fn flow_timescale() -> f32 {
    20.0
}

/// What an emitter that names no rate emits in a second. Of WE's own presets `dust_motes_0` and `ember_small` name
/// none: at 1 a second 3438699689's sky had a third of the dust its capture shows, and from 10 up the system is full
/// and has all of it.
fn emitter_rate() -> f32 {
    10.0
}

fn half() -> f32 {
    0.5
}

fn one() -> f32 {
    1.0
}

fn vec3_one() -> model::Vec3 {
    model::Vec3::splat(1.0)
}

fn xy(v: model::Vec3) -> Vec2 {
    Vec2::new(v.x, v.y)
}

fn xyz(v: model::Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// How an object or a child system turns and scales what is inside it, y up and z towards the viewer.
#[derive(Debug, Clone, Copy)]
pub struct Turn {
    /// Of the particles' places, about all three axes. 3849031099 tilts its snow two thirds of the way to edge-on.
    space: Mat3,
    /// Of the sprites themselves, which face the viewer whichever way the system is tilted.
    facing: Mat2,
}

impl Turn {
    /// Tilted about x, then y, then rolled about z, in radians: the other order leans 3849031099's rain the other way
    /// from its author's preview.
    pub fn new(angles: model::Vec3, scale: model::Vec3) -> Self {
        let turned = Mat3::from_rotation_z(angles.z) * Mat3::from_rotation_y(angles.y) * Mat3::from_rotation_x(angles.x);
        Turn {
            space: turned * Mat3::from_diagonal(xyz(scale)),
            facing: Mat2::from_angle(angles.z) * Mat2::from_diagonal(xy(scale)),
        }
    }
}

// ---------------------------------------------------------------------------
// Placement: how a system's local sim units land on the output canvas
// ---------------------------------------------------------------------------

/// Everything from the scene object needed to put a particle on screen.
#[derive(Clone)]
pub struct Placement {
    /// The object's `origin`, already in output pixels (scene Y flipped).
    pub origin_px: Vec2,
    /// The object's `origin.z`, in scene units towards the viewer.
    pub depth: f32,
    /// The object's `angles` and `scale`, applied to the system's local space — so the emitter box turns and gravity
    /// leans with it.
    ///
    /// A particle layer rasterizes to the whole canvas, so rolling its quad in the compositor would swing the entire
    /// field about the canvas centre instead of about the emitter. It has to happen here. Thirty-one of
    /// `scene_example8`'s systems carry a roll, including two smoke banks at roughly ±90 degrees.
    pub turn: Turn,
    /// How far in front of the canvas the camera of a perspective system stands, in scene units.
    pub eye: f32,
    /// Whether the system placed is drawn in perspective (`Preset::flags`): each preset's own say, not its object's.
    pub perspective: bool,
    /// The scene itself is seen in perspective, through a camera of its own (`stand`), and so is all that is in it.
    pub spatial: bool,
    /// Output pixels per scene unit.
    pub px_per_unit: f32,
    pub canvas_px: (u32, u32),
    /// `color * brightness` from the object.
    pub tint: Vec3,
    /// The object's `alpha`.
    pub alpha: f32,
    pub overrides: InstanceOverride,
    /// The object's own, so that two layers of one preset differ: 3749558337 lays its splashes twice.
    pub seed: u64,
    /// Per-particle integration-step ceiling. `MAX_STEPS` for an exact still;
    /// the live simulator sets it lower to bound the per-frame cost.
    pub max_sim_steps: u32,
}

/// The exact-integration step ceiling (`MAX_STEPS`), for the still exporter.
pub const EXACT_SIM_STEPS: u32 = MAX_STEPS;

/// Where something in a system's space is seen.
#[derive(Clone, Copy)]
struct Seen {
    /// In output pixels.
    at: Vec2,
    /// How much larger than on the canvas's own plane.
    larger: f32,
    /// How far `at` slides per pixel the thing comes nearer.
    slide: Vec2,
    /// How much of it is left this close to the camera.
    fade: f32,
}

impl Placement {
    /// Stand the system in a scene seen through a perspective camera: `seen` takes the system's space to the camera's,
    /// and `half_view` is the tangent of half its vertical field of view. The camera is one unit in front of the plane
    /// on which a unit is `px_per_unit`, which makes this the perspective `see` already has.
    pub fn stand(&mut self, seen: Mat4, half_view: f32) {
        #[expect(clippy::cast_precision_loss, reason = "a canvas is a few thousand pixels a side")]
        let middle = Vec2::new(self.canvas_px.0 as f32, self.canvas_px.1 as f32) / 2.0;
        let at = seen.w_axis;
        self.spatial = true;
        self.eye = 1.0;
        self.px_per_unit = middle.y / half_view;
        self.origin_px = middle + Vec2::new(at.x, -at.y) * self.px_per_unit;
        self.depth = at.z + 1.0;
        self.turn = Turn {
            space: Mat3::from_mat4(seen),
            facing: Mat2::from_diagonal(Vec2::new(seen.x_axis.length(), seen.y_axis.length())),
        };
    }

    /// A point of the system's space (y up) in output pixels: image rows run down, z runs towards the viewer.
    fn world(&self, local: Vec3) -> Vec3 {
        self.origin_px.extend(self.depth * self.px_per_unit) + self.world_vector(local)
    }

    /// The same for a direction or an extent.
    fn world_vector(&self, local: Vec3) -> Vec3 {
        self.turn.space * local * Vec3::new(self.px_per_unit, -self.px_per_unit, self.px_per_unit)
    }

    /// Where a point of the system's space is seen, or `None` behind a perspective system's camera, which looks at the
    /// middle of the canvas. Tracked over ten seconds, 3448877775's flakes sway 24 to 138 units for a `scale` of 20 to
    /// 35, and the wide ones are the large, quick ones: they are nearer.
    fn see(&self, local: Vec3) -> Option<Seen> {
        let world = self.world(local);
        if !self.perspective {
            return Some(Seen { at: world.truncate(), larger: 1.0, slide: Vec2::ZERO, fade: 1.0 });
        }
        let eye = self.eye * self.px_per_unit;
        let left = eye - world.z;
        if left < eye * NEAREST {
            return None;
        }
        #[expect(clippy::cast_precision_loss, reason = "a canvas is a few thousand pixels a side")]
        let middle = Vec2::new(self.canvas_px.0 as f32, self.canvas_px.1 as f32) / 2.0;
        let off = (world.truncate() - middle) * (eye / left);
        // A scene laid out in space is a few units across, and `NEAR_FADE` was read off one of a few thousand.
        let fade = if self.spatial { 1.0 } else { (left / (NEAR_FADE * self.px_per_unit)).min(1.0) };
        Some(Seen { at: middle + off, larger: eye / left, slide: off / left, fade: fade * fade * (3.0 - 2.0 * fade) })
    }

    /// From a point of the system's space to the viewer, in that space.
    fn towards_viewer(&self, local: Vec3) -> Vec3 {
        if self.turn.space.determinant().abs() < 1e-9 {
            return Vec3::Z;
        }
        let there = if self.perspective {
            #[expect(clippy::cast_precision_loss, reason = "a canvas is a few thousand pixels a side")]
            let middle = Vec2::new(self.canvas_px.0 as f32, self.canvas_px.1 as f32) / 2.0;
            let off = middle.extend(self.eye * self.px_per_unit) - self.world(local);
            Vec3::new(off.x, -off.y, off.z)
        } else {
            Vec3::Z
        };
        self.turn.space.inverse() * there
    }

    /// Where the two ends of a streak about `middle`, which is itself in view, are seen: one that has passed the camera
    /// is cut off in front of it.
    fn see_ends(&self, middle: Vec3, half: Vec3) -> (Vec2, Vec2) {
        let end = |half: Vec3| {
            let (mut inside, mut outside) = (0.0, 1.0);
            if let Some(seen) = self.see(middle + half) {
                return seen.at;
            }
            for _ in 0..12 {
                let part = f32::midpoint(inside, outside);
                if self.see(middle + half * part).is_some() { inside = part } else { outside = part }
            }
            self.see(middle + half * inside).map_or(Vec2::ZERO, |seen| seen.at)
        };
        (end(half), end(-half))
    }

    /// How an extent of the system's space looks on something `seen`.
    fn see_vector(&self, seen: Seen, local: Vec3) -> Vec2 {
        let world = self.world_vector(local);
        world.truncate() * seen.larger + seen.slide * world.z
    }

    /// An extent of a sprite facing the viewer.
    fn face_vector(&self, seen: Seen, local: Vec2) -> Vec2 {
        self.turn.facing * local * Vec2::new(1.0, -1.0) * (self.px_per_unit * seen.larger)
    }
}

/// The share of the camera's distance within which nothing is drawn: a sprite there is a hundred times its size.
const NEAREST: f32 = 0.01;

/// How many units from the camera a particle starts to fade. WE's `genericparticle` does fade them by a smoothstep of
/// that distance (`g_ParticleNearFadePlane`), but over a range the program sets: this one is fitted to its captures.
/// 3749558337's rain, stretched 25 times in depth, falls past the camera, and at 100 its nearest ribbons washed the sky
/// out in flashes: a level of 178 swinging by 37, where 500 gives 128 and 4.5 and WE 126 and 5.1. 3448877775's snow is
/// the same at either.
const NEAR_FADE: f32 = 500.0;

// ---------------------------------------------------------------------------
// Per-particle roll: birth state drawn from the seeded PCG stream
// ---------------------------------------------------------------------------

struct Rolled {
    start: Vec3,
    velocity: Vec3,
    lifetime: f32,
    size: f32,
    alpha: f32,
    color: Vec3,
    turb_speed: f32,
    turb_phase: f32,
    /// When it was born, for what follows the scene's clock and not its own.
    birth: f32,
    osc_alpha_freq: f32,
    osc_alpha_phase: f32,
    osc_pos_freq: f32,
    /// Its own on each axis, though the frequency and the reach are one: 39 of 3448877775's flakes, tracked, trace
    /// ellipses of every slant, all twice as wide as they are high under a mask of `1 0.5 0`.
    osc_pos_phase: Vec3,
    osc_pos_amp: f32,
    osc_size_freq: f32,
    osc_size_phase: f32,
    osc_pos_mask: Vec3,
    rotation: Vec3,
    spin: Vec3,
}

fn frand(rng: &mut Pcg64Mcg) -> f32 {
    rng.random_range(0.0..1.0)
}

fn rrange(rng: &mut Pcg64Mcg, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * frand(rng)
}

/// `lo..hi` with the sample biased by `exponent` (WE's non-uniform randoms).
fn rpow(rng: &mut Pcg64Mcg, lo: f32, hi: f32, exponent: f32) -> f32 {
    lo + (hi - lo) * frand(rng).powf(exponent.max(0.01))
}

/// A direction, any as likely as any other; within the canvas's plane when `flat`.
fn rand_unit(rng: &mut Pcg64Mcg, flat: bool) -> Vec3 {
    let away = if flat { 0.0 } else { rrange(rng, -1.0, 1.0) };
    (Vec2::from_angle(frand(rng) * TAU) * (1.0 - away * away).sqrt()).extend(away)
}

/// Where a particle starts, and how fast its emitter launches it.
fn emitter_sample(emitter: &Emitter, rng: &mut Pcg64Mcg) -> (Vec3, Vec3) {
    match emitter {
        Emitter::SphereRandom { origin, distancemin, distancemax, directions, sign, speedmin, speedmax, .. } => {
            // Spread over the area, not evenly by distance: above the balcony of 3448877775 WE's flakes are 1.6 times as
            // thick in the middle as to the sides, where this gives 1.8 and an even distance 2.5.
            let radius = rpow(rng, distancemin.x, distancemax.x, 0.5);
            let way = rand_unit(rng, directions.z == 0.0);
            let sided = |off: f32, sign: f32| if (sign.abs() - 1.0).abs() < 1e-3 { off.abs() * sign } else { off };
            let way = Vec3::new(sided(way.x, sign.x), sided(way.y, sign.y), sided(way.z, sign.z));
            let launch = if *speedmin == 0.0 && *speedmax == 0.0 { 0.0 } else { rrange(rng, *speedmin, *speedmax) };
            (xyz(*origin) + way * xyz(*directions) * radius, way * launch)
        }
        Emitter::BoxRandom { origin, distancemax, directions, .. } => {
            let extent = xyz(*distancemax) * xyz(*directions);
            let mut side = |extent: f32| rrange(rng, -extent, extent);
            (xyz(*origin) + Vec3::new(side(extent.x), side(extent.y), side(extent.z)), Vec3::ZERO)
        }
        Emitter::Unknown => (Vec3::ZERO, Vec3::ZERO),
    }
}

/// Roll a particle's birth state. The draw order is fixed given the preset, so
/// a given global index `n` always yields the same particle.
fn roll(preset: &Preset, emitter: &Emitter, mut rng: Pcg64Mcg) -> Rolled {
    let (start, velocity) = emitter_sample(emitter, &mut rng);

    let mut r = Rolled {
        start,
        velocity,
        lifetime: 3.0,
        size: 32.0,
        alpha: 1.0,
        color: Vec3::ONE,
        turb_speed: 0.0,
        turb_phase: 0.0,
        birth: 0.0,
        osc_alpha_freq: 0.0,
        osc_alpha_phase: 0.0,
        osc_pos_freq: 0.0,
        osc_pos_phase: Vec3::ZERO,
        osc_pos_amp: 0.0,
        osc_size_freq: 0.0,
        osc_size_phase: 0.0,
        osc_pos_mask: Vec3::ONE,
        rotation: Vec3::ZERO,
        spin: Vec3::ZERO,
    };

    for init in &preset.initializer {
        match init {
            Initializer::LifeTimeRandom { min, max, exponent } => {
                let (low, high) = bounds(*min, *max, 1.0);
                r.lifetime = rpow(&mut rng, low, high, *exponent).max(0.01);
            }
            Initializer::SizeRandom { min, max, exponent } => {
                let (low, high) = bounds(*min, *max, 1.0);
                r.size = rpow(&mut rng, low, high, *exponent).max(0.0);
            }
            Initializer::AlphaRandom { min, max, exponent } => {
                let (low, high) = alpha_bounds(*min, *max);
                r.alpha = rpow(&mut rng, low, high, *exponent).clamp(0.0, 1.0);
            }
            Initializer::ColorRandom { min, max } => {
                // Somewhere between the two colours, not each channel on its own: snow from white to grey is never
                // green (3448877775, 3849031099).
                let (min, max) = bounds(*min, *max, model::Vec3::splat(255.0));
                r.color = xyz(min).lerp(xyz(max), frand(&mut rng)) / 255.0;
            }
            Initializer::VelocityRandom { min, max } => {
                let (min, max) = bounds(*min, *max, model::Vec3::default());
                r.velocity += Vec3::new(
                    rrange(&mut rng, min.x, max.x),
                    rrange(&mut rng, min.y, max.y),
                    rrange(&mut rng, min.z, max.z),
                );
            }
            Initializer::TurbulentVelocityRandom { scale, offset, speedmin, speedmax, audioprocessingmode: 0 } => {
                // Off straight up by `lean`, towards any side.
                let lean = frand(&mut rng) * scale * FRAC_PI_2;
                let side = Vec2::from_angle(frand(&mut rng) * TAU) * lean.sin();
                let launch = Vec3::new(side.x, lean.cos(), side.y) * rrange(&mut rng, *speedmin, *speedmax);
                r.velocity += Mat3::from_rotation_z(*offset) * launch;
            }
            Initializer::RotationRandom { min, max } => {
                r.rotation = angles_between(&mut rng, *min, *max, FULL_TURN);
            }
            Initializer::AngularVelocityRandom { min, max } => {
                r.spin = angles_between(&mut rng, *min, *max, DEFAULT_SPIN);
            }
            Initializer::TurbulentVelocityRandom { .. } | Initializer::Unknown => {}
        }
    }

    for op in &preset.operator {
        match op {
            Operator::Turbulence { speedmin, speedmax, phasemin, phasemax, .. } => {
                r.turb_speed = rrange(&mut rng, *speedmin, *speedmax);
                r.turb_phase = rrange(&mut rng, *phasemin, phasemax.max(*phasemin));
            }
            Operator::OscillateAlpha { frequencymin, frequencymax, .. } => {
                r.osc_alpha_freq = rrange(&mut rng, *frequencymin, frequencymax.max(*frequencymin));
                r.osc_alpha_phase = frand(&mut rng) * TAU;
            }
            Operator::OscillatePosition { frequencymin, frequencymax, scalemin, scalemax, mask, phasemin, phasemax } => {
                r.osc_pos_freq = rrange(&mut rng, *frequencymin, frequencymax.max(*frequencymin));
                r.osc_pos_amp = rrange(&mut rng, *scalemin, *scalemax);
                let mut phase = || rrange(&mut rng, *phasemin, phasemax.max(*phasemin)) * TAU;
                r.osc_pos_phase = Vec3::new(phase(), phase(), phase());
                r.osc_pos_mask = xyz(*mask);
            }
            Operator::OscillateSize { frequencymin, frequencymax, .. } => {
                r.osc_size_freq = rrange(&mut rng, *frequencymin, frequencymax.max(*frequencymin));
                r.osc_size_phase = frand(&mut rng) * TAU;
            }
            _ => {}
        }
    }

    r
}

/// The flow field's direction at `(x, y)`, in noise units: a unit vector in space, of which the screen sees two parts.
fn flow_at(flow: &Perlin, x: f64, y: f64) -> Vec2 {
    let part = |from: f64| flow.get([x + from, y - from]) as f32;
    let (across, up, away) = (part(0.0), part(41.7), part(83.1));
    Vec2::new(across, up) / (across * across + up * up + away * away).sqrt().max(1e-6)
}

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Live {
    pos: Vec3,
    size: f32,
    alpha: f32,
    color: Vec3,
    velocity: Vec3,
    /// Turn about the sprite's own centre, in radians: the roll is z, and x and y tilt it out of the screen.
    rotation: Vec3,
    /// Where the particle was over the last `TRAIL_HISTORY` seconds, newest
    /// last — what `ropetrail` draws through. Empty unless a rope renderer
    /// asked for it, since keeping it costs an allocation per particle.
    trail: Vec<Vec3>,
}

/// Where the integration left a particle, before the display-only operators.
struct Integrated {
    pos: Vec3,
    vel: Vec3,
    rotation: Vec3,
    trail: Vec<Vec3>,
}

/// Where each of the system's control points sits, in its own local space.
///
/// An instance override replaces the point outright and is given in scene
/// coordinates, so `compose` converts it to local before it gets here; the
/// preset's own offsets are already local.
type ControlPoints = [Option<Vec3>; model::CONTROL_POINTS];

const NO_CONTROL_POINTS: ControlPoints = [None; model::CONTROL_POINTS];

fn control_points(preset: &Preset, place: &Placement) -> ControlPoints {
    let mut points = NO_CONTROL_POINTS;
    for point in &preset.controlpoint {
        if point.id < model::CONTROL_POINTS && point.flags == 0 {
            points[point.id] = Some(xyz(point.offset));
        }
    }
    for (id, over) in place.overrides.controlpoints.iter().enumerate() {
        if let Some(offset) = over {
            points[id] = Some(xyz(*offset));
        }
    }
    points
}

/// Integrate a particle to `age` seconds, then apply the display-only
/// operators (fades, oscillators, size ramp) as closed-form functions of age.
#[expect(clippy::too_many_arguments, reason = "one particle's whole context, passed straight through")]
fn simulate(
    preset: &Preset,
    r: &Rolled,
    flow: &Perlin,
    points: &ControlPoints,
    speed: f32,
    age: f32,
    max_steps: u32,
    tint: Option<Vec3>,
) -> Live {
    let path = integrate(preset, r, flow, points, speed, age, max_steps);
    display(preset, r, age, path, tint)
}

/// The stepped half: forces on velocity, velocity on position, torque on roll.
fn integrate(
    preset: &Preset,
    r: &Rolled,
    flow: &Perlin,
    points: &ControlPoints,
    speed: f32,
    age: f32,
    max_steps: u32,
) -> Integrated {
    let steps = ((age * SIM_HZ).ceil() as u32).clamp(1, max_steps.max(1));
    let dt = age / steps as f32;

    // A rope keeps the last `length` seconds of path, sampled at `segments`
    // points; everything else keeps nothing, since the history costs an
    // allocation per particle.
    let rope = match preset.renderer.first() {
        Some(Renderer::RopeTrail { length, segments }) => Some((*length, (*segments).clamp(2, 64))),
        _ => None,
    };
    let mut trail = Vec::new();
    let rope_from = rope.map_or(u32::MAX, |(length, segments)| {
        let history = ((length / dt.max(1e-4)).ceil() as u32).max(segments);
        steps.saturating_sub(history)
    });
    let rope_every = rope.map_or(1, |(_, segments)| (steps.saturating_sub(rope_from) / segments).max(1));

    let mut motion = Motion { pos: r.start, vel: r.velocity * speed, rotation: r.rotation, spin: r.spin * speed, age: 0.0 };
    for step in 0..steps {
        advance(preset, r, flow, points, speed, &mut motion, dt);
        if step >= rope_from && (step - rope_from) % rope_every == 0 {
            trail.push(motion.pos);
        }
    }

    Integrated { pos: motion.pos, vel: motion.vel, rotation: motion.rotation, trail }
}

/// `integrate` on a fixed grid, for the live simulator: whole steps of `1 / SIM_HZ` from birth, resumed
/// from `prior` (the state after that many steps) when given, then one partial step to `age`. Returns the
/// path and the state after the whole steps, for the next frame to resume from. A particle with no prior
/// runs the same steps from birth, so a frame does not depend on whether the one before it was drawn.
fn integrate_stepped(
    preset: &Preset,
    r: &Rolled,
    flow: &Perlin,
    points: &ControlPoints,
    speed: f32,
    age: f32,
    prior: Option<&Resume>,
) -> (Integrated, Option<Resume>) {
    let whole = (age * SIM_HZ).floor().max(0.0) as u32;
    if whole > MAX_STEPS {
        return (integrate(preset, r, flow, points, speed, age, MAX_STEPS), None);
    }
    let dt = 1.0 / SIM_HZ;
    // The path a rope is drawn along: where the particle was every so many steps.
    let rope = match preset.renderer.first() {
        Some(Renderer::RopeTrail { length, segments }) => {
            let segments = (*segments).clamp(2, 64);
            Some((((length * SIM_HZ / segments as f32).round() as u32).max(1), segments as usize))
        }
        _ => None,
    };
    let mut now = prior.filter(|prior| prior.steps <= whole).cloned().unwrap_or_else(|| Resume {
        motion: Motion { pos: r.start, vel: r.velocity * speed, rotation: r.rotation, spin: r.spin * speed, age: 0.0 },
        steps: 0,
        trail: rope.map_or_else(Vec::new, |_| vec![r.start]),
    });
    while now.steps < whole {
        advance(preset, r, flow, points, speed, &mut now.motion, dt);
        now.steps += 1;
        if let Some((every, segments)) = rope
            && now.steps % every == 0
        {
            if now.trail.len() > segments {
                now.trail.remove(0);
            }
            now.trail.push(now.motion.pos);
        }
    }
    let mut motion = now.motion;
    let rest = age - whole as f32 * dt;
    if rest > 0.0 {
        advance(preset, r, flow, points, speed, &mut motion, rest);
    }
    let mut trail = now.trail.clone();
    if let Some((every, segments)) = rope {
        // The far end creeps up as the near one grows, so that the length stays the same between two points.
        if trail.len() > segments {
            let since = ((whole % every) as f32 + rest * SIM_HZ) / every as f32;
            trail[0] = trail[0].lerp(trail[1], since.min(1.0));
        }
        trail.push(motion.pos);
    }
    (Integrated { pos: motion.pos, vel: motion.vel, rotation: motion.rotation, trail }, Some(now))
}

/// Each live particle's state after its last whole step, by `(salt, emission)`, carried from frame to frame
/// by the live simulator: a frame integrates only the steps since the one before, where re-integrating
/// every particle from birth each frame cost 2582765611 six cores.
#[derive(Default)]
pub struct SimCache {
    states: HashMap<(u64, u64), (Resume, u64)>,
    frame: u64,
    /// The system's clock when its rate last changed: the scene's time then, its own, and the rate since.
    clock: Option<(f32, f32, f32)>,
}

impl SimCache {
    /// How far a system playing at `rate` has come by the scene's `time`. A rate that a script moves changes how fast it
    /// goes from there, not where it is.
    fn played(&mut self, time: f32, rate: f32) -> f32 {
        let (since, own, before) = self.clock.filter(|&(since, ..)| since <= time).unwrap_or((0.0, 0.0, rate));
        let now = own + (time - since) * before;
        self.clock = Some(if before.to_bits() == rate.to_bits() { (since, own, rate) } else { (time, now, rate) });
        now
    }
}

/// One alive particle this frame: its emission, birth, state, and what a `SimCache` keeps of it.
type Alive = (u64, f32, Live, Option<Resume>);

/// A particle's state after some number of whole steps, to resume integrating from.
#[derive(Clone)]
struct Resume {
    motion: Motion,
    steps: u32,
    /// Where it was at regular steps, oldest first, for as long as a `ropetrail` is. Empty for any other renderer.
    trail: Vec<Vec3>,
}

/// A particle's integrated state: where `advance` leaves it after each step.
#[derive(Clone, Copy)]
struct Motion {
    pos: Vec3,
    vel: Vec3,
    rotation: Vec3,
    spin: Vec3,
    age: f32,
}

/// One integration step of `dt`: forces on velocity, velocity on position, torque on roll.
fn advance(preset: &Preset, r: &Rolled, flow: &Perlin, points: &ControlPoints, speed: f32, motion: &mut Motion, dt: f32) {
    let Motion { mut pos, mut vel, mut rotation, mut spin, age } = *motion;
    for op in &preset.operator {
        match op {
            Operator::Movement { gravity, drag } => {
                vel += xyz(*gravity) * dt;
                vel *= (-drag * dt).exp();
            }
            Operator::Turbulence { mask, scale, timescale, audioprocessingmode: 0, .. } => {
                let scroll = f64::from(r.turb_phase) + f64::from(*timescale) * f64::from(r.birth + age);
                let scale = f64::from(*scale) * 2.0;
                let force = flow_at(flow, (f64::from(pos.x) + scroll) * scale, f64::from(pos.y) * scale);
                vel += (force * xy(*mask) * (r.turb_speed * speed) * dt).extend(0.0);
            }
            Operator::ControlPointAttract { controlpoint, origin, scale, threshold } => {
                // A constant pull toward the point, not an inverse-square
                // one, and `threshold` is a *diameter*: both match
                // linux-wallpaperengine's reading (plan.md §4.27).
                // `scale` is negative to push particles out instead.
                if let Some(center) = points.get(*controlpoint).copied().flatten() {
                    let to_cp = center + xyz(*origin) - pos;
                    let dist = to_cp.length();
                    if dist > 0.001 && dist < threshold * 0.5 {
                        vel += to_cp / dist * (*scale * speed) * dt;
                    }
                }
            }
            Operator::Vortex { distanceinner, distanceouter, speedinner, speedouter, audioprocessingmode: 0 } => {
                // Tangential, about the same system origin: the radius picks
                // the force, and its sign the direction. Not weaker with distance
                // of itself: 3354366708's stars, held back by `drag` 5, then trace
                // a like angle at every radius, the star trails WE shows.
                let radius = pos.truncate().length();
                if radius > 1.0 {
                    let reach = (distanceouter - distanceinner).max(1e-3);
                    let k = ((radius - distanceinner) / reach).clamp(0.0, 1.0);
                    let tangential = speedinner + (speedouter - speedinner) * k;
                    let around = Vec3::new(-pos.y, pos.x, 0.0) / radius;
                    vel += around * (tangential * speed) * dt;
                }
            }
            Operator::AngularMovement { force, drag } => {
                spin += xyz(*force) * (speed * dt);
                spin *= (-drag * dt).exp();
            }
            _ => {}
        }
    }
    pos += vel * dt;
    rotation += spin * dt;
    *motion = Motion { pos, vel, rotation, spin, age: age + dt };
}

/// The closed-form half: fades, oscillators and `*change` ramps, each a
/// function of age alone.
///
/// An oscillator's `frequency` is in radians a second: 3448877775's flakes, given 0.8 to 1, take seven seconds to sway
/// there and back, and the embers and fireflies of 3778592720 and 3689822347, given up to 20, flicker below 3.5 Hz.
///
/// `tint` is the object's `colorn`, which takes the place of every colour the preset names: the one its particles
/// are born with, and both ends of a `colorchange` over that. So a system that ramps its colour wears the tint
/// twice — 3307673833's magic circle adds light in the ratio 0.042 : 0.064 : 1, its override squared.
fn display(preset: &Preset, r: &Rolled, age: f32, path: Integrated, tint: Option<Vec3>) -> Live {
    let mut size = r.size;
    let mut alpha = r.alpha;
    // A `colorrandom` naming only one end leaves the tint applied twice too: 3307673833's star trails add light in the ratio
    // 0.06 : 0.015 : 1 for a tint of 0.27 : 0.16 : 1. Fireflies (3497488774) and embers (3460097090), whose presets name both, wear it once.
    let twice = preset.initializer.iter().any(|init| matches!(init, Initializer::ColorRandom { min, max } if min.is_some() != max.is_some()));
    let mut color = tint.map_or(r.color, |tint| if twice { tint * tint } else { tint });
    let mut draw_pos = path.pos;
    let life_frac = (age / r.lifetime).clamp(0.0, 1.0);

    for op in &preset.operator {
        match op {
            Operator::AlphaFade { fadeintime, fadeouttime } => {
                if life_frac < *fadeintime {
                    alpha *= life_frac / fadeintime;
                }
                if life_frac > *fadeouttime {
                    alpha *= (1.0 - life_frac) / (1.0 - fadeouttime);
                }
            }
            Operator::OscillateAlpha { scalemin, scalemax, .. } => {
                let s = 0.5 + 0.5 * (r.osc_alpha_freq * age + r.osc_alpha_phase).sin();
                let (low, high) = (scalemin.max(0.0), *scalemax);
                alpha *= low + (high - low) * s;
            }
            Operator::OscillateSize { scalemin, scalemax, .. } => {
                let s = 0.5 + 0.5 * (r.osc_size_freq * age + r.osc_size_phase).sin();
                size *= scalemin + (scalemax - scalemin) * s;
            }
            Operator::OscillatePosition { .. } => {
                let sway = (Vec3::splat(r.osc_pos_freq * age) + r.osc_pos_phase).map(f32::sin);
                draw_pos += sway * r.osc_pos_mask * r.osc_pos_amp;
            }
            Operator::SizeChange { starttime, endtime, startvalue, endvalue } => {
                size *= ramp(life_frac, *starttime, *endtime, *startvalue, *endvalue);
            }
            Operator::AlphaChange { starttime, endtime, startvalue, endvalue } => {
                alpha *= ramp(life_frac, *starttime, *endtime, *startvalue, *endvalue);
            }
            Operator::ColorChange { starttime, endtime, startvalue, endvalue } => {
                let (from, to) = (*startvalue, *endvalue);
                color *= tint.unwrap_or_else(|| Vec3::new(
                    ramp(life_frac, *starttime, *endtime, from.x, to.x),
                    ramp(life_frac, *starttime, *endtime, from.y, to.y),
                    ramp(life_frac, *starttime, *endtime, from.z, to.z),
                ));
            }
            _ => {}
        }
    }

    Live {
        pos: draw_pos,
        size: size.max(0.0),
        alpha: alpha.clamp(0.0, 1.0),
        color,
        velocity: path.vel,
        rotation: path.rotation,
        trail: path.trail,
    }
}

/// A `*change` operator's value at `life_frac`: held at `from` before
/// `starttime`, at `to` after `endtime`, linear between.
fn ramp(life_frac: f32, starttime: f32, endtime: f32, from: f32, to: f32) -> f32 {
    let span = (endtime - starttime).max(1e-3);
    let k = ((life_frac - starttime) / span).clamp(0.0, 1.0);
    from + (to - from) * k
}

// ---------------------------------------------------------------------------
// Emission bookkeeping
// ---------------------------------------------------------------------------

struct Emission {
    rate: f32,
    maxcount: u32,
    /// How many it emits at once as it begins, before settling to its rate.
    burst: u32,
    /// When it began emitting: before the scene opened, for a system with a `starttime`.
    began: f32,
    /// Whether it asks for more than its slots hold. It then fills at once, and a slot waits for its own particle to
    /// die: `birds` asks for 80 a second into 30 slots that keep a bird 25 s each, and recycling a slot any sooner
    /// drew no bird at all (plan.md §4.27).
    full: bool,
}

/// How long the `n`th particle of a system lives. It has a stream of its own so that a full system can walk a slot's
/// successive occupants without rolling the rest of them.
fn lifetime(preset: &Preset, over: &InstanceOverride, salt: u64, n: u64) -> f32 {
    let mut rng = seed(salt.rotate_left(17), n);
    let rolled = preset.initializer.iter().rev().find_map(|init| match init {
        Initializer::LifeTimeRandom { min, max, exponent } => {
            let (low, high) = bounds(*min, *max, 1.0);
            Some(rpow(&mut rng, low, high, *exponent))
        }
        _ => None,
    });
    (rolled.unwrap_or(3.0) * over.lifetime.max(0.0)).max(0.01)
}

fn emission(preset: &Preset, emitter: &Emitter, over: &InstanceOverride, began: f32) -> Emission {
    let (base_rate, instantaneous) = match emitter {
        Emitter::SphereRandom { rate, instantaneous, .. } | Emitter::BoxRandom { rate, instantaneous, .. } => {
            (*rate, *instantaneous)
        }
        Emitter::Unknown => (0.0, 0.0),
    };
    let count = over.count.max(0.0);
    let asked = base_rate * count;
    let whole = |number: f32| (number * count).round() as u32;
    let idle = emitter.is_silent() || (asked <= 0.0 && instantaneous <= 0.0);
    let maxcount = if idle { 0 } else { whole(preset.maxcount).max(1) };
    Emission {
        // A burst alone never comes again: a rate this low is after the last frame.
        rate: asked.max(1e-9),
        maxcount,
        burst: if instantaneous > 0.0 { whole(instantaneous).clamp(1, maxcount.max(1)) } else { 0 },
        began,
        full: asked * nominal_lifetime(preset) * over.lifetime.max(0.0) >= maxcount_f32(maxcount),
    }
}

#[expect(clippy::cast_precision_loss, reason = "a particle count, orders below 2^24")]
fn maxcount_f32(maxcount: u32) -> f32 {
    maxcount as f32
}

/// The lifetime a slot has to allow for, as the midpoint of what the preset's
/// `lifetimerandom` can roll. Emission is a property of the system, and runs
/// before any particular particle is rolled.
fn nominal_lifetime(preset: &Preset) -> f32 {
    preset
        .initializer
        .iter()
        .find_map(|init| match init {
            Initializer::LifeTimeRandom { min, max, .. } => {
                let (low, high) = bounds(*min, *max, 1.0);
                Some(f32::midpoint(low, high))
            }
            _ => None,
        })
        .unwrap_or(3.0)
        .max(0.01)
}

/// The longest lifetime the preset can roll: `roll` takes it from `lifetimerandom` alone, 3 s without one.
fn longest_lifetime(preset: &Preset, over: &InstanceOverride) -> f32 {
    let rolled = preset
        .initializer
        .iter()
        .filter_map(|init| match init {
            Initializer::LifeTimeRandom { min, max, .. } => {
                let (low, high) = bounds(*min, *max, 1.0);
                Some(low.max(high))
            }
            _ => None,
        })
        .reduce(f32::max)
        .unwrap_or(3.0);
    (rolled * over.lifetime.max(0.0)).max(0.01)
}

/// How many of a slot's lives a full system draws the lengths of; it lives them over and over.
const LIVES: usize = 8;

/// One emission of a system: its index, and when it is born and for how long.
#[derive(Clone, Copy, Debug)]
struct Born {
    n: u64,
    birth: f32,
    lifetime: f32,
}

impl Born {
    fn death(&self) -> f32 {
        self.birth + self.lifetime
    }
}

/// Everything born by `time` that lives past `time - window`: with no window, what is alive. `life` gives the `n`th
/// particle's lifetime and `longest` bounds it, so that 2582765611, whose `count` of 25 makes 625,000 slots of which a
/// few percent are ever filled, looks only at the last few seconds' emissions.
fn emitted(em: &Emission, time: f32, window: f32, longest: f32, life: impl Fn(u64) -> f32 + Sync) -> Vec<Born> {
    if em.maxcount == 0 || time < em.began {
        return Vec::new();
    }
    if em.full {
        return (0..em.maxcount).flat_map(|slot| slot_lives(em, slot, time, window, &life)).collect();
    }
    let spread = u64::from(em.burst.saturating_sub(1));
    let since = |span: f32| (((time - em.began - span) * em.rate).floor().max(0.0)) as u64;
    let newest = since(0.0) + spread;
    let oldest = match since(longest + window) {
        0 => 0,
        steady => steady + spread - 1,
    };
    (oldest..=newest)
        .map(|n| Born { n, birth: em.began + n.saturating_sub(spread) as f32 / em.rate, lifetime: life(n) })
        .filter(|born| born.death() > time - window)
        .collect()
}

/// `emitted` for one slot of a full system, which refills as each occupant dies.
fn slot_lives(em: &Emission, slot: u32, time: f32, window: f32, life: impl Fn(u64) -> f32) -> Vec<Born> {
    let first = em.began + maxcount_f32(slot.saturating_sub(em.burst.saturating_sub(1))) / em.rate;
    if time < first {
        return Vec::new();
    }
    let lives: [f32; LIVES] = std::array::from_fn(|turn| life(u64::from(slot) + turn as u64 * u64::from(em.maxcount)));
    let round: f32 = lives.iter().sum();
    let skipped = ((time - window - first) / round).floor().max(0.0);
    let mut born = Born { n: 0, birth: first + skipped * round, lifetime: 0.0 };
    let mut held = Vec::new();
    for turn in skipped as usize * LIVES.. {
        born.n = u64::from(slot) + turn as u64 * u64::from(em.maxcount);
        born.lifetime = lives[turn % LIVES];
        if born.birth > time {
            break;
        }
        if born.death() > time - window {
            held.push(born);
        }
        born.birth = born.death();
    }
    held
}

// ---------------------------------------------------------------------------
// Draw lists
// ---------------------------------------------------------------------------

/// What one particle contributes to a frame, in output pixels.
///
/// Simulation stops here. Turning a list of these into pixels is the caller's:
/// the live window feeds them to the GPU as instanced quads, the still
/// exporter fills them with tiny-skia. They were the same code until the CPU
/// fill turned out to be the entire live frame budget (plan.md §4.16).
///
/// A parallelogram with the sprite on it. WE builds each quad in the system's
/// own space and only then applies the object's scale and roll, so a `10 1 1`
/// fog (1195626192) is ten times wider than it is tall, and a rolled sprite
/// under it shears. 208 of a 596-system library scale their axes unequally.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub center: Vec2,
    /// From the centre to the middle of the sprite's right edge, and to the middle of its bottom one.
    pub right: Vec2,
    pub down: Vec2,
    /// The part of the sprite shown, from its top (0) to its bottom (1).
    pub rows: (f32, f32),
    /// Whether `down` still wants the sprite's height over its width: a quad is as wide as the particle's size,
    /// whatever the sprite, but a rope's length is its path's.
    pub aspect: bool,
}

impl Shape {
    /// `down` as drawn with a sprite `size` pixels large.
    pub fn down_of(&self, (width, height): (u32, u32)) -> Vec2 {
        #[expect(clippy::cast_precision_loss, reason = "sprite sides are at most a few thousand")]
        let ratio = if self.aspect { height as f32 / width.max(1) as f32 } else { 1.0 };
        self.down * ratio
    }
}

pub struct DrawItem {
    /// Which sprite, as an index into the system's `SpriteTable`.
    pub sprite: usize,
    pub blend: model::Blend,
    /// Multiplier on the sprite's RGB.
    pub color: Vec3,
    pub weight: f32,
    pub shape: Shape,
}

/// One frame of one particle object, in draw order.
pub struct DrawList {
    pub canvas_px: (u32, u32),
    pub items: Vec<DrawItem>,
    /// Names of preset features encountered but not simulated.
    pub unsupported: Vec<String>,
}

/// The images a draw list can name, in a fixed order.
///
/// A `DrawItem` names its sprite by number so the list carries no borrow of
/// the presets and can cross a thread boundary; the order has to be stable
/// across frames because the GPU renderer uploads one texture per entry once
/// and indexes it every frame. `HashMap`'s own iteration order is not.
///
/// A sheet's cells each get their own slot, which is what keeps frame
/// selection out of the renderers entirely: picking a cell is picking a slot,
/// and both the GPU and tiny-skia paths already know how to do that.
pub struct SpriteTable {
    /// Slot to (preset key, cell within that preset's sheet).
    slots: Vec<(String, usize)>,
    /// Preset key to its first slot; cell `f` is at `base + f`.
    base: HashMap<String, usize>,
}

pub fn sprite_table(presets: &HashMap<String, Preset>) -> SpriteTable {
    let mut keys: Vec<String> = presets.keys().cloned().collect();
    keys.sort();
    let mut slots = Vec::with_capacity(keys.len());
    let mut base = HashMap::with_capacity(keys.len());
    for key in keys {
        let Some(sprite) = presets.get(&key).and_then(|preset| preset.sprite.as_ref()) else {
            continue;
        };
        base.insert(key.clone(), slots.len());
        slots.extend((0..sprite.frames.len()).map(|cell| (key.clone(), cell)));
    }
    SpriteTable { slots, base }
}

pub fn sprite_count(table: &SpriteTable) -> usize {
    table.slots.len()
}

/// The blend every preset in the system shares, or `None` when they differ.
///
/// A system whose presets all draw the same way can be drawn straight onto the
/// frame instead of into a layer of its own: summing into a transparent layer
/// and then adding that layer is the same arithmetic as adding each particle,
/// and alpha-over is associative, so the two-stage version is a no-op either
/// way. A system mixing `additive` and `translucent` presets is neither, and
/// has to keep its own layer.
pub fn uniform_blend(presets: &HashMap<String, Preset>) -> Option<model::Blend> {
    let mut blends = presets.values().map(|preset| preset.blend);
    let first = blends.next()?;
    blends.all(|blend| blend == first).then_some(first)
}

fn sprite_of<'a>(
    presets: &'a HashMap<String, Preset>,
    table: &SpriteTable,
    slot: usize,
) -> Option<&'a Pixmap> {
    let (key, cell) = table.slots.get(slot)?;
    presets.get(key)?.sprite.as_ref()?.frames.get(*cell)
}

/// Which cells of the sheet a particle shows at `through` of its life, and how far the first has faded into the second.
///
/// A sheet plays `sequencemultiplier` times in a life, however long its frames say they last: stock lightning has 64 frames
/// for a life of 0.2 to 0.3 s, and `birds` 30 for 25 s, a wingbeat of 1.2 a second. `randomframe` instead freezes each
/// particle on a cell of its own, and the preset's `flags & 2` cuts from frame to frame. `n` is the particle's global
/// emission index, so the choice is stable across frames without storing anything.
fn sheet_cells(preset: &Preset, cells: usize, through: f32, salt: u64, n: u64) -> (usize, usize, f32) {
    if cells <= 1 {
        return (0, 0, 0.0);
    }
    if preset.animationmode.as_deref() == Some("randomframe") {
        let cell = seed(salt ^ 0x5EED_5EED, n).random_range(0..cells);
        return (cell, cell, 0.0);
    }
    let plays = preset.sequencemultiplier.filter(|m| *m > 0.0).unwrap_or(1.0);
    if !through.is_finite() || through < 0.0 {
        return (0, 0, 0.0);
    }
    #[expect(clippy::cast_precision_loss, reason = "a cell count, small")]
    let at = (through * plays).fract() * cells as f32;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "at most the cell count, and positive")]
    let cell = (at as usize).min(cells - 1);
    if preset.flags & 2 != 0 {
        return (cell, cell, 0.0);
    }
    (cell, (cell + 1).min(cells - 1), at.fract())
}

/// How the `slot`th sprite's material shades it, beyond its texture.
pub struct Shading<'a> {
    pub overbright: f32,
    /// Whether it shows the frame behind it.
    pub refracts: bool,
    pub amount: f32,
    /// `NormalMap::frame` for this slot, where it bends that frame.
    pub normal: Option<(&'a RgbaImage, [f32; 2])>,
}

pub fn shading<'a>(presets: &'a HashMap<String, Preset>, table: &SpriteTable, slot: usize) -> Option<Shading<'a>> {
    let (key, cell) = table.slots.get(slot)?;
    let preset = presets.get(key)?;
    let refraction = preset.refraction.as_ref();
    Some(Shading {
        overbright: preset.overbright,
        refracts: refraction.is_some(),
        amount: refraction.map_or(0.0, |refraction| refraction.amount),
        normal: refraction.and_then(|refraction| refraction.normal.as_ref()?.frame(*cell)),
    })
}

/// The `slot`th sprite as straight-alpha RGBA, for a GL upload.
pub fn sprite_rgba(
    presets: &HashMap<String, Preset>,
    table: &SpriteTable,
    slot: usize,
) -> Option<RgbaImage> {
    Some(pixmap_to_rgba(sprite_of(presets, table, slot)?))
}

// ---------------------------------------------------------------------------
// Rasterization
// ---------------------------------------------------------------------------

fn seed(salt: u64, n: u64) -> Pcg64Mcg {
    Pcg64Mcg::seed_from_u64(salt ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32))
}

/// A soft round sprite: a radial gradient from the particle colour at full
/// weight to fully transparent at the rim.
/// Draw the sprite for one particle, tinted and scaled to its rect.
///
/// The sprite is a `Pattern` rather than a `draw_pixmap` blit because the
/// pattern shader carries the blend mode and the scale transform together, and
/// because tinting has to happen anyway: tiny-skia has no colour filter, so a
/// tinted copy is built once per (sprite, quantised colour) and reused. Most
/// systems fix their colour, so the cache almost always holds one entry.
fn tinted_sprite<'a>(
    cache: &'a mut HashMap<(u64, u32), Pixmap>,
    key: u64,
    base: &Pixmap,
    color: Vec3,
) -> &'a Pixmap {
    let rgb = color.clamp(Vec3::ZERO, Vec3::ONE);
    let quantized = (quantize(rgb.x) << 16) | (quantize(rgb.y) << 8) | quantize(rgb.z);
    cache.entry((key, quantized)).or_insert_with(|| {
        let mut tinted = base.clone();
        for pixel in tinted.pixels_mut() {
            // Premultiplied throughout, so scaling RGB alone keeps it valid.
            let (r, g, b, a) = (pixel.red(), pixel.green(), pixel.blue(), pixel.alpha());
            *pixel = PremultipliedColorU8::from_rgba(
                channel(r, rgb.x),
                channel(g, rgb.y),
                channel(b, rgb.z),
                a,
            )
            .unwrap_or(*pixel);
        }
        tinted
    })
}

#[expect(clippy::cast_sign_loss, reason = "clamped to 0.0..=1.0 before the cast")]
fn quantize(value: f32) -> u32 {
    (value.clamp(0.0, 1.0) * 31.0).round() as u32
}

#[expect(clippy::cast_sign_loss, reason = "a product of clamped 0..=1 factors")]
fn channel(value: u8, factor: f32) -> u8 {
    (f32::from(value) * factor.clamp(0.0, 1.0)).round() as u8
}

/// A stretch of ribbon between two points, a whole size to either side. Two at one place make none, which is how a mouse
/// trail is not there while the mouse is still.
fn ribbon(place: &Placement, far: Vec3, near: Vec3, half: f32, rows: (f32, f32)) -> Option<Shape> {
    let right = place.towards_viewer(near).cross(far - near).try_normalize()?;
    let seen = place.see((near + far) * 0.5)?;
    Some(Shape {
        center: seen.at,
        right: place.see_vector(seen, right * half * 2.0),
        down: place.see_vector(seen, (far - near) * 0.5),
        rows,
        aspect: false,
    })
}

/// The ribbon through a `rope` system's particles, given oldest first. 3326873240's mouse trail, drawn as 32 sprites in one
/// spot instead, was a glaring blue and white mark in the middle of the picture.
fn push_rope(out: &mut DrawList, sprite: usize, place: &Placement, particles: &[Live], blend: model::Blend) {
    let over = &place.overrides;
    let last = (particles.len().max(2) - 1) as f32;
    for (n, pair) in particles.windows(2).rev().enumerate() {
        let (far, near) = (&pair[0], &pair[1]);
        let half = 0.25 * (far.size + near.size) * over.size.max(0.0) / SIZE_DIVISOR;
        let color = (far.color + near.color) * 0.5 * place.tint * over.brightness.max(0.0);
        let weight = f32::midpoint(far.alpha, near.alpha) * place.alpha * over.alpha.max(0.0);
        if weight <= 0.001 {
            continue;
        }
        if let Some(shape) = ribbon(place, far.pos, near.pos, half, (n as f32 / last, (n + 1) as f32 / last)) {
            out.items.push(DrawItem { sprite, blend, color, weight, shape });
        }
    }
}

/// A turned sprite's right and up as the screen sees them, rolled first and tilted after (`ComputeParticleTangents`):
/// 3749558337's splash rings, tilted 60° about x, lie flat on the ledge whichever way they are rolled.
fn faced(angles: Vec3) -> (Vec2, Vec2) {
    let ((sin_x, cos_x), (sin_y, cos_y), (sin_z, cos_z)) = (angles.x.sin_cos(), angles.y.sin_cos(), angles.z.sin_cos());
    let right = Vec2::new(cos_z * cos_y - sin_z * sin_x * sin_y, -sin_z * cos_x);
    let up = Vec2::new(sin_z * cos_y + cos_z * sin_x * sin_y, cos_z * cos_x);
    (right, up)
}

/// Draw a particle as the two cells of its sheet it stands between, each by its share (`sheet_cells`).
fn push_shown(
    out: &mut DrawList,
    base: usize,
    (cell, next, mix): (usize, usize, f32),
    place: &Placement,
    renderer: &Renderer,
    live: &Live,
    blend: model::Blend,
) {
    if cell == next {
        push_particle(out, base + cell, place, renderer, live, blend);
        return;
    }
    for (cell, share) in [(cell, 1.0 - mix), (next, mix)] {
        let live = Live { alpha: live.alpha * share, ..live.clone() };
        push_particle(out, base + cell, place, renderer, &live, blend);
    }
}

/// Turn one live particle into the shapes that draw it: a sprite, or a rope's segments.
fn push_particle(
    out: &mut DrawList,
    sprite: usize,
    place: &Placement,
    renderer: &Renderer,
    live: &Live,
    blend: model::Blend,
) {
    let over = &place.overrides;
    // `0.5` is the width-to-extent halving, on top of the size's own.
    let half = 0.5 * live.size * over.size.max(0.0) / SIZE_DIVISOR;
    let Some(seen) = place.see(live.pos) else { return };
    let widest = place.turn.facing.x_axis.length().max(place.turn.facing.y_axis.length());
    let drawn = half * widest * place.px_per_unit * seen.larger;
    if drawn.is_nan() || drawn < 0.25 || live.alpha <= 0.001 {
        return;
    }

    let color = live.color * place.tint * over.brightness.max(0.0);
    let weight = live.alpha * place.alpha * over.alpha.max(0.0) * seen.fade;
    let mut push = |shape| out.items.push(DrawItem { sprite, blend, color, weight, shape });
    let quad = |right: Vec2, down: Vec2| Shape { center: seen.at, right, down, rows: (0.0, 1.0), aspect: true };

    match renderer {
        Renderer::SpriteTrail { length, maxlength, minlength } => {
            let speed = live.velocity.length();
            // At rest, or flying straight at the viewer, WE's own tangents are undefined and nothing shows.
            if let Some(right) = live.velocity.cross(place.towards_viewer(live.pos)).try_normalize().filter(|_| speed > 1e-4) {
                let up = live.velocity / speed * (speed * length).min(*maxlength).max(*minlength);
                // Each end where it is seen: a drop falling past the camera is far longer on its near side.
                let (top, bottom) = place.see_ends(live.pos, up * half);
                push(Shape { center: (top + bottom) / 2.0, ..quad(place.see_vector(seen, right * half), (bottom - top) / 2.0) });
            }
        }
        // A ribbon down the particle's own path, the sprite's top at the particle and its bottom at the far end. Its
        // width is not halved about the centre line: `genericropeparticle` goes a whole size to either side.
        Renderer::RopeTrail { .. } => {
            let last = (live.trail.len().max(2) - 1) as f32;
            for (n, pair) in live.trail.windows(2).rev().enumerate() {
                if let Some(shape) = ribbon(place, pair[0], pair[1], half, (n as f32 / last, (n + 1) as f32 / last)) {
                    push(shape);
                }
            }
        }
        _ => {
            let (right, up) = faced(live.rotation);
            push(quad(place.face_vector(seen, right * half), place.face_vector(seen, up * -half)));
        }
    }
}

/// Fill a draw list with tiny-skia.
///
/// The still exporter's path, and the live window's fallback for a particle
/// layer that carries effects. `tints` survives across frames: building a
/// recoloured copy of a 1024x1024 sprite costs more than simulating every
/// particle that uses it.
pub fn rasterize(
    presets: &HashMap<String, Preset>,
    table: &SpriteTable,
    list: &DrawList,
    tints: &mut TintCache,
) -> Result<RgbaImage> {
    let (width, height) = list.canvas_px;
    let mut pixmap = Pixmap::new(width.max(1), height.max(1)).context("allocating a particle canvas")?;
    for item in &list.items {
        let Some(base) = sprite_of(presets, table, item.sprite) else { continue };
        let sprite = tinted_sprite(tints, item.sprite as u64, base, item.color);
        draw_shape(&mut pixmap, sprite, &item.shape, item.weight, item.blend);
    }
    Ok(pixmap_to_rgba(&pixmap))
}

/// Fill one shape: the sprite's own pixel rectangle, carried onto the parallelogram by a transform, which tiny-skia
/// applies to the pattern as well.
fn draw_shape(pixmap: &mut Pixmap, sprite: &Pixmap, shape: &Shape, weight: f32, blend: model::Blend) {
    #[expect(clippy::cast_precision_loss, reason = "sprite sides are at most a few thousand")]
    let (width, height) = (sprite.width() as f32, sprite.height() as f32);
    let (top, bottom) = (shape.rows.0 * height, shape.rows.1 * height);
    let Some(rect) = Rect::from_ltrb(0.0, top, width, bottom) else { return };
    let (right, down) = (shape.right, shape.down_of((sprite.width(), sprite.height())));
    let (across, along) = (right * 2.0 / width, down * 2.0 / (bottom - top));
    let corner = shape.center - right - down - along * top;
    let transform = Transform::from_row(across.x, across.y, along.x, along.y, corner.x, corner.y);
    let shader = Pattern::new(
        sprite.as_ref(),
        SpreadMode::Pad,
        FilterQuality::Bilinear,
        weight.clamp(0.0, 1.0),
        Transform::identity(),
    );
    let paint = Paint { shader, blend_mode: blend_mode(blend), anti_alias: true, ..Paint::default() };
    pixmap.fill_rect(rect, &paint, transform, None);
}

/// `Plus` sums overlapping particles, which is what an additive material does;
/// a translucent one must let the nearest particle cover the rest, or a dense
/// system clips to white.
fn blend_mode(blend: model::Blend) -> BlendMode {
    match blend {
        model::Blend::Add => BlendMode::Plus,
        model::Blend::Over => BlendMode::SourceOver,
    }
}

/// Collect one preset and its child systems into `out`.
///
/// A plain (sibling) child system is independent of the parent's particles and
/// is rendered **once**; an `event*` child is rendered once per parent particle
/// that has started it.
#[expect(clippy::too_many_arguments, reason = "recursion carries the full collect context")]
fn collect_preset(
    presets: &HashMap<String, Preset>,
    table: &SpriteTable,
    key: &str,
    out: &mut DrawList,
    place: &Placement,
    time: f32,
    began: f32,
    salt: u64,
    depth: u32,
    mut cache: Option<&mut SimCache>,
) {
    let Some(preset) = presets.get(key) else {
        return;
    };
    let Some(emitter) = preset.emitter.first() else {
        return;
    };
    note_unsupported(preset, emitter, &mut out.unsupported);
    // A world-space system's particles are born by the object's scale and turn, and are then their own: 3749558337 squashes
    // its splashes' box to a twenty-fifth, a line along the ledge, and WE's rings and drops there keep their shape.
    let birth = (preset.flags & 1 != 0 && !place.spatial).then_some(place.turn.space);
    let turn = if birth.is_some() { Turn::new(model::Vec3::default(), vec3_one()) } else { place.turn };
    let place = &Placement { perspective: place.spatial || preset.flags & 4 != 0, turn, ..place.clone() };

    let renderer = preset.renderer.first().unwrap_or(&Renderer::Sprite);
    let flow = Perlin::new((salt & 0xFFFF_FFFF) as u32);
    let em = emission(preset, emitter, &place.overrides, began);
    let speed = place.overrides.speed.max(0.0);
    let tint = place.overrides.colorn.map(|c| Vec3::new(c.x, c.y, c.z));
    let children: Vec<(u64, &Child)> = if depth + 1 < MAX_DEPTH {
        preset.children.iter().flatten().enumerate().map(|(at, child)| (child_salt(salt, at, child), child)).collect()
    } else {
        Vec::new()
    };

    // Sibling child systems: rendered once, alongside the parent system.
    for (salt, child) in children.iter().filter(|(_, child)| child.r#type.as_deref().unwrap_or_default().is_empty()) {
        let place = child.place(place, Vec3::ZERO);
        collect_preset(presets, table, &child.name, out, &place, time, began, *salt, depth + 1, cache.as_deref_mut());
    }

    // Each slot's whole trajectory is re-integrated from birth (the stateless
    // design that keeps frames independently addressable), which gets costly as
    // particles age — so integrate every alive slot in parallel, then emit the
    // shapes and hang `eventfollow` children serially, which is what fixes
    // their draw order.
    let points = control_points(preset, place).map(|point| point.map(|at| birth.map_or(at, |birth| birth * at)));
    let known = cache.as_deref();
    let longest = longest_lifetime(preset, &place.overrides);
    let life = |n| lifetime(preset, &place.overrides, salt, n);
    let rolled = |born: &Born| roll_born(preset, emitter, salt, born, birth);
    let mut alive: Vec<Alive> = emitted(&em, time, 0.0, longest, life)
        .into_par_iter()
        .map(|born| {
            let Born { n, birth, .. } = born;
            let age = time - birth;
            let rolled = rolled(&born);
            match known {
                Some(known) => {
                    let prior = known.states.get(&(salt, n)).map(|(resume, _)| resume);
                    let (path, resume) = integrate_stepped(preset, &rolled, &flow, &points, speed, age, prior);
                    (n, birth, display(preset, &rolled, age, path, tint), resume)
                }
                None => (n, birth, simulate(preset, &rolled, &flow, &points, speed, age, place.max_sim_steps, tint), None),
            }
        })
        .collect();
    if let Some(cache) = cache.as_deref_mut() {
        let seen = cache.frame;
        for (n, _, _, resume) in &mut alive {
            if let Some(resume) = resume.take() {
                cache.states.insert((salt, *n), (resume, seen));
            }
        }
    }

    // `collect_presets` resolves a sprite for every preset it parses (falling
    // back to a stand-in itself), so a missing one means a hand-built preset
    // with nothing to draw.
    let Some(base) = table.base.get(key).copied() else {
        return;
    };
    let cells = preset.sprite.as_ref().map_or(0, |sprite| sprite.frames.len());
    let rope = matches!(renderer, Renderer::Rope);
    if rope {
        let mut path: Vec<&Alive> = alive.iter().collect();
        path.sort_by(|a, b| a.1.total_cmp(&b.1));
        let path: Vec<Live> = path.into_iter().map(|(_, _, live, _)| live.clone()).collect();
        push_rope(out, base, place, &path, preset.blend);
    }
    for (n, birth, live, _) in alive.iter().filter(|_| !rope) {
        let shown = sheet_cells(preset, cells, (time - birth) / life(*n), salt, *n);
        push_shown(out, base, shown, place, renderer, live, preset.blend);
    }

    for (salt, child) in &children {
        // Where and when each particle has started it.
        let starts: Vec<(u64, f32, Vec3)> = match child.r#type.as_deref() {
            Some("eventfollow") => alive.iter().map(|(n, birth, live, _)| (*n, *birth, live.pos)).collect(),
            Some(event @ ("eventspawn" | "eventdeath")) => {
                // What it set off outlives the particle.
                let window = presets.get(&child.name).map_or(0.0, |child| longest_lifetime(child, &place.overrides));
                let after = emitted(&em, time, window, longest, life);
                let started = after.iter().filter(|born| event == "eventspawn" || born.death() <= time);
                started
                    .map(|born| {
                        let rolled = rolled(born);
                        if event == "eventspawn" {
                            return (born.n, born.birth, rolled.start);
                        }
                        let path = integrate(preset, &rolled, &flow, &points, speed, born.lifetime, place.max_sim_steps);
                        (born.n, born.death(), path.pos)
                    })
                    .collect()
            }
            _ => continue,
        };
        for (n, started, at) in starts {
            let salt = salt ^ n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if frand(&mut seed(salt, 0)) >= child.probability.unwrap_or(1.0) {
                continue;
            }
            let place = child.place(place, at);
            collect_preset(presets, table, &child.name, out, &place, time, started, salt, depth + 1, cache.as_deref_mut());
        }
    }
}

/// The roll of the particle `born`, by `birth` if it is born into the world.
fn roll_born(preset: &Preset, emitter: &Emitter, salt: u64, born: &Born, birth: Option<Mat3>) -> Rolled {
    let own = roll(preset, emitter, seed(salt, born.n));
    let (start, velocity) = birth.map_or((own.start, own.velocity), |birth| (birth * own.start, birth * own.velocity));
    Rolled { lifetime: born.lifetime, birth: born.birth, start, velocity, ..own }
}

/// A child system's own random stream, apart from its parent's and from a twin's beside it.
fn child_salt(salt: u64, at: usize, child: &Child) -> u64 {
    salt ^ fnv1a(&child.name).rotate_left(at as u32 + 1)
}

fn note_unsupported(preset: &Preset, emitter: &Emitter, out: &mut Vec<String>) {
    let mut push = |name: &str| {
        let msg = format!("{name} not simulated");
        if !out.contains(&msg) {
            out.push(msg);
        }
    };
    if matches!(emitter, Emitter::Unknown) {
        push("an emitter shape");
    }
    for init in &preset.initializer {
        if matches!(init, Initializer::Unknown) {
            push("an initializer");
        }
    }
    for op in &preset.operator {
        if matches!(op, Operator::Unknown) {
            push("an operator");
        }
    }
    if matches!(preset.renderer.first(), Some(Renderer::Unknown)) {
        push("a renderer");
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub struct ParticleLayer {
    pub image: RgbaImage,
    /// Names of preset features encountered but not simulated.
    pub unsupported: Vec<String>,
}

/// Load, simulate and rasterize a particle system at `time`, returning a
/// full-canvas RGBA layer meant to be composited additively.
pub fn render_system(
    archive: &mut Archive,
    assets: Option<&Path>,
    preset_path: &str,
    place: &Placement,
    time: f32,
) -> Result<ParticleLayer> {
    let presets = collect_system(archive, assets, preset_path)?;
    render_system_from(&presets, preset_path, place, time, &mut TintCache::new())
}

/// Simulate an already-parsed system at `time` into the shapes that draw it,
/// without touching a pixel. Both renderers start here.
pub fn build_draw_list(
    presets: &HashMap<String, Preset>,
    table: &SpriteTable,
    preset_path: &str,
    place: &Placement,
    time: f32,
    mut cache: Option<&mut SimCache>,
) -> Result<DrawList> {
    let start = presets.get(preset_path).context("particle preset had no body")?.starttime;
    let mut list = DrawList { canvas_px: place.canvas_px, items: Vec::new(), unsupported: Vec::new() };
    let salt = 0x5EED_u64.wrapping_add(fnv1a(preset_path)) ^ place.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // An object's `rate` is how fast its whole system plays, children and all, and not how often it emits. 3460097090's embers,
    // at 0.37 and 0.45, climb 44 px a second in WE, 14 in view at once; taken as an emission rate it made that 88, and 5.
    let rate = place.overrides.rate.max(0.0);
    let time = cache.as_deref_mut().map_or(time * rate, |cache| {
        cache.frame += 1;
        cache.played(time, rate)
    });
    collect_preset(presets, table, preset_path, &mut list, place, time, -start, salt, 0, cache.as_deref_mut());
    // A particle not seen this frame has died, or its slot has moved on.
    if let Some(cache) = cache {
        let frame = cache.frame;
        cache.states.retain(|_, (_, seen)| *seen == frame);
    }
    Ok(list)
}

/// Sprites recoloured for a particle's tint, kept across frames.
///
/// Building one is a clone plus a pass over every pixel, and the stock sprites
/// are 1024x1024 — rebuilding the cache each frame costs more than the whole
/// simulation. Most systems fix their colour, so it almost always holds one
/// entry per system and is never invalidated.
pub type TintCache = HashMap<(u64, u32), Pixmap>;

/// Read and parse a preset and every child it names — the file work, done once
/// so a live redraw can call `render_system_from` each frame without touching
/// the archive.
pub fn collect_system(
    archive: &mut Archive,
    assets: Option<&Path>,
    preset_path: &str,
) -> Result<HashMap<String, Preset>> {
    let mut presets = HashMap::new();
    collect_presets(archive, assets, preset_path, 0, &mut presets)
        .with_context(|| format!("loading particle preset {preset_path}"))?;
    Ok(presets)
}

/// Simulate and rasterize an already-parsed system at `time`.
pub fn render_system_from(
    presets: &HashMap<String, Preset>,
    preset_path: &str,
    place: &Placement,
    time: f32,
    tints: &mut TintCache,
) -> Result<ParticleLayer> {
    let table = sprite_table(presets);
    let list = build_draw_list(presets, &table, preset_path, place, time, None)?;
    let image = rasterize(presets, &table, &list, tints)?;
    Ok(ParticleLayer { image, unsupported: list.unsupported })
}

fn collect_presets(
    archive: &mut Archive,
    assets: Option<&Path>,
    key: &str,
    depth: u32,
    out: &mut HashMap<String, Preset>,
) -> Result<()> {
    if depth >= MAX_DEPTH || out.contains_key(key) {
        return Ok(());
    }
    let bytes = archive.read(key).with_context(|| format!("reading {key}"))?;
    let mut preset: Preset = crate::json::from_slice(&bytes).with_context(|| format!("parsing {key}"))?;
    let material = read_material(archive, &preset.material);
    preset.blend = material.as_ref().map_or(model::Blend::Add, model::base_blend);
    preset.sprite = Some(sprite::resolve(
        archive,
        assets,
        material.as_ref().and_then(model::base_texture).unwrap_or("particle/halo"),
    ));
    if let (Some(material), Some(sprite)) = (&material, &preset.sprite) {
        preset.overbright = model::shader_value(material, "ui_editor_properties_overbright").unwrap_or(1.0);
        preset.refraction = model::base_refracts(material).then(|| Refraction {
            normal: model::texture_slot(material, 1).and_then(|name| sprite::normal_map(archive, name, sprite)),
            amount: model::shader_value(material, "ui_editor_properties_refract_amount").unwrap_or(0.05),
        });
    }
    let child_names: Vec<String> =
        preset.children.iter().flatten().map(|c| c.name.clone()).collect();
    out.insert(key.to_string(), preset);
    for name in child_names {
        collect_presets(archive, assets, &name, depth + 1, out)?;
    }
    Ok(())
}

/// The blend the root preset's material asks for — how the whole rasterized
/// layer meets the scene. `additive` is the fallback if the lookup fails.
pub fn layer_blend(archive: &mut Archive, preset_path: &str) -> model::Blend {
    read_blend(archive, preset_path).unwrap_or(model::Blend::Add)
}

fn read_blend(archive: &mut Archive, preset_path: &str) -> Option<model::Blend> {
    let preset: Preset = crate::json::from_slice(&archive.read(preset_path).ok()?).ok()?;
    material_blend(archive, &preset.material)
}

/// The blend one material file asks for.
fn material_blend(archive: &mut Archive, material_path: &str) -> Option<model::Blend> {
    Some(model::base_blend(&read_material(archive, material_path)?))
}

fn read_material(archive: &mut Archive, material_path: &str) -> Option<Material> {
    if material_path.is_empty() {
        return None;
    }
    crate::json::from_slice(&archive.read(material_path).ok()?).ok()
}

fn fnv1a(text: &str) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// Undo tiny-skia's premultiplication into a plain RGBA image.
///
/// `demultiply` costs a division per channel, and a particle canvas is mostly
/// empty — the two saturated cases need no division at all, and skipping them
/// is most of this function's cost on a scene with dozens of systems.
pub(crate) fn pixmap_to_rgba(pixmap: &Pixmap) -> RgbaImage {
    let mut out = RgbaImage::new(pixmap.width(), pixmap.height());
    for (dst, src) in out.pixels_mut().zip(pixmap.pixels()) {
        dst.0 = match src.alpha() {
            0 => [0, 0, 0, 0],
            255 => [src.red(), src.green(), src.blue(), 255],
            _ => {
                let c = src.demultiply();
                [c.red(), c.green(), c.blue(), c.alpha()]
            }
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preset(json: &str) -> Preset {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn parses_a_representative_preset() {
        let p = preset(
            r#"{
                "emitter":[{"name":"boxrandom","distancemax":"512 256 0","rate":10}],
                "initializer":[
                    {"name":"lifetimerandom","min":3,"max":5},
                    {"name":"colorrandom","min":"255 143 102","max":"255 218 108"}],
                "operator":[{"name":"movement","drag":0},{"name":"alphafade","fadeintime":0.1,"fadeouttime":1}],
                "renderer":[{"name":"spritetrail","length":0.007}],
                "material":"materials/presets/ember.json",
                "maxcount":40,"starttime":3
            }"#,
        );
        assert_eq!(p.maxcount, 40.0);
        assert!(matches!(p.emitter[0], Emitter::BoxRandom { .. }));
        assert!(matches!(p.renderer[0], Renderer::SpriteTrail { .. }));
        assert_eq!(p.initializer.len(), 2);
    }

    #[test]
    fn a_colorrandom_without_a_max_is_a_fixed_colour() {
        // Half the corpus's colorrandom entries write only `min`; reading the
        // absent `max` as zero would turn every such particle black.
        let p = preset(r#"{"initializer":[{"name":"colorrandom","min":"255 255 255"}]}"#);
        let Initializer::ColorRandom { min, max } = &p.initializer[0] else {
            panic!("expected a colorrandom initializer");
        };
        assert_eq!(bounds(*min, *max, model::Vec3::splat(255.0)).1, model::Vec3::splat(255.0));
    }

    #[test]
    fn an_initializer_with_no_bounds_at_all_is_neutral() {
        // `scene_example8`'s wet_snow1 writes a bare `{"name":"alpharandom"}`,
        // which means the whole range: reading it as a fixed 1.0 makes the
        // initializer a no-op and every snowflake a solid white disc.
        let p = preset(r#"{"initializer":[{"name":"alpharandom"}]}"#);
        let Initializer::AlphaRandom { min, max, .. } = &p.initializer[0] else {
            panic!("expected an alpharandom initializer");
        };
        assert_eq!(alpha_bounds(*min, *max), (0.0, 1.0));
    }

    #[test]
    fn an_alpha_bound_given_only_as_a_maximum_starts_at_zero() {
        // `rainperspective` writes `{"max": 0.3}`. Defaulting the absent `min`
        // to 1.0 would invert the range outright.
        assert_eq!(alpha_bounds(None, Some(0.3)), (0.0, 0.3));
        // `wind-blur` writes `{"min": 0.8}`, which still pins both ends.
        assert_eq!(alpha_bounds(Some(0.8), None), (0.8, 0.8));
    }

    #[test]
    fn a_bare_rotation_initializer_spans_a_whole_turn() {
        // Eleven of the corpus's sixteen are bare, and so is Wallpaper
        // Engine's own preview scene for the element — which would show
        // nothing at all if the absent bounds meant zero.
        let p = preset(r#"{"initializer":[{"name":"rotationrandom"}]}"#);
        let Initializer::RotationRandom { min, max } = &p.initializer[0] else {
            panic!("expected a rotationrandom initializer");
        };
        let rolls = (0..64).map(|n| angles_between(&mut seed(3, n), *min, *max, FULL_TURN));
        let (low, high) = rolls.fold((TAU, 0.0_f32), |(low, high), roll| {
            assert!(roll.truncate() == Vec2::ZERO && (0.0..TAU).contains(&roll.z), "{roll}");
            (low.min(roll.z), high.max(roll.z))
        });
        assert!(high - low > 0.8 * TAU, "{low} to {high}");
    }

    #[test]
    fn a_named_rotation_bound_still_follows_the_usual_rule() {
        // Three corpus presets pin both ends at half a turn; the value is the
        // shader-author's own rounding of pi, so it is written out rather than
        // reached for as a constant.
        #[expect(clippy::approx_constant, reason = "the corpus's own literal, matched exactly")]
        const HALF_TURN: f32 = 3.141;
        let p = preset(r#"{"initializer":[{"name":"rotationrandom","min":"0 0 3.141","max":"0 0 3.141"}]}"#);
        let Initializer::RotationRandom { min, max } = &p.initializer[0] else {
            panic!("expected a rotationrandom initializer");
        };
        assert_eq!(angles_between(&mut seed(3, 1), *min, *max, FULL_TURN), Vec3::Z * HALF_TURN);
    }

    fn shapes(renderer: &Renderer, live: &Live, place: &Placement) -> Vec<Shape> {
        let mut out = DrawList { canvas_px: (16, 16), items: Vec::new(), unsupported: Vec::new() };
        push_particle(&mut out, 0, place, renderer, live, model::Blend::Add);
        out.items.iter().map(|item| item.shape).collect()
    }

    fn at_rest(size: f32) -> Live {
        Live { pos: Vec3::ZERO, size, alpha: 1.0, color: Vec3::ONE, velocity: Vec3::ZERO, rotation: Vec3::ZERO, trail: Vec::new() }
    }

    fn near(a: Vec2, b: Vec2) -> bool {
        (a - b).length() < 1e-3
    }

    #[test]
    fn a_sprite_trail_is_one_quad_stretched_along_the_velocity() {
        // Only `maxlength`, as four corpus renderers write it: the length still comes from the speed.
        let p = preset(r#"{"renderer":[{"name":"spritetrail","maxlength":6}]}"#);
        let live = Live { velocity: Vec3::new(80.0, 0.0, 0.0), ..at_rest(4.0 * SIZE_DIVISOR) };
        let drawn = shapes(&p.renderer[0], &live, &test_placement());
        assert_eq!(drawn.len(), 1);
        // Moving right: the sprite's top leads, so its bottom is to the left, 80 * 0.05 = 4 times as far.
        assert!(near(drawn[0].down, Vec2::new(-8.0, 0.0)), "{:?}", drawn[0]);
        assert!(near(drawn[0].right, Vec2::new(0.0, 2.0)), "{:?}", drawn[0]);
        let fast = Live { velocity: Vec3::new(8000.0, 0.0, 0.0), ..live };
        assert!(near(shapes(&p.renderer[0], &fast, &test_placement())[0].down, Vec2::new(-12.0, 0.0)));
    }

    #[test]
    fn a_rope_lays_the_sprite_along_its_path() {
        let rope = Renderer::RopeTrail { length: 1.0, segments: 2 };
        // The path runs oldest to newest, down the screen.
        let live = Live { trail: vec![Vec3::new(0.0, 20.0, 0.0), Vec3::new(0.0, 10.0, 0.0), Vec3::ZERO], ..at_rest(4.0 * SIZE_DIVISOR) };
        let drawn = shapes(&rope, &live, &test_placement());
        assert_eq!(drawn.iter().map(|shape| shape.rows).collect::<Vec<_>>(), [(0.0, 0.5), (0.5, 1.0)]);
        // The particle's end first, its texture running back up the path, a whole size to either side.
        assert!(near(drawn[0].center, Vec2::new(0.0, -5.0)) && near(drawn[0].down, Vec2::new(0.0, -5.0)));
        assert!((drawn[0].right.length() - 4.0).abs() < 1e-3);
    }

    #[test]
    fn a_rope_joins_its_particles_and_is_nothing_when_they_share_a_place() {
        let drawn = |particles: &[Live]| {
            let mut list = DrawList { canvas_px: (16, 16), items: Vec::new(), unsupported: Vec::new() };
            push_rope(&mut list, 0, &test_placement(), particles, model::Blend::Add);
            list.items.iter().map(|item| item.shape).collect::<Vec<_>>()
        };
        let at = |x: f32| Live { pos: Vec3::new(x, 0.0, 0.0), ..at_rest(4.0 * SIZE_DIVISOR) };
        let joined = drawn(&[at(0.0), at(10.0), at(30.0)]);
        assert_eq!(joined.len(), 2);
        assert!(near(joined[0].center, Vec2::new(20.0, 0.0)) && near(joined[0].down, Vec2::new(-10.0, 0.0)), "{joined:?}");
        assert!((joined[0].right.length() - 4.0).abs() < 1e-3);
        // 3326873240's trail behind a mouse that is not moving.
        assert!(drawn(&[at(5.0), at(5.0), at(5.0)]).is_empty());
    }

    #[test]
    fn an_unequal_object_scale_stretches_the_sprite_rather_than_growing_it() {
        // 1195626192's fog is scaled `10 1 1`: ten times wide, as tall as the preset says.
        let wide = model::Vec3 { x: 10.0, y: 1.0, z: 1.0 };
        let place = Placement { turn: Turn::new(model::Vec3::default(), wide), ..test_placement() };
        let drawn = shapes(&Renderer::Sprite, &at_rest(100.0), &place)[0];
        assert!(near(drawn.right, Vec2::new(500.0 / SIZE_DIVISOR, 0.0)));
        assert!(near(drawn.down, Vec2::new(0.0, 50.0 / SIZE_DIVISOR)));
        // And the object's roll turns what its scale made.
        let quarter = model::Vec3 { x: 0.0, y: 0.0, z: FRAC_PI_2 };
        let turned = shapes(&Renderer::Sprite, &at_rest(100.0), &Placement { turn: Turn::new(quarter, wide), ..place })[0];
        assert!(near(turned.right, Vec2::new(0.0, -500.0 / SIZE_DIVISOR)), "{turned:?}");
    }

    #[test]
    fn a_tilted_sprite_lies_flat_whichever_way_it_is_rolled() {
        for roll in [0.0, 0.7, 2.0] {
            let (right, up) = faced(Vec3::new(TAU / 6.0, 0.0, roll));
            let (highest, widest) = (right.y.hypot(up.y), right.x.hypot(up.x));
            assert!((highest - 0.5).abs() < 1e-5 && (widest - 1.0).abs() < 1e-5, "{roll}: {right} {up}");
        }
    }

    #[test]
    fn an_emitter_launches_its_particles_to_the_side_it_keeps_to() {
        let p = preset(
            r#"{"emitter":[{"name":"sphererandom","directions":"0.2 1 0","sign":"0 1 0","speedmin":40,"speedmax":120}]}"#,
        );
        let rolls: Vec<Rolled> = (0..64).map(|n| roll(&p, &p.emitter[0], seed(7, n))).collect();
        assert!(rolls.iter().all(|r| r.velocity.y >= 0.0 && (39.9..120.1).contains(&r.velocity.length())));
        assert!(rolls.iter().any(|r| r.velocity.x > 40.0) && rolls.iter().any(|r| r.velocity.x < -40.0));
    }

    #[test]
    fn a_world_space_sprite_keeps_its_shape_in_a_squashed_layer() {
        let shape = |flags: u32| {
            let json = format!(
                r#"{{"flags":{flags},"emitter":[{{"name":"boxrandom","distancemax":"0 100 0"}}],
                "initializer":[{{"name":"sizerandom","min":8,"max":8}}],"renderer":[{{"name":"sprite"}}],"maxcount":4}}"#
            );
            let p = sheeted(&json, 1);
            let squashed = Turn::new(model::Vec3::default(), model::Vec3 { x: 1.0, y: 0.1, z: 1.0 });
            let presets = HashMap::from([("root".to_string(), p)]);
            let place = Placement { turn: squashed, ..test_placement() };
            let list = build_draw_list(&presets, &sprite_table(&presets), "root", &place, 0.5, None).unwrap();
            assert!(!list.items.is_empty() && list.items.iter().all(|item| item.shape.center.y.abs() <= 10.1), "the box is squashed either way");
            list.items[0].shape
        };
        assert!((shape(1).down.length() / shape(1).right.length() - 1.0).abs() < 1e-4);
        assert!((shape(0).down.length() / shape(0).right.length() - 0.1).abs() < 1e-4);
    }

    #[test]
    fn a_perspective_system_grows_and_spreads_what_is_near() {
        // Halfway to a camera 1000 units off, over a 16 × 16 canvas whose corner is the system's origin.
        let near_one = Live { pos: Vec3::new(16.0, 0.0, 500.0), ..at_rest(4.0 * SIZE_DIVISOR) };
        let flat = shapes(&Renderer::Sprite, &near_one, &test_placement())[0];
        assert!(near(flat.center, Vec2::new(16.0, 0.0)) && near(flat.right, Vec2::new(2.0, 0.0)), "{flat:?}");
        let place = Placement { perspective: true, ..test_placement() };
        let seen = shapes(&Renderer::Sprite, &near_one, &place)[0];
        assert!(near(seen.center, Vec2::new(24.0, -8.0)) && near(seen.right, Vec2::new(4.0, 0.0)), "{seen:?}");
        // A streak that runs past the camera stops in front of it, and still starts where it did.
        let (far, close) = place.see_ends(Vec3::new(8.0, 0.0, 900.0), Vec3::new(0.0, 0.0, -400.0));
        assert!(near(far, Vec2::new(8.0, 8.0 - 8.0 / 0.5)) && close.is_finite(), "{far} {close}");
        assert!(place.see(Vec3::new(0.0, 0.0, 1000.0 - NEAR_FADE / 2.0)).is_some_and(|seen| (seen.fade - 0.5).abs() < 1e-3));
        let behind = Live { pos: Vec3::new(0.0, 0.0, 1001.0), ..at_rest(4.0 * SIZE_DIVISOR) };
        assert!(shapes(&Renderer::Sprite, &behind, &place).is_empty(), "what has passed the camera is not seen");
    }

    #[test]
    fn a_tilted_system_moves_out_of_the_canvas_with_its_sprites_still_facing_us() {
        // A third of a turn about y halves what is across and turns it round; falling is still falling.
        let tilt = model::Vec3 { x: 0.0, y: TAU / 3.0, z: 0.0 };
        let place = Placement { turn: Turn::new(tilt, model::Vec3::splat(1.0)), ..test_placement() };
        let world = place.world(Vec3::new(10.0, 4.0, 0.0));
        assert!((world - Vec3::new(-5.0, -4.0, -8.660_254)).length() < 1e-4, "{world}");
        let flake = shapes(&Renderer::Sprite, &at_rest(4.0 * SIZE_DIVISOR), &place)[0];
        assert!(near(flake.right, Vec2::new(2.0, 0.0)), "{flake:?}");
        // Leaned as well, 3849031099's rain falls down and to the right.
        let leaned = Turn::new(model::Vec3 { z: FRAC_PI_2 / 3.0, ..tilt }, model::Vec3::splat(1.0));
        let fall = Placement { turn: leaned, ..test_placement() }.world_vector(Vec3::NEG_Y);
        assert!(fall.x > 0.4 && fall.y > 0.8, "{fall}");
    }

    #[test]
    fn a_random_colour_lies_between_its_two() {
        let p = preset(
            r#"{"emitter":[{"name":"sphererandom","rate":1}],
                "initializer":[{"name":"colorrandom","min":"255 255 255","max":"95 95 95"}]}"#,
        );
        let colors: Vec<Vec3> = (0..16).map(|n| roll(&p, &p.emitter[0], seed(3, n)).color).collect();
        assert!(colors.iter().all(|c| (c.x - c.y).abs() < 1e-6 && (c.y - c.z).abs() < 1e-6), "{colors:?}");
        assert!(colors.iter().any(|c| (c.x - colors[0].x).abs() > 0.05));
    }

    #[test]
    fn an_emitters_sign_keeps_to_one_side() {
        let p = preset(r#"{"emitter":[{"name":"sphererandom","distancemax":100,"directions":"1 1 1","sign":"0 0 1"}]}"#);
        let mut rng = seed(1, 7);
        let at: Vec<Vec3> = (0..64).map(|_| emitter_sample(&p.emitter[0], &mut rng).0).collect();
        assert!(at.iter().all(|at| at.z >= 0.0) && at.iter().any(|at| at.x < 0.0));
    }

    #[test]
    fn a_sign_other_than_one_names_no_side() {
        let p = preset(r#"{"emitter":[{"name":"sphererandom","distancemax":100,"directions":"1 1 1","sign":"10 10 -1"}]}"#);
        let mut rng = seed(1, 7);
        let at: Vec<Vec3> = (0..64).map(|_| emitter_sample(&p.emitter[0], &mut rng).0).collect();
        assert!(at.iter().any(|at| at.x < 0.0) && at.iter().any(|at| at.y < 0.0) && at.iter().all(|at| at.z <= 0.0));
        assert!(at.iter().all(|at| at.length() < 100.1), "and stretches nothing");
    }

    #[test]
    fn a_box_that_gives_no_size_is_not_a_point() {
        let p = preset(r#"{"emitter":[{"name":"boxrandom","directions":"1 5 0"}]}"#);
        let mut rng = seed(1, 7);
        let at: Vec<Vec3> = (0..64).map(|_| emitter_sample(&p.emitter[0], &mut rng).0).collect();
        let reach = at.iter().fold(Vec3::ZERO, |most, at| most.max(at.abs()));
        assert!((200.0..=256.0).contains(&reach.x) && (1000.0..=1280.0).contains(&reach.y) && reach.z == 0.0, "{reach}");
    }

    #[test]
    fn an_emitter_direction_mask_flattens_the_sphere() {
        // `"1 0.2 0"` is a flat horizontal band; ignoring it emits a circle.
        let p = preset(r#"{"emitter":[{"name":"sphererandom","distancemax":100,"directions":"1 0.2 0","rate":1}]}"#);
        let mut rng = seed(1, 7);
        let mut widest: f32 = 0.0;
        let mut tallest: f32 = 0.0;
        for _ in 0..256 {
            let at = emitter_sample(&p.emitter[0], &mut rng).0;
            widest = widest.max(at.x.abs());
            tallest = tallest.max(at.y.abs());
        }
        assert!(tallest < widest * 0.5, "band was {widest} x {tallest}");
    }

    #[test]
    fn a_colour_ramp_reads_zero_to_one_not_zero_to_255() {
        let p = preset(r#"{"operator":[{"name":"colorchange","startvalue":"1 0 0","endvalue":"1 1 0"}]}"#);
        let Operator::ColorChange { startvalue, endvalue, .. } = &p.operator[0] else {
            panic!("expected a colorchange operator");
        };
        assert!((startvalue.x - 1.0).abs() < f32::EPSILON);
        assert!((endvalue.y - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn unknown_variants_fall_back_rather_than_failing() {
        // All three are real Wallpaper Engine elements we do not simulate —
        // they are in its own `particleelementpreviews` tree — so this is the
        // shape a preset we have not caught up with actually has.
        let p = preset(
            r#"{"emitter":[{"name":"layerimage","rate":1}],
                "operator":[{"name":"boids","cohesionfactor":4}],
                "initializer":[{"name":"hsvcolorrandom","huesteps":6}]}"#,
        );
        assert!(matches!(p.emitter[0], Emitter::Unknown));
        assert!(matches!(p.operator[0], Operator::Unknown));
        assert!(matches!(p.initializer[0], Initializer::Unknown));
    }

    fn alive_at(em: &Emission, time: f32, lifetime: f32) -> Vec<u64> {
        emitted(em, time, 0.0, lifetime, |_| lifetime).iter().map(|born| born.n).collect()
    }

    #[test]
    fn a_system_holds_what_it_emitted_within_a_lifetime() {
        let em = Emission { rate: 10.0, maxcount: 40, burst: 0, began: 0.0, full: false };
        assert!(alive_at(&em, -1.0, 2.0).is_empty(), "nothing before it began");
        assert_eq!(alive_at(&em, 0.95, 2.0), (0..=9).collect::<Vec<_>>());
        assert_eq!(alive_at(&em, 5.05, 2.0), (31..=50).collect::<Vec<_>>());
        // Begun two seconds before the scene, it opens with those two seconds' particles, at every age.
        assert_eq!(alive_at(&Emission { began: -2.0, ..em }, 0.05, 2.0).len(), 20);
    }

    #[test]
    fn a_burst_is_all_born_at_once_and_only_once() {
        let em = Emission { rate: 1e-9, maxcount: 8, burst: 8, began: 1.0, full: false };
        assert_eq!(alive_at(&em, 1.0, 0.5), (0..8).collect::<Vec<_>>());
        assert!(alive_at(&em, 1.6, 0.5).is_empty());
        // A second after they died they still answer to a window that long.
        assert_eq!(emitted(&em, 2.4, 1.0, 0.5, |_| 0.5).len(), 8);
        // With a rate as well, the rate goes on from the burst.
        assert_eq!(alive_at(&Emission { rate: 2.0, burst: 3, ..em }, 2.1, 5.0), (0..5).collect::<Vec<_>>());
    }

    /// A frame resumed from the cache must land exactly where integrating from birth does, so a live frame
    /// and a `SIMULATE_TIME` dump of the same moment agree.
    #[test]
    fn resuming_a_particle_matches_integrating_it_from_birth() {
        let drifting = preset(
            r#"{"emitter":[{"name":"sphererandom","rate":10,"distancemax":64}],
                "initializer":[{"name":"lifetimerandom","min":30,"max":30},{"name":"velocityrandom","min":"-50 -50 0","max":"50 50 0"}],
                "operator":[{"name":"movement","gravity":"0 -40 0","drag":0.5},{"name":"turbulence","speedmin":200,"speedmax":400,"scale":0.01}],
                "maxcount":10}"#,
        );
        let flow = Perlin::new(7);
        let rolled = roll(&drifting, &drifting.emitter[0], seed(7, 3));
        let (cold, _) = integrate_stepped(&drifting, &rolled, &flow, &NO_CONTROL_POINTS, 1.0, 12.345, None);
        let mut resume: Option<Resume> = None;
        for age in [0.01, 1.0, 1.5, 7.77, 12.0] {
            resume = integrate_stepped(&drifting, &rolled, &flow, &NO_CONTROL_POINTS, 1.0, age, resume.as_ref()).1;
        }
        let (warm, _) = integrate_stepped(&drifting, &rolled, &flow, &NO_CONTROL_POINTS, 1.0, 12.345, resume.as_ref());
        assert_eq!((cold.pos, cold.vel, cold.rotation), (warm.pos, warm.vel, warm.rotation));
    }

    /// 3354366708's star trails: every star turns by a like angle, whatever its distance, and its trail is where it was
    /// over the last `length` seconds, on the disc a sphere emitter fills when it names no `directions`.
    #[test]
    fn a_vortex_draws_star_trails() {
        let stars = preset(
            r#"{"emitter":[{"name":"sphererandom","distancemax":1600,"rate":500}],
                "initializer":[{"name":"lifetimerandom","min":300,"max":300}],
                "operator":[{"name":"movement","drag":5},
                    {"name":"vortex","distanceinner":0,"distanceouter":7000,"speedinner":0,"speedouter":-500}],
                "renderer":[{"name":"ropetrail","length":30,"segments":16}],"maxcount":10}"#,
        );
        let flow = Perlin::new(7);
        for n in 0..6 {
            let star = roll(&stars, &stars.emitter[0], seed(7, n));
            assert!(star.start.z.abs() < 1e-6);
            let (seen, resume) = integrate_stepped(&stars, &star, &flow, &NO_CONTROL_POINTS, 1.0, 100.3, None);
            let (first, last) = (seen.trail[0].truncate(), seen.trail[seen.trail.len() - 1].truncate());
            assert_eq!((seen.trail.len(), last), (18, seen.pos.truncate()));
            let turned = last.angle_to(first);
            assert!((0.35..0.5).contains(&turned), "turned {turned} clockwise");
            // Resumed a frame later, it is the same trail.
            let (warm, _) = integrate_stepped(&stars, &star, &flow, &NO_CONTROL_POINTS, 1.0, 101.7, resume.as_ref());
            let (cold, _) = integrate_stepped(&stars, &star, &flow, &NO_CONTROL_POINTS, 1.0, 101.7, None);
            assert_eq!(warm.trail, cold.trail);
        }
    }

    #[test]
    fn a_tint_is_worn_twice_where_colorrandom_names_one_end() {
        let tint = Vec3::new(0.5, 0.25, 1.0);
        let worn = |color: &str| {
            let p = preset(&format!(r#"{{"emitter":[{{"name":"sphererandom"}}],"initializer":[{{"name":"colorrandom",{color}}}]}}"#));
            let rolled = roll(&p, &p.emitter[0], seed(3, 4));
            simulate(&p, &rolled, &Perlin::new(1), &NO_CONTROL_POINTS, 1.0, 0.5, MAX_STEPS, Some(tint)).color
        };
        assert_eq!(worn(r#""min":"255 255 255""#), tint * tint);
        assert_eq!(worn(r#""min":"0 0 0","max":"255 255 255""#), tint);
    }

    /// A full system stops emitting until a particle dies, however fast its emitter asks to run. Recycling a slot
    /// every `maxcount / rate` seconds gave `birds` 0.375 s each — no bird ever left its emission sphere.
    #[test]
    fn a_full_system_keeps_each_particle_its_whole_life() {
        let birds = preset(
            r#"{"emitter":[{"name":"sphererandom","rate":100,"distancemax":64}],
                "initializer":[{"name":"lifetimerandom","min":10,"max":40}],
                "maxcount":30}"#,
        );
        let over = InstanceOverride { rate: 0.8, ..InstanceOverride::default() };
        let em = emission(&birds, &birds.emitter[0], &over, 0.0);
        assert!(em.full);
        let life = |n| lifetime(&birds, &over, 5, n);
        // The flock is all there within half a second of the first bird, not a whole lifetime later.
        assert_eq!(emitted(&em, 0.4, 0.0, 40.0, life).len(), 30);
        for slot in 0..30 {
            let at = |time| slot_lives(&em, slot, time, 0.0, life)[0];
            let bird = at(0.4);
            assert_eq!(at(bird.death() - 0.01).n, bird.n, "cut short");
            assert_eq!(at(bird.death() + 0.01).n, bird.n + 30, "the slot refills when its bird dies");
            assert_eq!(slot_lives(&em, slot, bird.death() + 0.01, 1.0, life).len(), 2, "the dead one, and the next");
            // Long after its eighth life the slot still holds a bird that is alive.
            assert!(at(5000.0).birth <= 5000.0 && at(5000.0).death() > 5000.0, "slot {slot}");
        }
    }

    /// An emitter that is slower than its slots free up is left alone.
    #[test]
    fn a_system_that_is_never_full_keeps_its_asked_rate() {
        let p = preset(
            r#"{"emitter":[{"name":"boxrandom","rate":2}],
                "initializer":[{"name":"lifetimerandom","min":1,"max":3}],
                "maxcount":100}"#,
        );
        let em = emission(&p, &p.emitter[0], &InstanceOverride::default(), 0.0);
        assert!((em.rate - 2.0).abs() < 1e-4, "rate {}", em.rate);
    }

    #[test]
    fn an_instance_override_replaces_the_preset_s_own_control_point() {
        let p = preset(
            r#"{"emitter":[{"name":"boxrandom","rate":1}],
                "controlpoint":[{"id":0,"offset":"0 0 0","flags":0},
                                {"id":1,"offset":"1500 0 0","flags":0}],
                "maxcount":4}"#,
        );
        let mut place = test_placement();
        place.overrides.controlpoints[1] = Some(model::Vec3 { x: 4118.0, y: 170.0, z: 0.0 });
        let points = control_points(&p, &place);
        assert_eq!(points[0], Some(Vec3::ZERO));
        assert_eq!(points[1], Some(Vec3::new(4118.0, 170.0, 0.0)), "the override wins");
        assert_eq!(points[2], None, "a point the preset never declared stays absent");
    }

    fn test_placement() -> Placement {
        Placement {
            origin_px: Vec2::ZERO,
            depth: 0.0,
            turn: Turn::new(model::Vec3::default(), model::Vec3::splat(1.0)),
            eye: 1000.0,
            perspective: false,
            spatial: false,
            px_per_unit: 1.0,
            canvas_px: (16, 16),
            tint: Vec3::ONE,
            alpha: 1.0,
            overrides: InstanceOverride::default(),
            seed: 0,
            max_sim_steps: MAX_STEPS,
        }
    }

    /// A splash lands where its drop did, and a firework bursts where its rocket died.
    #[test]
    fn event_children_start_where_a_particle_is_born_or_dies() {
        let parent = |event: &str| {
            let json = format!(
                r#"{{"emitter":[{{"name":"boxrandom","rate":0,"instantaneous":1,"origin":"10 0 0","distancemax":0}}],
                    "initializer":[{{"name":"lifetimerandom","min":1,"max":1}},{{"name":"sizerandom","min":0,"max":0}},{{"name":"velocityrandom","min":"50 0 0","max":"50 0 0"}}],
                    "operator":[{{"name":"movement"}}],
                    "children":[{{"name":"splash","type":"{event}","scale":"0.5 0.5 0.5"}}],"maxcount":1}}"#
            );
            sheeted(&json, 1)
        };
        let splash = r#"{"emitter":[{"name":"boxrandom","rate":0,"instantaneous":2,"distancemax":0}],
            "initializer":[{"name":"lifetimerandom","min":0.5,"max":0.5},{"name":"sizerandom","min":8,"max":8}],"maxcount":2}"#;
        let splashes = |event: &str, time: f32| {
            let presets = HashMap::from([("root".to_string(), parent(event)), ("splash".to_string(), sheeted(splash, 1))]);
            let table = sprite_table(&presets);
            let list = build_draw_list(&presets, &table, "root", &test_placement(), time, None).unwrap();
            list.items.iter().filter(|item| item.shape.right.length() > 0.0).map(|item| item.shape).collect::<Vec<_>>()
        };
        let born = splashes("eventspawn", 0.2);
        assert_eq!(born.len(), 2);
        assert!(near(born[0].center, Vec2::new(10.0, 0.0)), "{:?}", born[0]);
        // Half of what 8 units across draw, for the child's own scale.
        assert!((born[0].right.length() - 0.5 * 4.0 / SIZE_DIVISOR).abs() < 1e-3, "{:?}", born[0]);
        assert!(splashes("eventspawn", 0.7).is_empty(), "the splash is over");
        assert!(splashes("eventdeath", 0.9).is_empty(), "nothing has died");
        let died = splashes("eventdeath", 1.2);
        assert_eq!(died.len(), 2);
        assert!(near(died[0].center, Vec2::new(60.0, 0.0)), "{:?}", died[0]);
        assert!(splashes("eventdeath", 1.7).is_empty());
    }

    #[test]
    fn simulation_is_deterministic() {
        let p = preset(
            r#"{"emitter":[{"name":"sphererandom","distancemax":100,"rate":5}],
                "initializer":[{"name":"lifetimerandom","min":10,"max":10},
                               {"name":"turbulentvelocityrandom","scale":0.1}],
                "operator":[{"name":"movement","drag":0.5},
                            {"name":"turbulence","scale":0.01,"speedmin":30,"speedmax":50}],
                "maxcount":16}"#,
        );
        let flow = Perlin::new(7);
        let cps = &NO_CONTROL_POINTS;
        let a = simulate(&p, &roll(&p, &p.emitter[0], seed(3, 4)), &flow, cps, 1.0, 2.5, MAX_STEPS, None);
        let b = simulate(&p, &roll(&p, &p.emitter[0], seed(3, 4)), &flow, cps, 1.0, 2.5, MAX_STEPS, None);
        assert_eq!(a.pos, b.pos);
        assert_eq!(a.alpha, b.alpha);
    }

    #[test]
    fn alphafade_ramps_in_and_out() {
        let p = preset(
            r#"{"emitter":[{"name":"boxrandom","rate":1}],
                "initializer":[{"name":"lifetimerandom","min":10,"max":10}],
                "operator":[{"name":"alphafade","fadeintime":0.1,"fadeouttime":0.8}],
                "maxcount":4}"#,
        );
        let flow = Perlin::new(0);
        let r = roll(&p, &p.emitter[0], seed(0, 0));
        let cps = &NO_CONTROL_POINTS;
        let early = simulate(&p, &r, &flow, cps, 1.0, 0.5, MAX_STEPS, None).alpha; // half way through fade-in
        let mid = simulate(&p, &r, &flow, cps, 1.0, 5.0, MAX_STEPS, None).alpha; // fully faded in, not yet out
        let late = simulate(&p, &r, &flow, cps, 1.0, 9.0, MAX_STEPS, None).alpha; // half way through fade-out
        assert!(early < mid, "{early} !< {mid}");
        assert!(late < mid, "{late} !< {mid}");
        assert!((mid - r.alpha).abs() < 1e-6);
    }

    /// A preset holding a sheet of `cells` blank cells.
    fn sheeted(json: &str, cells: usize) -> Preset {
        let mut p = preset(json);
        let frames: Vec<_> = (0..cells)
            .map(|_| Pixmap::new(4, 4).expect("a 4x4 pixmap always allocates"))
            .collect();
        p.sprite = Some(sprite::Sprite { cells: vec![[0.0, 0.0, 1.0, 1.0]; frames.len()], frames });
        p
    }

    #[test]
    fn a_sheet_plays_sequencemultiplier_times_in_a_life() {
        // `birds.json`'s own numbers: sixteen cells played thirty times.
        let p = sheeted(r#"{"emitter":[{"name":"boxrandom","rate":1}],"sequencemultiplier":30}"#, 16);
        let cells = |through| sheet_cells(&p, 16, through, 0, 0);
        assert_eq!(cells(0.0).0, 0);
        // A thirtieth of a life is one whole cycle, and half way through it is cell 8.
        assert_eq!(cells(1.0 / 30.0 / 2.0).0, 8);
        assert!((0..16u8).map(|i| cells((f32::from(i) + 0.5) / 480.0).0).eq(0..16));
        // Between two cells it shows both, and the last one fades into nothing.
        let (first, second, mix) = cells(3.25 / 480.0);
        assert!((first, second) == (3, 4) && (mix - 0.25).abs() < 1e-3);
        let (first, second, _) = cells(15.5 / 480.0);
        assert_eq!((first, second), (15, 15));
    }

    #[test]
    fn a_sheet_can_ask_to_cut_between_its_frames() {
        let p = sheeted(r#"{"emitter":[{"name":"boxrandom","rate":1}],"flags":2}"#, 16);
        let (first, second, mix) = sheet_cells(&p, 16, 3.25 / 16.0, 0, 0);
        assert!((first, second) == (3, 3) && mix == 0.0);
    }

    #[test]
    fn randomframe_freezes_each_particle_on_a_cell_of_its_own() {
        let p = sheeted(r#"{"emitter":[{"name":"boxrandom","rate":1}],"animationmode":"randomframe"}"#, 5);
        // Same particle, different ages: the cell must not move.
        assert_eq!(sheet_cells(&p, 5, 0.0, 9, 3), sheet_cells(&p, 5, 0.75, 9, 3));
        // And a hundred particles must not all land on the same cell.
        let cells: std::collections::HashSet<usize> = (0..100).map(|n| sheet_cells(&p, 5, 0.5, 9, n).0).collect();
        assert!(cells.len() >= 4, "only {} distinct cells", cells.len());
    }

    #[test]
    fn a_still_sprite_stays_on_its_only_cell() {
        let p = sheeted(r#"{"emitter":[{"name":"boxrandom","rate":1}],"sequencemultiplier":30}"#, 1);
        assert_eq!(sheet_cells(&p, 1, 0.4, 0, 0), (0, 0, 0.0));
    }

    /// 3307673833's circle turns slowly by a `speed` of 0.18.
    #[test]
    fn speed_slows_a_spin_too() {
        let p = preset(r#"{"emitter":[{"name":"sphererandom","rate":1}],"operator":[{"name":"angularmovement"}],
                "initializer":[{"name":"angularvelocityrandom","min":"0 0 2.5","max":"0 0 2.5"}]}"#);
        let r = roll(&p, &p.emitter[0], seed(0, 0));
        let live = simulate(&p, &r, &Perlin::new(1), &NO_CONTROL_POINTS, 0.18, 2.0, MAX_STEPS, None);
        assert!((live.rotation.z.abs() - 2.5 * 0.18 * 2.0).abs() < 1e-3, "{}", live.rotation);
    }

    /// An object's `rate` plays the whole system faster or slower, and moving it does not make the system jump.
    #[test]
    fn a_rate_is_how_fast_a_system_plays() {
        let mut cache = SimCache::default();
        assert!((cache.played(2.0, 4.5) - 9.0).abs() < 1e-4);
        assert!((cache.played(4.0, 4.5) - 18.0).abs() < 1e-4);
        assert!((cache.played(5.0, 1.0) - 22.5).abs() < 1e-4, "it got here at the old rate");
        assert!((cache.played(6.0, 1.0) - 23.5).abs() < 1e-4);
    }
}
