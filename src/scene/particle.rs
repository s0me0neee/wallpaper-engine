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
use crate::audio::Levels;
use crate::pkg::Archive;
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Vec2, Vec3};
use image::RgbaImage;
use noise::{NoiseFn, Perlin};
use rayon::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64Mcg;
use serde::{Deserialize, Deserializer, de};
use serde_json::Value;
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;
use std::sync::Arc;
use super::{simplex, sprite};
use tiny_skia::{
    BlendMode, FilterQuality, Paint, Pattern, Pixmap, PremultipliedColorU8, Rect, SpreadMode, Transform,
};

/// What a random initializer draws between when it leaves a bound out: Wallpaper Engine omits a field that still holds
/// its default, and these are the defaults, read off a native recording of two dozen particles of each kind with one
/// bound, the other or neither (plan.md §4.42). So `{"min": 20}` on a size is anything from 20 to 50, not 20.
const SIZE_BOUNDS: (f32, f32) = (5.0, 50.0);
const ALPHA_BOUNDS: (f32, f32) = (0.05, 1.0);
const COLOR_BOUNDS: (model::Vec3, model::Vec3) = (model::Vec3::splat(0.0), model::Vec3::splat(255.0));
const VELOCITY_BOUNDS: (model::Vec3, model::Vec3) =
    (model::Vec3 { x: -32.0, y: -32.0, z: 0.0 }, model::Vec3 { x: 32.0, y: 32.0, z: 0.0 });

fn or_default<T>(min: Option<T>, max: Option<T>, default: (T, T)) -> (T, T) {
    (min.unwrap_or(default.0), max.unwrap_or(default.1))
}

/// A lifetime's bounds, the one kind not recorded: every preset of the library names both.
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
    /// A preset that has no such key is drawn as plain sprites (1842862286's shafts of light, 3035951916's snow); one with an
    /// empty list shows nothing of itself.
    #[serde(default = "plain_sprites")]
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
    /// How many of it an event keeps running at once. An event that finds them all running starts nothing.
    #[serde(default)]
    maxcount: Option<f32>,
}

/// What of a parent's particle starts a child system.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Event {
    Follow,
    Spawn,
    Death,
}

impl Child {
    /// What starts it; nothing does one that runs beside its parent.
    fn event(&self) -> Option<Event> {
        match self.r#type.as_deref() {
            Some("eventfollow") => Some(Event::Follow),
            Some("eventspawn") => Some(Event::Spawn),
            Some("eventdeath") => Some(Event::Death),
            _ => None,
        }
    }

    /// Its placement when it starts at `at`, a point of its parent system's space.
    fn place(&self, parent: &Placement, at: Vec3) -> Placement {
        let own = Turn::new(self.angles.unwrap_or_default(), self.scale.unwrap_or(model::Vec3::splat(1.0)));
        let origin = parent.world(at + self.origin.map_or(Vec3::ZERO, xyz));
        Placement {
            origin_px: origin.truncate(),
            depth: origin.z / parent.px_per_unit.max(1e-6),
            turn: Turn { space: parent.turn.space * own.space },
            ..parent.clone()
        }
    }
}

/// A named point the operators can steer particles toward.
///
/// `offset` is local to the system. `flags` bit 0 links the point to the pointer, and bit 1 makes the offset a place in the
/// scene.
#[derive(Debug, Deserialize)]
struct ControlPoint {
    #[serde(default)]
    id: usize,
    #[serde(default)]
    offset: model::Vec3,
    #[serde(default)]
    flags: i64,
}

/// Ties an emitter's rate, or an operator's strength, to what the machine is playing. In silence such an element does nothing:
/// 3450697231's red `reactive Stars` are not there in a muted capture.
#[derive(Debug, Clone, Copy, Deserialize)]
struct Reacts {
    /// Which side: 1 the left, 2 the right, 3 both; 0 is not at all.
    #[serde(default, rename = "audioprocessingmode")]
    mode: u32,
    /// How loud those of the 16 bands have to be for it to begin, and how loud for all of it.
    #[serde(default = "any_loudness", rename = "audioprocessingbounds")]
    bounds: model::Vec3,
    #[serde(default = "one", rename = "audioprocessingexponent")]
    exponent: f32,
    #[serde(default, rename = "audioprocessingfrequencystart")]
    from: f32,
    #[serde(default = "highest_band", rename = "audioprocessingfrequencyend")]
    to: f32,
}

/// Presets write out every other pair, 0.5 to 1 among them, which is what an effect's bounds are left at.
fn any_loudness() -> model::Vec3 {
    model::Vec3 { x: 0.0, y: 1.0, z: 0.0 }
}

fn highest_band() -> f32 {
    15.0
}

impl Reacts {
    fn waits(&self) -> bool {
        self.mode != 0
    }

    /// How much of its strength an element has just now, worked out as WE's effects do (`CreateAudioResponse`).
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss, reason = "a band's number, clamped to 15")]
    fn strength(&self, heard: Option<&Levels>) -> f32 {
        if !self.waits() {
            return 1.0;
        }
        let Some(heard) = heard else { return 0.0 };
        let [from, to] = [self.from, self.to].map(|band| band.clamp(0.0, 15.0) as usize);
        let mean = |side: usize| {
            let bands = heard.bands(side, 16);
            let bands = bands.get(from..=to.max(from)).unwrap_or_default();
            bands.iter().sum::<f32>() / bands.len().max(1) as f32
        };
        let loud = match self.mode {
            1 => mean(0),
            2 => mean(1),
            _ => f32::midpoint(mean(0), mean(1)),
        };
        let share = ((loud - self.bounds.x) / (self.bounds.y - self.bounds.x).max(1e-4)).clamp(0.0, 1.0);
        (share * share * (3.0 - 2.0 * share)).powf(self.exponent).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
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
        #[serde(default = "emitter_reach")]
        distancemax: model::Vec3,
        #[serde(default = "in_plane")]
        directions: model::Vec3,
        /// Per axis, which side of the origin to stay on: `0 0 1` puts the snow between the canvas and the viewer. Any size
        /// of number says it, and stretches nothing: `10 10 0` fills the upper right quarter.
        #[serde(default)]
        sign: model::Vec3,
        /// How fast a particle leaves the middle, outwards from where it starts.
        #[serde(default)]
        speedmin: f32,
        #[serde(default)]
        speedmax: f32,
        #[serde(default = "emitter_rate")]
        rate: f32,
        #[serde(default)]
        instantaneous: f32,
        /// The control point it sits at.
        #[serde(default)]
        controlpoint: usize,
        #[serde(flatten)]
        sound: Reacts,
    },
    BoxRandom {
        #[serde(default)]
        origin: model::Vec3,
        /// The half sides of a hole in the box, each axis on its own.
        #[serde(default)]
        distancemin: model::Vec3,
        #[serde(default = "emitter_reach")]
        distancemax: model::Vec3,
        #[serde(default = "vec3_one")]
        directions: model::Vec3,
        /// As a sphere's.
        #[serde(default)]
        speedmin: f32,
        #[serde(default)]
        speedmax: f32,
        #[serde(default = "emitter_rate")]
        rate: f32,
        #[serde(default)]
        instantaneous: f32,
        /// The control point it sits at.
        #[serde(default)]
        controlpoint: usize,
        #[serde(flatten)]
        sound: Reacts,
    },
    #[serde(other)]
    Unknown,
}

impl Emitter {
    /// Where its control point has it; nowhere if that is the pointer, and there is none.
    fn stands(&self, points: &ControlPoints) -> Option<Vec3> {
        match self {
            Emitter::SphereRandom { controlpoint, .. } | Emitter::BoxRandom { controlpoint, .. } => {
                points.get(*controlpoint).copied().unwrap_or(Some(Vec3::ZERO))
            }
            Emitter::Unknown => Some(Vec3::ZERO),
        }
    }
}

/// An emitter's `distancemax` when it names none, a box's to each side and a sphere's radius (recorded, plan.md §4.42).
fn emitter_reach() -> model::Vec3 {
    model::Vec3::splat(256.0)
}

/// A sphere emitter naming no `directions` fills a disc.
fn in_plane() -> model::Vec3 {
    model::Vec3 { x: 1.0, y: 1.0, z: 0.0 }
}

impl Emitter {
    /// What it waits for, if that is sound: it then emits as that comes, and by no timetable (`Reacting`).
    fn reacts(&self) -> Option<&Reacts> {
        match self {
            Emitter::SphereRandom { sound, .. } | Emitter::BoxRandom { sound, .. } => Some(sound).filter(|sound| sound.waits()),
            Emitter::Unknown => None,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
/// Every `*random` initializer's bounds are optional, because Wallpaper Engine omits a field that still holds its default
/// (`SIZE_BOUNDS` and its neighbours). Two of one kind multiply, but for velocities, which add.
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
        #[serde(default = "one")]
        exponent: f32,
    },
    /// One of `huesteps` hues, and any saturation and value between the bounds. The defaults are WE's, recorded.
    HsvColorRandom {
        #[serde(default)]
        huemin: f32,
        #[serde(default = "one")]
        huemax: f32,
        #[serde(default = "default_hue_steps")]
        huesteps: u32,
        #[serde(default = "half")]
        saturationmin: f32,
        #[serde(default = "one")]
        saturationmax: f32,
        #[serde(default = "half")]
        valuemin: f32,
        #[serde(default = "one")]
        valuemax: f32,
    },
    /// One of these colours.
    ColorList {
        #[serde(default)]
        colors: Vec<model::Vec3>,
    },
    VelocityRandom {
        #[serde(default)]
        min: Option<model::Vec3>,
        #[serde(default)]
        max: Option<model::Vec3>,
        #[serde(default = "one")]
        exponent: f32,
    },
    /// Sets each particle on a circle round a control point, as far off it as its emitter put it: the first above it, and
    /// `count` to a turn from there, clockwise. The speeds are along its own way round (x) and out (y).
    MapSequenceAroundControlPoint {
        #[serde(default = "sequence_count")]
        count: f32,
        /// The part of the turn used.
        #[serde(default)]
        bounds: Option<Span>,
        #[serde(default)]
        controlpoint: usize,
        #[serde(default)]
        limitbehavior: Limit,
        #[serde(default)]
        speedmin: model::Vec3,
        #[serde(default)]
        speedmax: model::Vec3,
    },
    /// Sets each particle on the line between two control points, `count` from end to end, off it as its emitter has it.
    MapSequenceBetweenControlPoints {
        #[serde(default = "sequence_count")]
        count: f32,
        #[serde(default)]
        controlpointstart: usize,
        #[serde(default = "second_point")]
        controlpointend: usize,
        #[serde(default)]
        limitbehavior: Limit,
        /// What dwindles towards both ends: 1 how far off the line, 2 the velocity, 4 the size.
        #[serde(default)]
        flags: u32,
    },
    /// A launch whose way wanders with time, in the canvas's plane: `offset` radians off straight up, and past that by up
    /// to `scale` half turns, as `simplex::noise1` has it when the particle is born. Every particle born at one moment
    /// leaves the same way but for its `phase`, so petals and embers come in streams; and `timescale` 0 is a straight one.
    TurbulentVelocityRandom {
        #[serde(default = "one")]
        scale: f32,
        #[serde(default)]
        offset: f32,
        #[serde(default = "one")]
        timescale: f32,
        #[serde(default)]
        phasemin: f32,
        #[serde(default = "launch_phase_max")]
        phasemax: f32,
        #[serde(default = "launch_min")]
        speedmin: f32,
        #[serde(default = "launch_max")]
        speedmax: f32,
        #[serde(flatten)]
        sound: Reacts,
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
        #[serde(default, deserialize_with = "about_z")]
        min: Option<model::Vec3>,
        #[serde(default, deserialize_with = "about_z")]
        max: Option<model::Vec3>,
        #[serde(default = "one")]
        exponent: f32,
    },
    /// Initial spin about z, in radians per second. Bare in WE's own preview
    /// too, where it drives a bare `angularmovement`; the corpus writes
    /// `-1 .. 1` twice, which is the gentle spin such a default has to be.
    AngularVelocityRandom {
        #[serde(default, deserialize_with = "about_z")]
        min: Option<model::Vec3>,
        #[serde(default, deserialize_with = "about_z")]
        max: Option<model::Vec3>,
        #[serde(default = "one")]
        exponent: f32,
    },
    #[serde(other)]
    Unknown,
}

/// What a sequence does past its last place: start over, or come back the way it went.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Limit {
    Mirror,
    #[default]
    #[serde(other)]
    Repeat,
}

/// Two numbers, written `"0 1"`.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(try_from = "String")]
struct Span(f32, f32);

impl TryFrom<String> for Span {
    type Error = std::num::ParseFloatError;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        let mut parts = text.split_whitespace().map(str::parse::<f32>);
        Ok(Span(parts.next().unwrap_or(Ok(0.0))?, parts.next().unwrap_or(Ok(1.0))?))
    }
}

fn sequence_count() -> f32 {
    32.0
}

fn second_point() -> usize {
    1
}

/// A bare `rotationrandom` spans a whole turn.
const FULL_TURN: (f32, f32) = (0.0, TAU);

/// A bare `angularvelocityrandom` spans ±1 rad/s.
const DEFAULT_SPIN: (f32, f32) = (-1.0, 1.0);

/// An angular bound, where a single number is a turn about z and not about all three axes: `light_shafts_1` writes
/// -0.4 to -0.3, and WE's beams lean by just that (plan.md §4.51).
fn about_z<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<model::Vec3>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    let flat = value.is_number();
    let bound = Option::<model::Vec3>::deserialize(value).map_err(de::Error::custom)?;
    Ok(bound.map(|bound| if flat { model::Vec3 { x: 0.0, y: 0.0, ..bound } } else { bound }))
}

/// An angular initializer's draw about each axis, z first.
///
/// Both bounds absent means `default` about z — the one place the neutral-value rule
/// does not hold, because Wallpaper Engine's own element previews write these
/// two initializers bare and a preview cannot be a no-op. A named `min` alone
/// still pins both ends, and a named `max` alone still starts from zero.
fn angles_between(
    rng: &mut Pcg64Mcg,
    (min, max): (Option<model::Vec3>, Option<model::Vec3>),
    exponent: f32,
    default: (f32, f32),
) -> Vec3 {
    let (low, high) = match (min, max) {
        (None, None) => (Vec3::Z * default.0, Vec3::Z * default.1),
        (min, max) => (min.map_or(Vec3::ZERO, xyz), max.or(min).map_or(Vec3::ZERO, xyz)),
    };
    let z = rpow(rng, low.z, high.z, exponent);
    let mut tilt = |low: f32, high: f32| if low == 0.0 && high == 0.0 { 0.0 } else { rpow(rng, low, high, exponent) };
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
        /// Bit 0: `gravity` is the scene's way down, however the object is turned.
        #[serde(default)]
        flags: u32,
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
        #[serde(default)]
        phasemin: f32,
        #[serde(default = "full_turn")]
        phasemax: f32,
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
        /// In radians.
        #[serde(default)]
        phasemin: f32,
        #[serde(default = "full_turn")]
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
    /// A push of up to `speed` units/s² along each axis, as a flow field has it where the particle is (`simplex::flow`). It is
    /// one field for every system: in the system's own units, or the scene's for one in world space. `timescale` scrolls it
    /// by so many units a second, and each particle is up to `phasemax - phasemin` units further along it.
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
        #[serde(flatten)]
        sound: Reacts,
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
        /// The distance at which the pull is gone; it grows evenly from there to `scale` at the point.
        #[serde(default = "attract_reach")]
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
    /// A push round a control point, clockwise, of `speedinner` at `distanceinner` going over to `speedouter` at
    /// `distanceouter`.
    Vortex {
        #[serde(default)]
        controlpoint: usize,
        #[serde(default)]
        offset: model::Vec3,
        #[serde(default)]
        distanceinner: f32,
        #[serde(default = "one")]
        distanceouter: f32,
        #[serde(default)]
        speedinner: f32,
        #[serde(default)]
        speedouter: f32,
        #[serde(flatten)]
        sound: Reacts,
    },
    /// Angular acceleration about z, in radians per second squared.
    AngularMovement {
        #[serde(default)]
        force: model::Vec3,
        #[serde(default)]
        drag: f32,
    },
    /// Makes one number of a particle out of another at every step: here its velocity or speed out of its age, by way of a
    /// noise, which is how the drops of the stock rain on glass hesitate and run.
    RemapValue {
        #[serde(default)]
        input: RemapInput,
        #[serde(default)]
        inputrangemin: f32,
        #[serde(default = "one")]
        inputrangemax: f32,
        #[serde(default)]
        transformfunction: Wave,
        #[serde(default = "transform_scale")]
        transforminputscale: f32,
        #[serde(default)]
        output: RemapOutput,
        #[serde(default)]
        outputrangemin: model::Vec3,
        #[serde(default = "vec3_one")]
        outputrangemax: model::Vec3,
        #[serde(default)]
        operation: Operation,
        /// 3 holds the result between 0 and 1.
        #[serde(default)]
        flags: u32,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum RemapInput {
    #[default]
    LifetimeFraction,
    #[serde(alias = "runtime", alias = "layertime")]
    ParticleSystemTime,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum RemapOutput {
    Velocity,
    Speed,
    #[default]
    #[serde(other)]
    Unknown,
}

/// What `remapvalue` does with what it made; WE multiplies when none is named.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Operation {
    Remap,
    Add,
    Subtract,
    #[default]
    #[serde(other)]
    Multiply,
}

impl Operation {
    fn on(self, value: Vec3, by: Vec3) -> Vec3 {
        match self {
            Operation::Remap => by,
            Operation::Add => value + by,
            Operation::Subtract => value - by,
            Operation::Multiply => value * by,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Wave {
    Sine,
    Square,
    Triangle,
    Saw,
    SimplexNoise,
    FbmNoise,
    #[default]
    #[serde(other)]
    None,
}

impl Wave {
    /// 0 to 1 for an input already scaled, as recorded (plan.md §4.43). `row` tells one noise from another.
    fn on(self, input: f32, flow: &Perlin, row: f64) -> f32 {
        let noise = |finer: f64| flow.get([f64::from(input) * finer, row * finer]) as f32;
        match self {
            Wave::None => input,
            Wave::Sine => (1.0 - (input * PI).cos()) / 2.0,
            Wave::Square => f32::from(input.rem_euclid(1.0) >= 0.5),
            Wave::Triangle => 1.0 - (2.0 * input.rem_euclid(1.0) - 1.0).abs(),
            Wave::Saw => input.rem_euclid(1.0),
            Wave::SimplexNoise => (0.5 + 0.7 * noise(1.0)).clamp(0.0, 1.0),
            Wave::FbmNoise => (0.5 + 0.4 * (noise(1.0) + 0.5 * noise(2.0))).clamp(0.0, 1.0),
        }
    }
}

fn transform_scale() -> f32 {
    2.0
}

#[derive(Debug, Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
enum Renderer {
    Sprite {
        /// Bit 0 keeps the sprite's sides along the screen's, whatever its object's roll. Its `orientation` is then nothing.
        #[serde(default)]
        flags: u32,
    },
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
    /// seconds of history, kept as `segments` points the path is curved through, with `subdivision` more between two.
    /// The defaults are WE's, measured: with 16 segments for its 4 the shooting stars of 3497595750 trailed too far.
    RopeTrail {
        #[serde(default = "one")]
        length: f32,
        #[serde(default = "default_segments")]
        segments: u32,
        #[serde(default = "default_subdivision")]
        subdivision: u32,
    },
    /// One ribbon through all the system's particles, from each to the next: a mouse trail, a spark's bolt.
    Rope {
        #[serde(default = "default_subdivision")]
        subdivision: u32,
    },
    #[serde(other)]
    Unknown,
}

fn default_hue_steps() -> u32 {
    6
}

fn default_segments() -> u32 {
    4
}

fn default_subdivision() -> u32 {
    1
}

fn default_trail_length() -> f32 {
    0.05
}

fn default_trail_max() -> f32 {
    10.0
}

// What the two turbulences do with a value left out. 3778592720's embers name no launch speed and no flow scale, and
// climb as high and as many as in its capture with these; the flow's are recorded (plan.md §4.44).
fn launch_min() -> f32 {
    100.0
}

fn launch_max() -> f32 {
    250.0
}

fn launch_phase_max() -> f32 {
    0.1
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

fn full_turn() -> f32 {
    TAU
}

fn attract_reach() -> f32 {
    512.0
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

fn xyz(v: model::Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// How an object or a child system turns and scales what is inside it, y up and z towards the viewer.
#[derive(Debug, Clone, Copy)]
pub struct Turn {
    /// About all three axes. 3849031099 tilts its snow two thirds of the way to edge-on.
    space: Mat3,
}

impl Turn {
    /// Tilted about x, then y, then rolled about z, in radians: the other order leans 3849031099's rain the other way
    /// from its author's preview.
    pub fn new(angles: model::Vec3, scale: model::Vec3) -> Self {
        let turned = Mat3::from_rotation_z(angles.z) * Mat3::from_rotation_y(angles.y) * Mat3::from_rotation_x(angles.x);
        Turn { space: turned * Mat3::from_diagonal(xyz(scale)) }
    }

    /// The right, up and forward of a sprite, in the system's space. They are that space's own until it is tilted; then, or
    /// if it is to stay `upright`, the sprite faces the viewer: its right is what the space makes the screen's right, and
    /// its up stands on that and on the way to the viewer. Recorded corner by corner (plan.md §4.43).
    fn facing(&self, upright: bool) -> Mat3 {
        let tilted = self.space.z_axis.truncate().length() > 1e-4 * self.space.z_axis.length();
        if !(upright || tilted) || self.space.determinant().abs() < 1e-9 {
            return Mat3::IDENTITY;
        }
        let back = self.space.inverse();
        let (right, forward) = ((back * Vec3::X).normalize_or_zero(), (back * Vec3::Z).normalize_or_zero());
        Mat3::from_cols(right, forward.cross(right).normalize_or_zero(), forward)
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
    /// The scene's own origin, its bottom left corner, in output pixels.
    pub scene_px: Vec2,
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
    /// A scene of a version before 5 also multiplies a colour moved by the object's `colorn` by it (`Dye`).
    pub tints_twice: bool,
    /// The object's own, so that two layers of one preset differ: 3749558337 lays its splashes twice.
    pub seed: u64,
    /// Per-particle integration-step ceiling. `MAX_STEPS` for an exact still;
    /// the live simulator sets it lower to bound the per-frame cost.
    pub max_sim_steps: u32,
    /// Where the pointer is in the scene, in its units, y up. 38 of a 124-scene library have particles that come from it or
    /// keep away from it.
    pub pointer: Option<Vec2>,
    /// What the machine is playing, for particles that move with it; `None` in silence.
    pub heard: Option<Arc<Levels>>,
    /// What a script has had it emit beside its own (`emitParticles`): when in the scene's time, how many had been asked for
    /// before, and how many more.
    pub released: Arc<[(f32, u64, u32)]>,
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
    /// How far off the camera it is, in output pixels; endless without perspective.
    left: f32,
}

impl Placement {
    /// How far off the camera, in output pixels, a particle has to be to be seen.
    fn nearest(&self) -> f32 {
        self.px_per_unit * if self.spatial { self.eye * NEAREST_SHARE } else { NEAREST }
    }

    fn worn(&self, preset: &Preset) -> Worn {
        let dye = Dye::new(preset, self.overrides.colour().map(xyz), self.tints_twice);
        Worn { dye, size: self.overrides.size.max(0.0) }
    }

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
        self.turn = Turn { space: Mat3::from_mat4(seen) };
    }

    /// A point of the system's space (y up) in output pixels: image rows run down, z runs towards the viewer.
    fn world(&self, local: Vec3) -> Vec3 {
        self.origin_px.extend(self.depth * self.px_per_unit) + self.world_vector(local)
    }

    /// The same for a direction or an extent.
    fn world_vector(&self, local: Vec3) -> Vec3 {
        self.turn.space * local * Vec3::new(self.px_per_unit, -self.px_per_unit, self.px_per_unit)
    }

    /// A place in the scene, in the system's space.
    fn within(&self, place: Vec3) -> Vec3 {
        if self.turn.space.determinant().abs() < 1e-9 {
            return Vec3::ZERO;
        }
        let there = self.scene_px + place.truncate() * Vec2::new(1.0, -1.0) * self.px_per_unit - self.origin_px;
        self.turn.space.inverse() * Vec3::new(there.x / self.px_per_unit, -there.y / self.px_per_unit, place.z - self.depth)
    }

    /// Where a point of the system's space is seen, or `None` behind a perspective system's camera, which looks at the
    /// middle of the canvas. Tracked over ten seconds, 3448877775's flakes sway 24 to 138 units for a `scale` of 20 to
    /// 35, and the wide ones are the large, quick ones: they are nearer.
    fn see(&self, local: Vec3) -> Option<Seen> {
        let world = self.world(local);
        if !self.perspective {
            return Some(Seen { at: world.truncate(), larger: 1.0, slide: Vec2::ZERO, left: f32::INFINITY });
        }
        let (eye, left) = (self.eye * self.px_per_unit, self.left(world));
        if left <= self.nearest() {
            return None;
        }
        #[expect(clippy::cast_precision_loss, reason = "a canvas is a few thousand pixels a side")]
        let middle = Vec2::new(self.canvas_px.0 as f32, self.canvas_px.1 as f32) / 2.0;
        let off = (world.truncate() - middle) * (eye / left);
        Some(Seen { at: middle + off, larger: eye / left, slide: off / left, left })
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

    /// How far off the camera a point `world` put is, in output pixels.
    fn left(&self, world: Vec3) -> f32 {
        self.eye * self.px_per_unit - world.z
    }

    /// The parallelogram reaching `right` and `down` to either side of something `seen`, all in the system's space.
    fn lay(&self, seen: Seen, right: Vec3, down: Vec3, rows: (f32, f32)) -> Shape {
        let nearer = Vec2::new(self.world_vector(right).z, self.world_vector(down).z) / seen.left;
        let (right, down) = (self.see_vector(seen, right), self.see_vector(seen, down));
        Shape { center: seen.at, right, down, nearer, cut: self.nearest() / seen.left, rows, aspect: false }
    }

    /// How an extent of the system's space looks on something `seen`.
    fn see_vector(&self, seen: Seen, local: Vec3) -> Vec2 {
        let world = self.world_vector(local);
        world.truncate() * seen.larger + seen.slide * world.z
    }
}

/// How many units from the camera WE stops drawing particles, whatever the canvas and the lens: measured to a fifth of a
/// unit, on square sprites 5 to 10 units off. Up to there they are drawn in full, for all that `genericparticle` has a fade.
const NEAREST: f32 = 5.0;

/// The same for a scene laid out in space, which is a few units across: a share of the camera's distance.
const NEAREST_SHARE: f32 = 0.01;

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
    /// What sound adds to its velocity as it is born, all of it at the loudest.
    stirred: Vec<(Reacts, Vec3)>,
    /// When it was born, for what follows the scene's clock and not its own.
    birth: f32,
    osc_alpha_freq: f32,
    osc_alpha_phase: f32,
    osc_pos_freq: f32,
    /// Its own on each axis, though the frequency and the reach are one.
    osc_pos_phase: Vec3,
    osc_pos_amp: f32,
    osc_size_freq: f32,
    osc_size_phase: f32,
    osc_pos_mask: Vec3,
    rotation: Vec3,
    spin: Vec3,
    /// Its own part of a noise.
    row: f32,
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

/// A direction, any as likely as any other.
fn rand_unit(rng: &mut Pcg64Mcg) -> Vec3 {
    let away = rrange(rng, -1.0, 1.0);
    (Vec2::from_angle(frand(rng) * TAU) * (1.0 - away * away).sqrt()).extend(away)
}

/// Where a particle starts, and how fast its emitter launches it.
fn emitter_sample(emitter: &Emitter, rng: &mut Pcg64Mcg) -> (Vec3, Vec3) {
    let (origin, off, (slowest, fastest)) = match emitter {
        Emitter::SphereRandom { origin, distancemin, distancemax, directions, sign, speedmin, speedmax, .. } => {
            // Somewhere in a ball, pressed flat where `directions` says 0, and only then moved out past `distancemin`: a
            // disc is thicker in its middle than an even one, and a hole is round whatever `directions` are.
            let inside = rand_unit(rng) * frand(rng).cbrt() * xyz(*directions);
            let sided = |off: f32, sign: f32| if sign == 0.0 { off } else { off.abs() * sign.signum() };
            let inside = Vec3::new(sided(inside.x, sign.x), sided(inside.y, sign.y), sided(inside.z, sign.z));
            let radius = distancemin.x + (distancemax.x - distancemin.x) * inside.length();
            let way = inside.normalize_or_zero();
            // One that starts at the very middle still has a way to leave by.
            (origin, way * radius.max(1e-4), (*speedmin, *speedmax))
        }
        Emitter::BoxRandom { origin, distancemin, distancemax, directions, speedmin, speedmax, .. } => {
            let mut side = |from: f32, to: f32| {
                let off = rrange(rng, -1.0, 1.0);
                (from + (to - from) * off.abs()).copysign(off)
            };
            let (near, far) = (*distancemin, *distancemax);
            let off = Vec3::new(side(near.x, far.x), side(near.y, far.y), side(near.z, far.z));
            (origin, off * xyz(*directions), (*speedmin, *speedmax))
        }
        Emitter::Unknown => return (Vec3::ZERO, Vec3::ZERO),
    };
    let launch = if slowest == 0.0 && fastest == 0.0 { 0.0 } else { rrange(rng, slowest, fastest) };
    (xyz(*origin) + off, off.normalize_or_zero() * launch)
}

/// One roll of an initializer that colours particles.
fn birth_color(init: &Initializer, rng: &mut Pcg64Mcg, dye: &Dye) -> Vec3 {
    match init {
        Initializer::ColorRandom { min, max, exponent } => {
            // Somewhere between the two colours, not each channel on its own: snow from white to grey is never
            // green (3448877775, 3849031099).
            let (min, max) = or_default(*min, *max, COLOR_BOUNDS);
            dye.on(xyz(min) / 255.0).lerp(dye.on(xyz(max) / 255.0), rpow(rng, 0.0, 1.0, *exponent))
        }
        Initializer::HsvColorRandom { huemin, huemax, huesteps, saturationmin, saturationmax, valuemin, valuemax } => {
            let steps = (*huesteps).max(1) as f32;
            // Both ends count as steps, unless they are the same hue.
            let apart = if huemax - huemin >= 1.0 { steps } else { (steps - 1.0).max(1.0) };
            let hue = huemin + (huemax - huemin) * (frand(rng) * steps).floor().min(steps - 1.0) / apart;
            let (saturation, value) = (rrange(rng, *saturationmin, *saturationmax), rrange(rng, *valuemin, *valuemax));
            dye.on(from_hsv(Vec3::new(hue, saturation, value)))
        }
        Initializer::ColorList { colors } if !colors.is_empty() => {
            let at = (frand(rng) * colors.len() as f32) as usize;
            dye.on(xyz(colors[at.min(colors.len() - 1)]))
        }
        _ => Vec3::ONE,
    }
}

/// Roll a particle's birth state. The draw order is fixed given the preset, so
/// a given global index `n` always yields the same particle. `since` is how long its system has been emitting.
fn roll(preset: &Preset, emitter: &Emitter, mut rng: Pcg64Mcg, since: f32, dye: &Dye) -> Rolled {
    let (start, velocity) = emitter_sample(emitter, &mut rng);

    let mut r = Rolled {
        start,
        velocity,
        lifetime: 3.0,
        size: 1.0,
        alpha: 1.0,
        color: dye.over,
        turb_speed: 0.0,
        turb_phase: 0.0,
        stirred: Vec::new(),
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
        row: 0.0,
    };

    for init in &preset.initializer {
        match init {
            Initializer::LifeTimeRandom { min, max, exponent } => {
                let (low, high) = bounds(*min, *max, 1.0);
                r.lifetime = rpow(&mut rng, low, high, *exponent).max(0.01);
            }
            Initializer::SizeRandom { min, max, exponent } => {
                let (low, high) = or_default(*min, *max, SIZE_BOUNDS);
                r.size *= rpow(&mut rng, low, high, *exponent).max(0.0);
            }
            Initializer::AlphaRandom { min, max, exponent } => {
                let (low, high) = or_default(*min, *max, ALPHA_BOUNDS);
                r.alpha *= rpow(&mut rng, low, high, *exponent).clamp(0.0, 1.0);
            }
            Initializer::ColorRandom { .. } | Initializer::HsvColorRandom { .. } | Initializer::ColorList { .. } => {
                r.color *= birth_color(init, &mut rng, dye);
            }
            Initializer::VelocityRandom { min, max, exponent } => {
                let (min, max) = or_default(*min, *max, VELOCITY_BOUNDS);
                r.velocity += Vec3::new(
                    rpow(&mut rng, min.x, max.x, *exponent),
                    rpow(&mut rng, min.y, max.y, *exponent),
                    rpow(&mut rng, min.z, max.z, *exponent),
                );
            }
            Initializer::TurbulentVelocityRandom {
                scale,
                offset,
                timescale,
                phasemin,
                phasemax,
                speedmin,
                speedmax,
                sound,
            } => {
                let moment = (since + rrange(&mut rng, *phasemin, *phasemax)) * timescale;
                let turned = offset + scale * PI * simplex::noise1(moment);
                let launch = (Vec2::from_angle(turned + FRAC_PI_2) * rrange(&mut rng, *speedmin, *speedmax)).extend(0.0);
                if sound.waits() {
                    r.stirred.push((*sound, launch));
                } else {
                    r.velocity += launch;
                }
            }
            Initializer::RotationRandom { min, max, exponent } => {
                r.rotation = angles_between(&mut rng, (*min, *max), *exponent, FULL_TURN);
            }
            Initializer::AngularVelocityRandom { min, max, exponent } => {
                r.spin = angles_between(&mut rng, (*min, *max), *exponent, DEFAULT_SPIN);
            }
            // `arrange` has the sequences, which go by a particle's number.
            Initializer::MapSequenceAroundControlPoint { .. }
            | Initializer::MapSequenceBetweenControlPoints { .. }
            | Initializer::Unknown => {}
        }
    }

    roll_operators(preset, &mut rng, &mut r);
    r
}

/// What the operators keep of their own for each particle.
fn roll_operators(preset: &Preset, rng: &mut Pcg64Mcg, r: &mut Rolled) {
    for op in &preset.operator {
        match op {
            Operator::Turbulence { speedmin, speedmax, phasemin, phasemax, .. } => {
                r.turb_speed = rrange(rng, *speedmin, *speedmax);
                r.turb_phase = rrange(rng, 0.0, (phasemax - phasemin).max(0.0));
            }
            Operator::OscillateAlpha { frequencymin, frequencymax, phasemin, phasemax, .. } => {
                r.osc_alpha_freq = rrange(rng, *frequencymin, frequencymax.max(*frequencymin));
                r.osc_alpha_phase = rrange(rng, *phasemin, *phasemax);
            }
            Operator::RemapValue { .. } => r.row = rrange(rng, 0.0, 256.0),
            Operator::OscillatePosition { frequencymin, frequencymax, scalemin, scalemax, mask, phasemin, phasemax } => {
                r.osc_pos_freq = rrange(rng, *frequencymin, frequencymax.max(*frequencymin));
                r.osc_pos_amp = rrange(rng, *scalemin, *scalemax);
                // The height starts a turn ahead for each particle, by what drew its phase: under one fixed phase the
                // particles of a point still spread up and down it, and under a whole turn of them they trace an ∞.
                let along = frand(rng);
                let phase = phasemin + (phasemax - phasemin) * along;
                r.osc_pos_phase = Vec3::new(phase, phase + TAU * along, phase + 2.0 * TAU * along);
                r.osc_pos_mask = xyz(*mask);
            }
            Operator::OscillateSize { frequencymin, frequencymax, .. } => {
                r.osc_size_freq = rrange(rng, *frequencymin, frequencymax.max(*frequencymin));
                r.osc_size_phase = frand(rng) * TAU;
            }
            _ => {}
        }
    }
}

/// Where a sequence's `n`th particle stands, 0 to 1. `step` apart, the last place at 1 being one of them.
fn in_sequence(n: f32, step: f32, limit: Limit) -> f32 {
    let along = n * step;
    match limit {
        // What passes the end by a hair of rounding has not passed it.
        Limit::Repeat => along - (along - 1e-4).floor().max(0.0),
        Limit::Mirror => 1.0 - (along.rem_euclid(2.0) - 1.0).abs(),
    }
}

/// Put the `n`th particle of a system where its sequences have it.
fn arrange(preset: &Preset, points: &ControlPoints, n: u64, r: &mut Rolled, mut rng: Pcg64Mcg) {
    let at = |id: usize| points.get(id).copied().flatten().unwrap_or_default();
    // Far past any count, and a whole number of times round either way.
    let n = (n % 1_000_000) as f32;
    for init in &preset.initializer {
        match init {
            Initializer::MapSequenceAroundControlPoint { count, bounds, controlpoint, limitbehavior, speedmin, speedmax } => {
                let Span(from, to) = bounds.unwrap_or(Span(0.0, 1.0));
                let turned = (from + (to - from) * in_sequence(n, 1.0 / count.max(1e-3), *limitbehavior)) * TAU;
                let (out, along) = (Vec3::new(turned.sin(), turned.cos(), 0.0), Vec3::new(turned.cos(), -turned.sin(), 0.0));
                let center = at(*controlpoint);
                r.start = center + out * (r.start - center).length();
                let mut speed = |from: f32, to: f32| rrange(&mut rng, from, to);
                r.velocity += along * speed(speedmin.x, speedmax.x)
                    + out * speed(speedmin.y, speedmax.y)
                    + Vec3::Z * speed(speedmin.z, speedmax.z);
            }
            Initializer::MapSequenceBetweenControlPoints { count, controlpointstart, controlpointend, limitbehavior, flags } => {
                let gaps = (count.round() - 1.0).max(1.0);
                // Starting over, the first place follows the last one; coming back, the one before it does.
                let along = match limitbehavior {
                    Limit::Repeat => n.rem_euclid(gaps + 1.0) / gaps,
                    Limit::Mirror => in_sequence(n, 1.0 / gaps, Limit::Mirror),
                };
                let dwindle = |bit: u32| if flags & bit == 0 { 1.0 } else { 4.0 * along * (1.0 - along) };
                let first = at(*controlpointstart);
                // As far from its place as it was born from the first point, where an emitter stands unless told.
                r.start = first.lerp(at(*controlpointend), along) + (r.start - first) * dwindle(1);
                r.velocity *= dwindle(2);
                r.size *= dwindle(4);
            }
            _ => {}
        }
    }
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
    trail: Vec<(Vec3, f32)>,
}

/// Where the integration left a particle, before the display-only operators.
struct Integrated {
    pos: Vec3,
    vel: Vec3,
    rotation: Vec3,
    trail: Vec<(Vec3, f32)>,
}

/// Where each of the system's control points sits, in its own local space.
///
/// An instance override replaces the point outright and is given in scene
/// coordinates, so `compose` converts it to local before it gets here; the
/// preset's own offsets are already local.
type ControlPoints = [Option<Vec3>; model::CONTROL_POINTS];

/// Where a preset that says nothing of them has them: at the system's own origin.
const AT_ORIGIN: ControlPoints = [Some(Vec3::ZERO); model::CONTROL_POINTS];

fn control_points(preset: &Preset, place: &Placement, birth: Option<Mat3>) -> ControlPoints {
    let mut points = AT_ORIGIN;
    let mut flags = [0; model::CONTROL_POINTS];
    for point in preset.controlpoint.iter().filter(|point| point.id < model::CONTROL_POINTS) {
        points[point.id] = Some(xyz(point.offset));
        flags[point.id] = point.flags;
    }
    for (id, over) in place.overrides.controlpoints.iter().enumerate() {
        if let Some(offset) = over {
            points[id] = Some(xyz(*offset));
            // An object that places a point has it there, not at the pointer.
            flags[id] &= !1;
        }
    }
    // What a world-space system is born by is applied to its points as to all else that is its own; the pointer is not.
    let pointer = place.pointer.filter(|_| !place.spatial).map(|at| place.within(at.extend(0.0))).and_then(|at| match birth {
        Some(birth) => (birth.determinant().abs() > 1e-9).then(|| birth.inverse() * at),
        None => Some(at),
    });
    for (point, flags) in points.iter_mut().zip(flags) {
        *point = if flags & 1 != 0 { pointer } else { point.map(|at| if flags & 2 == 0 { at } else { place.within(at) }) };
    }
    points
}

/// What moves a system's particles besides their own velocity.
struct Forces {
    /// The noises of `remapvalue`.
    flow: Perlin,
    /// Where the system stands in the field of `turbulence`.
    home: Vec3,
    points: ControlPoints,
    /// The object's `speed`.
    speed: f32,
    /// The scene's directions in the system's space.
    level: Mat3,
    /// What the machine is playing.
    heard: Option<Arc<Levels>>,
}

impl Forces {
    #[cfg(test)]
    fn of(number: u32, speed: f32) -> Self {
        Forces { flow: Perlin::new(number), home: Vec3::ZERO, points: AT_ORIGIN, speed, level: Mat3::IDENTITY, heard: None }
    }
}

/// The path a `ropetrail` is drawn along: where the particle was every so many steps, for as many points as the trail has
/// segments. So its far end stands still and then jumps a segment on, as WE's does.
#[derive(Clone, Default)]
struct Trail {
    /// How many steps apart the points are, and how many there may be; none for any other renderer.
    every: u32,
    most: usize,
    /// Steps since the last point.
    since: u32,
    points: Vec<Vec3>,
}

impl Trail {
    fn new(preset: &Preset, start: Vec3, dt: f32) -> Self {
        let Some(Renderer::RopeTrail { length, segments, .. }) = preset.renderer.first() else { return Trail::default() };
        let segments = (*segments).clamp(1, 64);
        // A shade under a whole number of steps is that many, not one more.
        let every = ((length / segments as f32 / dt.max(1e-4) - 1e-3).ceil().max(1.0)) as u32;
        Trail { every, most: segments as usize, since: 0, points: vec![start] }
    }

    fn follow(&mut self, pos: Vec3) {
        if self.most == 0 {
            return;
        }
        self.since += 1;
        if self.since >= self.every {
            if self.points.len() >= self.most {
                self.points.remove(0);
            }
            self.points.push(pos);
            self.since = 0;
        }
    }

    /// The path to where the particle is now, `rest` of a step past the last whole one, each point with how much of the
    /// sprite is used up on the way back to it: a full trail's sprite is as long as the trail ever gets.
    fn so_far(&self, pos: Vec3, rest: f32) -> Vec<(Vec3, f32)> {
        if self.most == 0 {
            return Vec::new();
        }
        let fresh = ((self.since as f32 + rest) / self.every as f32).min(1.0);
        let older = (self.points.len() - 1) as f32;
        let whole = if self.points.len() >= self.most { self.most as f32 } else { older + fresh }.max(1e-6);
        let back = |(n, &point): (usize, &Vec3)| (point, (older - n as f32 + fresh) / whole);
        self.points.iter().enumerate().map(back).chain([(pos, 0.0)]).collect()
    }
}

/// Integrate a particle to `age` seconds, then apply the display-only
/// operators (fades, oscillators, size ramp) as closed-form functions of age.
fn simulate(
    preset: &Preset,
    r: &Rolled,
    forces: &Forces,
    age: f32,
    max_steps: u32,
    worn: Worn,
) -> Live {
    let path = integrate(preset, r, forces, age, max_steps);
    display(preset, r, age, path, worn)
}

/// The stepped half: forces on velocity, velocity on position, torque on roll.
fn integrate(
    preset: &Preset,
    r: &Rolled,
    forces: &Forces,
    age: f32,
    max_steps: u32,
) -> Integrated {
    let steps = ((age * SIM_HZ).ceil() as u32).clamp(1, max_steps.max(1));
    let dt = age / steps as f32;

    let mut trail = Trail::new(preset, r.start, dt);
    let mut motion = Motion { pos: r.start, vel: r.velocity * forces.speed, rotation: r.rotation, spin: r.spin * forces.speed, age: 0.0 };
    for _ in 0..steps {
        advance(preset, r, forces, &mut motion, dt);
        trail.follow(motion.pos);
    }
    let trail = trail.so_far(motion.pos, 0.0);
    Integrated { pos: motion.pos, vel: motion.vel, rotation: motion.rotation, trail }
}

/// `integrate` on a fixed grid, for the live simulator: whole steps of `1 / SIM_HZ` from birth, resumed
/// from `prior` (the state after that many steps) when given, then one partial step to `age`. Returns the
/// path and the state after the whole steps, for the next frame to resume from. A particle with no prior
/// runs the same steps from birth, so a frame does not depend on whether the one before it was drawn.
fn integrate_stepped(
    preset: &Preset,
    r: &Rolled,
    forces: &Forces,
    age: f32,
    prior: Option<&Resume>,
) -> (Integrated, Option<Resume>) {
    let whole = (age * SIM_HZ).floor().max(0.0) as u32;
    if whole > MAX_STEPS {
        return (integrate(preset, r, forces, age, MAX_STEPS), None);
    }
    let dt = 1.0 / SIM_HZ;
    let mut now = prior.filter(|prior| prior.steps <= whole).cloned().unwrap_or_else(|| Resume {
        motion: Motion { pos: r.start, vel: r.velocity * forces.speed, rotation: r.rotation, spin: r.spin * forces.speed, age: 0.0 },
        steps: 0,
        trail: Trail::new(preset, r.start, dt),
    });
    while now.steps < whole {
        advance(preset, r, forces, &mut now.motion, dt);
        now.steps += 1;
        now.trail.follow(now.motion.pos);
    }
    let mut motion = now.motion;
    let rest = age - whole as f32 * dt;
    if rest > 0.0 {
        advance(preset, r, forces, &mut motion, rest);
    }
    let trail = now.trail.so_far(motion.pos, rest * SIM_HZ);
    (Integrated { pos: motion.pos, vel: motion.vel, rotation: motion.rotation, trail }, Some(now))
}

/// Each live particle's state after its last whole step, by `(salt, emission)`, carried from frame to frame
/// by the live simulator: a frame integrates only the steps since the one before, where re-integrating
/// every particle from birth each frame cost 2582765611 six cores.
#[derive(Default)]
pub struct SimCache {
    states: HashMap<(u64, u64), (Resume, u64)>,
    /// Which of a system's particles have a child of theirs running, for a child that only so many may have.
    running: HashMap<u64, (Running, u64)>,
    /// What the emitters that wait for sound have emitted.
    reacting: HashMap<u64, (Reacting, u64)>,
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

    /// What is alive at `time` of an emitter that sound has emitting `rate` a second since it was last asked.
    fn react(&mut self, salt: u64, time: f32, rate: f32, preset: &Preset, life: impl Fn(u64) -> f32) -> Vec<Born> {
        let (reacting, seen) = self.reacting.entry(salt).or_default();
        *seen = self.frame;
        // One that comes back after it was hidden starts over, not with all it missed.
        let since = (time - reacting.upto.replace(time).unwrap_or(time)).clamp(0.0, 0.1);
        reacting.owed += rate * since;
        reacting.born.retain(|born| born.death() > time);
        while reacting.owed >= 1.0 {
            reacting.owed -= 1.0;
            if maxcount_f32(u32::try_from(reacting.born.len()).unwrap_or(u32::MAX)) < preset.maxcount {
                reacting.born.push(Born { n: reacting.next, birth: time, lifetime: life(reacting.next) });
                reacting.next += 1;
            }
        }
        reacting.born.clone()
    }
}

/// An emitter that waits for sound: its particles, and the share of one it has yet to emit.
#[derive(Default)]
struct Reacting {
    upto: Option<f32>,
    owed: f32,
    next: u64,
    born: Vec<Born>,
}

/// The events that a limited child runs for.
#[derive(Clone, Default)]
struct Running {
    /// Up to when events have been seen; none have been yet.
    upto: Option<f32>,
    taken: Vec<Born>,
}

impl Running {
    /// Take in the events up to `time`, in their order: one that finds `most` running is passed over for good, and so is one
    /// at the very moment another ends. `lasts` says from when to when an event's child runs.
    fn follow(&mut self, time: f32, most: usize, mut events: Vec<Born>, lasts: impl Fn(&Born) -> (f32, f32)) {
        let upto = self.upto.unwrap_or(f32::NEG_INFINITY);
        events.retain(|born| lasts(born).0 > upto && lasts(born).0 <= time);
        events.sort_by(|a, b| lasts(a).0.total_cmp(&lasts(b).0).then(a.n.cmp(&b.n)));
        for event in events {
            self.taken.retain(|held| lasts(held).1 >= lasts(&event).0);
            if self.taken.len() < most {
                self.taken.push(event);
            }
        }
        self.taken.retain(|held| lasts(held).1 >= time);
        self.upto = Some(time);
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
    trail: Trail,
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
fn advance(preset: &Preset, r: &Rolled, forces: &Forces, motion: &mut Motion, dt: f32) {
    let Forces { flow, home, points, speed, level, heard } = forces;
    let Motion { mut pos, mut vel, mut rotation, mut spin, age } = *motion;
    for op in &preset.operator {
        match op {
            Operator::Movement { gravity, drag, flags } => {
                let gravity = if flags & 1 == 0 { xyz(*gravity) } else { *level * xyz(*gravity) };
                vel += gravity * (speed * dt);
                vel *= (-drag * dt).exp();
            }
            Operator::Turbulence { mask, scale, timescale, sound, .. } => {
                let speed = speed * sound.strength(heard.as_deref());
                let scroll = r.turb_phase + timescale * (r.birth + age);
                vel += simplex::flow((*home + pos + scroll) * *scale) * xyz(*mask) * (r.turb_speed * speed * dt);
            }
            Operator::ControlPointAttract { controlpoint, origin, scale, threshold } => {
                // A pull that grows evenly from nothing at `threshold` to `scale` at the point; a negative `scale` pushes.
                if let Some(center) = points.get(*controlpoint).copied().flatten() {
                    let to_cp = center + xyz(*origin) - pos;
                    let dist = to_cp.length();
                    if dist > 0.001 && dist < *threshold {
                        vel += to_cp / dist * (scale * (1.0 - dist / threshold) * speed) * dt;
                    }
                }
            }
            Operator::Vortex {
                controlpoint,
                offset,
                distanceinner,
                distanceouter,
                speedinner,
                speedouter,
                sound,
            } => {
                let speed = speed * sound.strength(heard.as_deref());
                // The distance picks the force, and its sign the direction. Not weaker with distance of itself:
                // 3354366708's stars, held back by `drag` 5, then trace a like angle at every radius, the star trails WE shows.
                let out = (pos - points.get(*controlpoint).copied().flatten().unwrap_or_default() - xyz(*offset)).truncate();
                let radius = out.length();
                if radius > 1.0 {
                    let reach = (distanceouter - distanceinner).max(1e-3);
                    let k = ((radius - distanceinner) / reach).clamp(0.0, 1.0);
                    let tangential = speedinner + (speedouter - speedinner) * k;
                    vel += Vec3::new(out.y, -out.x, 0.0) / radius * (tangential * speed) * dt;
                }
            }
            Operator::RemapValue { .. } => vel = remapped(op, r, flow, age, vel),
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

/// A velocity after a `remapvalue`.
fn remapped(op: &Operator, r: &Rolled, flow: &Perlin, age: f32, vel: Vec3) -> Vec3 {
    let Operator::RemapValue {
        input,
        inputrangemin,
        inputrangemax,
        transformfunction,
        transforminputscale,
        output,
        outputrangemin,
        outputrangemax,
        operation,
        flags,
    } = op
    else {
        return vel;
    };
    let input = match input {
        RemapInput::LifetimeFraction => age / r.lifetime,
        RemapInput::ParticleSystemTime => r.birth + age,
        RemapInput::Unknown => return vel,
    };
    let along = ((input - inputrangemin) / (inputrangemax - inputrangemin)).clamp(0.0, 1.0);
    let made = |part: f32, from: f32, to: f32| {
        // A noise of its own for each part, and for a speed another than for a velocity.
        let along = transformfunction.on(along * transforminputscale, flow, f64::from(r.row + part * 7.3));
        let value = from + (to - from) * along;
        if flags & 3 == 3 { value.clamp(0.0, 1.0) } else { value }
    };
    let (from, to) = (outputrangemin, outputrangemax);
    match output {
        RemapOutput::Velocity => {
            operation.on(vel, Vec3::new(made(0.0, from.x, to.x), made(1.0, from.y, to.y), made(2.0, from.z, to.z)))
        }
        RemapOutput::Speed => {
            let speed = vel.length();
            vel.normalize_or_zero() * operation.on(Vec3::splat(speed), Vec3::splat(made(3.0, from.x, to.x))).x
        }
        RemapOutput::Unknown => vel,
    }
}

/// What an object's overrides put on each particle, over and over: a preset's operators start from them rather than from
/// the particle, so each `sizechange` multiplies the size by the object's again. 2240586573's specks, a third the size by
/// its object, are a ninth.
#[derive(Clone, Copy)]
struct Worn {
    dye: Dye,
    size: f32,
}

/// What an object's `colorn` does to the colours its preset names. WE does not multiply by it: it moves every one of them,
/// by hue, saturation and value, as far as it takes the preset's own colour to `colorn`. 3450697231's flames, yellow to red
/// under a red one, burn from red to magenta. Recorded colour by colour (plan.md §4.42).
#[derive(Clone, Copy)]
struct Dye {
    /// How far, in hue turns, saturation and value.
    by: Option<Vec3>,
    /// The hue of `colorn`, which a grey takes instead: 3293156956's blobs, white to a bluish grey, are all of its blue.
    hue: f32,
    /// Multiplied in besides.
    over: Vec3,
}

impl Dye {
    const NONE: Dye = Dye { by: None, hue: 0.0, over: Vec3::ONE };

    /// `twice`: `Placement::tints_twice`.
    fn new(preset: &Preset, tint: Option<Vec3>, twice: bool) -> Self {
        let Some(tint) = tint else { return Dye::NONE };
        // The preset's own colour is the middle of the last one it gives a particle at birth, else what its first change
        // starts from; with neither the tint is simply the colour.
        let born = preset.initializer.iter().rev().find_map(|init| match init {
            Initializer::ColorRandom { min, max, .. } => {
                let (min, max) = or_default(*min, *max, COLOR_BOUNDS);
                Some(to_hsv((xyz(min) + xyz(max)) / 510.0))
            }
            Initializer::HsvColorRandom { huemin, huemax, saturationmin, saturationmax, valuemin, valuemax, .. } => {
                Some(Vec3::new(huemin + huemax, saturationmin + saturationmax, valuemin + valuemax) / 2.0)
            }
            Initializer::ColorList { colors } => colors.first().map(|&color| to_hsv(xyz(color))),
            _ => None,
        });
        let own = born.or_else(|| {
            preset.operator.iter().find_map(|op| match op {
                Operator::ColorChange { startvalue, .. } => Some(to_hsv(xyz(*startvalue))),
                _ => None,
            })
        });
        match own {
            Some(own) => Dye { by: Some(to_hsv(tint) - own), hue: to_hsv(tint).x, over: if twice { tint } else { Vec3::ONE } },
            None => Dye { over: tint, ..Dye::NONE },
        }
    }

    fn on(&self, color: Vec3) -> Vec3 {
        // Recorded: a saturation of 0.01 is still a grey, 0.02 not.
        const GREY: f32 = 0.015;
        let Some(by) = self.by else { return color };
        let own = to_hsv(color);
        let hue = if own.y < GREY { self.hue } else { own.x + by.x };
        from_hsv(Vec3::new(hue, own.y + by.y, own.z + by.z))
    }
}

/// Hue in turns, saturation and value; a grey's hue is 0.
fn to_hsv(color: Vec3) -> Vec3 {
    let (value, span) = (color.max_element(), color.max_element() - color.min_element());
    if span <= 0.0 {
        return Vec3::new(0.0, 0.0, value);
    }
    let sixths = if color.x >= value {
        (color.y - color.z) / span
    } else if color.y >= value {
        2.0 + (color.z - color.x) / span
    } else {
        4.0 + (color.x - color.y) / span
    };
    Vec3::new((sixths / 6.0).rem_euclid(1.0), span / value, value)
}

/// The colour of any hue, with a saturation and value past their ends held there.
fn from_hsv(hsv: Vec3) -> Vec3 {
    let (saturation, value) = (hsv.y.clamp(0.0, 1.0), hsv.z.clamp(0.0, 1.0));
    let channel = |sixths: f32| {
        let k = (sixths + hsv.x * 6.0).rem_euclid(6.0);
        value - value * saturation * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Vec3::new(channel(5.0), channel(3.0), channel(1.0))
}

/// The closed-form half: fades, oscillators and `*change` ramps, each a
/// function of age alone.
///
/// An oscillator's `frequency` is in radians a second: 3448877775's flakes, given 0.8 to 1, take seven seconds to sway
/// there and back, and the embers and fireflies of 3778592720 and 3689822347, given up to 20, flicker below 3.5 Hz.
///
/// `worn` is what the object lays over every particle (`Worn`).
fn display(preset: &Preset, r: &Rolled, age: f32, path: Integrated, worn: Worn) -> Live {
    let mut size = r.size;
    let mut alpha = r.alpha;
    let mut color = r.color;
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
                let s = 0.5 + 0.5 * (r.osc_alpha_freq * age + r.osc_alpha_phase).cos();
                let (low, high) = (scalemin.max(0.0), *scalemax);
                alpha *= low + (high - low) * s;
            }
            Operator::OscillateSize { scalemin, scalemax, .. } => {
                let s = 0.5 + 0.5 * (r.osc_size_freq * age + r.osc_size_phase).sin();
                size *= scalemin + (scalemax - scalemin) * s;
            }
            Operator::OscillatePosition { .. } => {
                // From where it was born, not about it: WE sways the velocity.
                let sway = (Vec3::splat(r.osc_pos_freq * age) + r.osc_pos_phase).map(f32::sin) - r.osc_pos_phase.map(f32::sin);
                draw_pos += sway * r.osc_pos_mask * r.osc_pos_amp;
            }
            Operator::SizeChange { starttime, endtime, startvalue, endvalue } => {
                size *= worn.size * ramp(life_frac, *starttime, *endtime, *startvalue, *endvalue);
            }
            Operator::AlphaChange { starttime, endtime, startvalue, endvalue } => {
                alpha *= ramp(life_frac, *starttime, *endtime, *startvalue, *endvalue);
            }
            Operator::ColorChange { starttime, endtime, startvalue, endvalue } => {
                let along = ramp(life_frac, *starttime, *endtime, 0.0, 1.0);
                color *= worn.dye.on(xyz(*startvalue)).lerp(worn.dye.on(xyz(*endvalue)), along);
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
    /// When it stopped: with the particle it follows, if it follows one.
    ended: f32,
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

/// How many an emitter is to emit a second.
fn asked(emitter: &Emitter, over: &InstanceOverride) -> f32 {
    let (Emitter::SphereRandom { rate, .. } | Emitter::BoxRandom { rate, .. }) = emitter else { return 0.0 };
    // The object's `count` is how often, and says nothing of how many: 3035951916's fireflies stay ten under one of 2.
    rate * over.count.max(0.0)
}

fn emission(preset: &Preset, emitter: &Emitter, over: &InstanceOverride, (began, ended): (f32, f32)) -> Emission {
    let instantaneous = match emitter {
        Emitter::SphereRandom { instantaneous, .. } | Emitter::BoxRandom { instantaneous, .. } => *instantaneous,
        Emitter::Unknown => 0.0,
    };
    let asked = asked(emitter, over);
    let idle = emitter.reacts().is_some() || (asked <= 0.0 && instantaneous <= 0.0);
    let maxcount = if idle { 0 } else { (preset.maxcount.round() as u32).max(1) };
    Emission {
        // A burst alone never comes again: a rate this low is after the last frame.
        rate: asked.max(1e-9),
        maxcount,
        burst: if instantaneous > 0.0 { (instantaneous.round() as u32).clamp(1, maxcount.max(1)) } else { 0 },
        began,
        ended,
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
    // The first comes one interval after the system starts, but for a burst's, which are there at once.
    let burst = u64::from(em.burst);
    let since = |span: f32| (((time.min(em.ended) - em.began - span) * em.rate).floor().max(0.0)) as u64;
    let oldest = match (((time - em.began - longest - window) * em.rate).floor().max(0.0)) as u64 {
        0 => 0,
        steady => (steady + burst).saturating_sub(1),
    };
    (oldest..since(0.0) + burst)
        .map(|n| Born { n, birth: em.began + (n + 1).saturating_sub(burst) as f32 / em.rate, lifetime: life(n) })
        .filter(|born| born.death() > time - window)
        .collect()
}

/// What is alive now of all that `emitter` has emitted: by itself, for the sound, or because a script asked.
fn births(all: &Collect, run: &Run, preset: &Preset, emitter: &Emitter, span: (f32, f32), cache: Option<&mut SimCache>) -> Vec<Born> {
    let Run { ref place, salt, depth, .. } = *run;
    let time = all.time;
    let life = |n| lifetime(preset, &place.overrides, salt, n);
    let mut births = if let (Some(sound), Some(cache)) = (emitter.reacts(), cache) {
        cache.react(salt, time, asked(emitter, &place.overrides) * sound.strength(place.heard.as_deref()), preset, life)
    } else {
        let longest = longest_lifetime(preset, &place.overrides);
        emitted(&emission(preset, emitter, &place.overrides, span), time, 0.0, longest, life)
    };
    if depth == 0 {
        let after = |then: f32| time - (all.scene.0 - then) * all.scene.1;
        let room = (preset.maxcount.round() as usize).saturating_sub(births.len());
        births.extend(released(&place.released, after, room, life).into_iter().filter(|born| born.birth <= time && born.death() > time));
    }
    births
}

/// Everything a script has had a system emit (`Placement::released`), each if there was room for it. `after` turns the
/// scene's time into the system's. They are numbered far past those it emits by itself.
fn released(asked: &[(f32, u64, u32)], after: impl Fn(f32) -> f32, room: usize, life: impl Fn(u64) -> f32) -> Vec<Born> {
    let mut born: Vec<Born> = Vec::new();
    for &(then, before, count) in asked {
        let birth = after(then);
        let alive = born.iter().filter(|born| born.death() > birth).count();
        let numbers = (before..before + u64::from(count)).map(|n| n + (1 << 40));
        born.extend(numbers.take(room.saturating_sub(alive)).map(|n| Born { n, birth, lifetime: life(n) }));
    }
    born
}

/// `emitted` for one slot of a full system, which refills an interval after each occupant dies: the emitter starts to count
/// anew when there is room.
fn slot_lives(em: &Emission, slot: u32, time: f32, window: f32, life: impl Fn(u64) -> f32) -> Vec<Born> {
    let first = em.began + maxcount_f32((slot + 1).saturating_sub(em.burst)) / em.rate;
    if time.min(em.ended) < first {
        return Vec::new();
    }
    let lives: [f32; LIVES] = std::array::from_fn(|turn| life(u64::from(slot) + turn as u64 * u64::from(em.maxcount)));
    let round = lives.iter().sum::<f32>() + LIVES as f32 / em.rate;
    let skipped = ((time - window - first) / round).floor().max(0.0);
    let mut born = Born { n: 0, birth: first + skipped * round, lifetime: 0.0 };
    let mut held = Vec::new();
    for turn in skipped as usize * LIVES.. {
        born.n = u64::from(slot) + turn as u64 * u64::from(em.maxcount);
        born.lifetime = lives[turn % LIVES];
        if born.birth > time.min(em.ended) {
            break;
        }
        if born.death() > time - window {
            held.push(born);
        }
        born.birth = born.death() + 1.0 / em.rate;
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
    /// How much nearer the camera those two edges are than the centre, as a share of its distance: one that comes
    /// towards the viewer widens as it does.
    pub nearer: Vec2,
    /// The share of the centre's distance at which the camera sees nothing any more.
    pub cut: f32,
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

    /// `nearer` as drawn with it.
    pub fn nearer_of(&self, size: (u32, u32)) -> Vec2 {
        let ratio = if self.down == Vec2::ZERO { 1.0 } else { self.down_of(size).length() / self.down.length() };
        self.nearer * Vec2::new(1.0, ratio)
    }

    /// The centre and `down` of the flat quad between where the two ends are seen, which is what a renderer without
    /// perspective draws. An end that has passed the camera is cut off in front of it.
    fn flat(&self, size: (u32, u32)) -> (Vec2, Vec2) {
        let (down, nearer) = (self.down_of(size), self.nearer_of(size).y);
        let end = |side: f32| {
            let reach = if side * nearer > 0.0 { ((1.0 - self.cut) / (side * nearer)).clamp(0.0, 1.0) } else { 1.0 };
            self.center + down * (side * reach) / (1.0 - side * nearer * reach).max(1e-6)
        };
        let (top, bottom) = (end(-1.0), end(1.0));
        ((top + bottom) / 2.0, (bottom - top) / 2.0)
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
    pub normal: Option<(&'a [RgbaImage], [f32; 2])>,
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

/// The `slot`th sprite as straight-alpha RGBA at each size it is stored at, for a GL upload.
pub fn sprite_levels<'a>(
    presets: &'a HashMap<String, Preset>,
    table: &SpriteTable,
    slot: usize,
) -> Option<&'a [RgbaImage]> {
    let (key, cell) = table.slots.get(slot)?;
    presets.get(key)?.sprite.as_ref()?.levels.get(*cell).map(Vec::as_slice)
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
    let right = place.towards_viewer((near + far) * 0.5).cross(far - near).try_normalize()? * half * 2.0;
    // Of one passing the camera, the part in front.
    let off = |point: Vec3| if place.perspective { place.left(place.world(point)) - place.nearest() } else { 1.0 };
    let (far_off, near_off) = (off(far), off(near));
    let part = |t: f32| (far.lerp(near, t), rows.1 + (rows.0 - rows.1) * t);
    let crossing = far_off / (far_off - near_off);
    let ((far, bottom), (near, top)) = match (far_off > 0.0, near_off > 0.0) {
        (true, true) => (part(0.0), part(1.0)),
        (true, false) => (part(0.0), part(crossing)),
        (false, true) => (part(crossing), part(1.0)),
        (false, false) => return None,
    };
    Some(place.lay(place.see((near + far) * 0.5)?, right, (far - near) * 0.5, (top, bottom)))
}

/// The path from the `n`th of `points` to the next, as the shares of the way there and the places of the ends of
/// `subdivision + 1` straight pieces (`genericropeparticle`'s curve).
fn curve(points: &[Vec3], n: usize, subdivision: u32) -> Vec<(f32, Vec3)> {
    let (start, end) = (points[n], points[n + 1]);
    let (before, after) = (points[n.saturating_sub(1)], points[(n + 2).min(points.len() - 1)]);
    let (lead, trail) = (start + (end - before) * 0.15, end + (start - after) * 0.15);
    let pieces = subdivision.min(32) + 1;
    let at = |piece: u32| {
        let t = piece as f32 / pieces as f32;
        let t = t * t * (3.0 - 2.0 * t);
        let (near, far) = (start.lerp(lead, t).lerp(lead.lerp(trail, t), t), lead.lerp(trail, t).lerp(trail.lerp(end, t), t));
        (t, near.lerp(far, t))
    };
    (0..=pieces).map(at).collect()
}

/// The ribbon through a `rope` system's particles, given oldest first. 3326873240's mouse trail, drawn as 32 sprites in one
/// spot instead, was a glaring blue and white mark in the middle of the picture.
fn push_rope(
    out: &mut DrawList,
    sprite: usize,
    place: &Placement,
    particles: &[Live],
    subdivision: u32,
    blend: model::Blend,
) {
    let over = &place.overrides;
    let last = (particles.len().max(2) - 1) as f32;
    let points: Vec<Vec3> = particles.iter().map(|live| live.pos).collect();
    for (n, pair) in particles.windows(2).enumerate().rev() {
        let (far, near) = (&pair[0], &pair[1]);
        let half = 0.25 * (far.size + near.size) * over.size.max(0.0) / SIZE_DIVISOR;
        let color = (far.color + near.color) * 0.5 * place.tint;
        let weight = f32::midpoint(far.alpha, near.alpha) * place.alpha * over.alpha.max(0.0);
        if weight <= 0.001 {
            continue;
        }
        for ends in curve(&points, n, subdivision).windows(2).rev() {
            let [far, near] = [ends[0], ends[1]].map(|(along, at)| (at, 1.0 - (n as f32 + along) / last));
            if let Some(shape) = ribbon(place, far.0, near.0, half, (near.1, far.1)) {
                out.items.push(DrawItem { sprite, blend, color, weight, shape });
            }
        }
    }
}

/// A turned sprite's right and up as the screen sees them, rolled first and tilted after (`ComputeParticleTangents`):
/// 3749558337's splash rings, tilted 60° about x, lie flat on the ledge whichever way they are rolled.
fn faced(angles: Vec3) -> (Vec3, Vec3) {
    let ((sin_x, cos_x), (sin_y, cos_y), (sin_z, cos_z)) = (angles.x.sin_cos(), angles.y.sin_cos(), angles.z.sin_cos());
    let right = Vec3::new(cos_z * cos_y - sin_z * sin_x * sin_y, -sin_z * cos_x, cos_z * sin_y + sin_z * sin_x * cos_y);
    let up = Vec3::new(sin_z * cos_y + cos_z * sin_x * sin_y, cos_z * cos_x, sin_z * sin_y - cos_z * sin_x * cos_y);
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
    let widest = place.turn.space.x_axis.length().max(place.turn.space.y_axis.length());
    let drawn = half * widest * place.px_per_unit * seen.larger;
    if drawn.is_nan() || drawn < 0.25 || live.alpha <= 0.001 {
        return;
    }

    let color = live.color * place.tint;
    let weight = live.alpha * place.alpha * over.alpha.max(0.0);
    let mut push = |shape| out.items.push(DrawItem { sprite, blend, color, weight, shape });

    match renderer {
        Renderer::SpriteTrail { length, maxlength, minlength } => {
            let speed = live.velocity.length();
            // At rest, or flying straight at the viewer, WE's own tangents are undefined and nothing shows.
            if let Some(right) = live.velocity.cross(place.towards_viewer(live.pos)).try_normalize().filter(|_| speed > 1e-4) {
                let up = live.velocity / speed * (speed * length).min(*maxlength).max(*minlength);
                push(Shape { aspect: true, ..place.lay(seen, right * half, up * -half, (0.0, 1.0)) });
            }
        }
        // A ribbon down the particle's own path, the sprite's top at the particle and its bottom at the far end. Its
        // width is not halved about the centre line: `genericropeparticle` goes a whole size to either side.
        Renderer::RopeTrail { subdivision, .. } => {
            let points: Vec<Vec3> = live.trail.iter().map(|&(point, _)| point).collect();
            for (n, pair) in live.trail.windows(2).enumerate().rev() {
                let row = |along: f32| pair[0].1 + (pair[1].1 - pair[0].1) * along;
                for ends in curve(&points, n, *subdivision).windows(2).rev() {
                    let rows = (row(ends[1].0), row(ends[0].0));
                    if let Some(shape) = ribbon(place, ends[0].1, ends[1].1, half, rows) {
                        push(shape);
                    }
                }
            }
        }
        _ => {
            let facing = place.turn.facing(place.spatial || matches!(renderer, Renderer::Sprite { flags } if flags & 1 != 0));
            let (right, up) = faced(live.rotation);
            push(Shape { aspect: true, ..place.lay(seen, facing * right * half, facing * up * -half, (0.0, 1.0)) });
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
    let (right, (center, down)) = (shape.right, shape.flat((sprite.width(), sprite.height())));
    let (across, along) = (right * 2.0 / width, down * 2.0 / (bottom - top));
    let corner = center - right - down - along * top;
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

fn plain_sprites() -> Vec<Renderer> {
    vec![Renderer::Sprite { flags: 0 }]
}

/// What every system of an object is collected with.
struct Collect<'a> {
    presets: &'a HashMap<String, Preset>,
    table: &'a SpriteTable,
    /// The system's own, and the scene's with how fast the system goes by it.
    time: f32,
    scene: (f32, f32),
}

/// One system to collect: a preset, where it is, from when it is there and until when it emits, and its random stream.
struct Run<'a> {
    key: &'a str,
    place: Placement,
    span: (f32, f32),
    salt: u64,
    depth: u32,
}

/// Collect one preset and its child systems into `out`.
///
/// A plain (sibling) child system is independent of the parent's particles and
/// is rendered **once**; an `event*` child is rendered once per parent particle
/// that has started it.
fn collect_preset(all: &Collect, run: &Run, out: &mut DrawList, mut cache: Option<&mut SimCache>) {
    let Some(preset) = all.presets.get(run.key) else {
        return;
    };
    note_unsupported(preset, &mut out.unsupported);
    // A world-space system's particles are born by the object's scale and turn, and are then their own: 3749558337 squashes
    // its splashes' box to a twenty-fifth, a line along the ledge, and WE's rings and drops there keep their shape.
    let birth = (preset.flags & 1 != 0 && !run.place.spatial).then_some(run.place.turn.space);
    let turn = if birth.is_some() { Turn::new(model::Vec3::default(), vec3_one()) } else { run.place.turn };
    let perspective = run.place.spatial || preset.flags & 4 != 0;
    let run = &Run { place: Placement { turn, perspective, ..run.place.clone() }, ..*run };

    // Sibling child systems: rendered once, alongside the parent system, whether or not that has particles of its own.
    if run.depth + 1 < MAX_DEPTH {
        for (at, child) in preset.children.iter().flatten().enumerate().filter(|(_, child)| child.event().is_none()) {
            let place = child.place(&run.place, Vec3::ZERO);
            let run = Run { key: &child.name, place, span: run.span, salt: child_salt(run.salt, at, child), depth: run.depth + 1 };
            collect_preset(all, &run, out, cache.as_deref_mut());
        }
    }
    for (at, emitter) in preset.emitter.iter().enumerate() {
        // Each its own particles; the first has the system's stream to itself.
        let salt = run.salt ^ (at as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        collect_emitter(all, &Run { salt, place: run.place.clone(), ..*run }, preset, emitter, birth, out, cache.as_deref_mut());
    }
}

/// `collect_preset` for one of a system's emitters: its particles, and what they start. `birth` is what a world-space
/// system's particles are born by.
fn collect_emitter(
    all: &Collect,
    run: &Run,
    preset: &Preset,
    emitter: &Emitter,
    birth: Option<Mat3>,
    out: &mut DrawList,
    mut cache: Option<&mut SimCache>,
) {
    let Run { ref place, span: (opened, ended), salt, depth, .. } = *run;
    // Its own head start, whatever its parent's is.
    let began = opened - preset.starttime;
    let time = all.time;
    let worn = place.worn(preset);
    let points = control_points(preset, place, birth);
    if emitter.stands(&points).is_none() {
        return;
    }
    let level = if place.turn.space.determinant().abs() < 1e-9 { Mat3::IDENTITY } else { place.turn.space.inverse() };

    // Each slot's whole trajectory is re-integrated from birth (the stateless
    // design that keeps frames independently addressable), which gets costly as
    // particles age — so integrate every alive slot in parallel, then emit the
    // shapes and hang `eventfollow` children serially, which is what fixes
    // their draw order.
    let forces = Forces {
        flow: Perlin::new((salt & 0xFFFF_FFFF) as u32),
        home: birth.map_or(Vec3::ZERO, |_| -place.within(Vec3::ZERO)),
        points: points.map(|point| point.map(|at| birth.map_or(at, |birth| birth * at))),
        speed: place.overrides.speed.max(0.0),
        level,
        heard: place.heard.clone(),
    };
    let life = |n| lifetime(preset, &place.overrides, salt, n);
    let births = births(all, run, preset, emitter, (began, ended), cache.as_deref_mut());
    let known = cache.as_deref();
    let rolled = |born: &Born| roll_born(preset, emitter, &points, salt, born, began, birth, &worn.dye, place.heard.as_deref());
    let mut alive: Vec<Alive> = births
        .into_par_iter()
        .map(|born| {
            let Born { n, birth, .. } = born;
            let age = time - birth;
            let rolled = rolled(&born);
            match known {
                Some(known) => {
                    let prior = known.states.get(&(salt, n)).map(|(resume, _)| resume);
                    let (path, resume) = integrate_stepped(preset, &rolled, &forces, age, prior);
                    (n, birth, display(preset, &rolled, age, path, worn), resume)
                }
                None => (n, birth, simulate(preset, &rolled, &forces, age, place.max_sim_steps, worn), None),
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
    let Some(base) = all.table.base.get(run.key).copied() else {
        return;
    };
    push_alive(out, base, place, preset, &alive, time, |n| (life(n), salt));

    if depth + 1 >= MAX_DEPTH {
        return;
    }
    let within = |window: f32| {
        let em = emission(preset, emitter, &place.overrides, (began, ended));
        emitted(&em, time, window, longest_lifetime(preset, &place.overrides), life)
    };
    for (at, child) in preset.children.iter().flatten().enumerate() {
        let (Some(event), Some(body)) = (child.event(), all.presets.get(&child.name)) else { continue };
        let salt = child_salt(salt, at, child);
        let own = |n: u64| salt ^ n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // From when to when an event's child has something to show. One that follows its particle stops emitting with it;
        // any other with a rate goes on for good.
        let lasts = |born: &Born| {
            let begins = if event == Event::Death { born.death() } else { born.birth };
            let stops = if event == Event::Follow { born.death() } else { f32::INFINITY };
            (begins, over_by(body, &place.overrides, own(born.n), (begins, stops)))
        };
        // What happened in the head start, its last moment included, set nothing off.
        let counts = |born: &Born| lasts(born).0 > opened || began >= opened;
        let seen = |events: Vec<Born>| events.into_iter().filter(|born| counts(born)).collect::<Vec<_>>();
        let endless = lasts(&Born { n: 0, birth: 0.0, lifetime: 0.0 }).1.is_infinite();
        let most = child.maxcount.map(|most| most.max(0.0) as usize).or(endless.then_some(MOST_ENDLESS));
        let running = if let Some(most) = most {
            let kept = cache.as_deref_mut().and_then(|cache| cache.running.remove(&salt)).map(|(running, _)| running);
            let mut running = kept.filter(|kept| kept.upto.is_some_and(|upto| upto <= time)).unwrap_or_default();
            running.follow(time, most, seen(within(time - running.upto.unwrap_or(began))), lasts);
            if let Some(cache) = cache.as_deref_mut() {
                cache.running.insert(salt, (running.clone(), cache.frame));
            }
            running.taken
        } else {
            // What it set off outlives the particle.
            let window = longest_lifetime(body, &place.overrides);
            seen(within(window)).into_iter().filter(|born| (lasts(born).0..lasts(born).1).contains(&time)).collect()
        };
        for born in running {
            let salt = own(born.n);
            if frand(&mut seed(salt, 0)) >= child.probability.unwrap_or(1.0) {
                continue;
            }
            let at = match event {
                Event::Spawn => rolled(&born).start,
                Event::Follow if born.death() > time => {
                    let Some((_, _, leader, _)) = alive.iter().find(|(n, ..)| *n == born.n) else { continue };
                    leader.pos
                }
                _ => integrate(preset, &rolled(&born), &forces, born.lifetime, place.max_sim_steps).pos,
            };
            let ended = if event == Event::Follow { born.death() } else { f32::INFINITY };
            let run = Run { key: &child.name, place: child.place(place, at), span: (lasts(&born).0, ended), salt, depth: depth + 1 };
            collect_preset(all, &run, out, cache.as_deref_mut());
        }
    }
}

/// Draw a system's particles the way its renderer does. `of` tells one's lifetime and random stream.
fn push_alive(
    out: &mut DrawList,
    base: usize,
    place: &Placement,
    preset: &Preset,
    alive: &[Alive],
    time: f32,
    of: impl Fn(u64) -> (f32, u64),
) {
    let cells = preset.sprite.as_ref().map_or(0, |sprite| sprite.frames.len());
    match preset.renderer.first() {
        None => {}
        Some(Renderer::Rope { subdivision }) => {
            let mut path: Vec<&Alive> = alive.iter().collect();
            path.sort_by(|a, b| a.1.total_cmp(&b.1));
            let path: Vec<Live> = path.into_iter().map(|(_, _, live, _)| live.clone()).collect();
            push_rope(out, base, place, &path, *subdivision, preset.blend);
        }
        Some(renderer) => {
            for (n, birth, live, _) in alive {
                let (life, salt) = of(*n);
                let shown = sheet_cells(preset, cells, (time - birth) / life, salt, *n);
                push_shown(out, base, shown, place, renderer, live, preset.blend);
            }
        }
    }
}

/// How many children that never end an event may leave running where the preset sets no limit. None of the library's does
/// without one.
const MOST_ENDLESS: usize = 500;

/// When the last particle dies of a system that emits from when to when `span` says.
fn over_by(preset: &Preset, over: &InstanceOverride, salt: u64, span: (f32, f32)) -> f32 {
    let mut last = span.0;
    for emitter in preset.emitter.iter().filter(|emitter| emitter.reacts().is_none()) {
        let (Emitter::SphereRandom { rate, .. } | Emitter::BoxRandom { rate, .. }) = emitter else { continue };
        if *rate > 0.0 {
            last = last.max(span.1 + longest_lifetime(preset, over));
        } else {
            let burst = u64::from(emission(preset, emitter, over, span).burst);
            last = (0..burst).map(|n| span.0 - preset.starttime + lifetime(preset, over, salt, n)).fold(last, f32::max);
        }
    }
    last
}

/// The roll of the particle `born`, of a system that `began` when it did, by `birth` if it is born into the world.
#[expect(clippy::too_many_arguments, reason = "everything a particle's birth hangs on")]
fn roll_born(
    preset: &Preset,
    emitter: &Emitter,
    points: &ControlPoints,
    salt: u64,
    born: &Born,
    began: f32,
    birth: Option<Mat3>,
    dye: &Dye,
    heard: Option<&Levels>,
) -> Rolled {
    let mut own = roll(preset, emitter, seed(salt, born.n), born.birth - began, dye);
    for (sound, launch) in std::mem::take(&mut own.stirred) {
        own.velocity += launch * sound.strength(heard);
    }
    own.start += emitter.stands(points).unwrap_or_default();
    arrange(preset, points, born.n, &mut own, seed(salt.rotate_left(29), born.n));
    let (start, velocity) = birth.map_or((own.start, own.velocity), |birth| (birth * own.start, birth * own.velocity));
    Rolled { lifetime: born.lifetime, birth: born.birth, start, velocity, ..own }
}

/// A child system's own random stream, apart from its parent's and from a twin's beside it.
fn child_salt(salt: u64, at: usize, child: &Child) -> u64 {
    salt ^ fnv1a(&child.name).rotate_left(at as u32 + 1)
}

fn note_unsupported(preset: &Preset, out: &mut Vec<String>) {
    let mut push = |name: &str| {
        let msg = format!("{name} not simulated");
        if !out.contains(&msg) {
            out.push(msg);
        }
    };
    if preset.emitter.iter().any(|emitter| matches!(emitter, Emitter::Unknown)) {
        push("an emitter shape");
    }
    for init in &preset.initializer {
        if matches!(init, Initializer::Unknown) {
            push("an initializer");
        }
    }
    for op in &preset.operator {
        let unread = matches!(
            op,
            Operator::RemapValue { input: RemapInput::Unknown, .. } | Operator::RemapValue { output: RemapOutput::Unknown, .. }
        );
        if unread || matches!(op, Operator::Unknown) {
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
    ensure!(presets.contains_key(preset_path), "particle preset had no body");
    let mut list = DrawList { canvas_px: place.canvas_px, items: Vec::new(), unsupported: Vec::new() };
    let salt = 0x5EED_u64.wrapping_add(fnv1a(preset_path)) ^ place.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // An object's `rate` is how fast its whole system plays, children and all, and not how often it emits. 3460097090's embers,
    // at 0.37 and 0.45, climb 44 px a second in WE, 14 in view at once; taken as an emission rate it made that 88, and 5.
    let rate = place.overrides.rate.max(0.0);
    let scene = (time, rate);
    let time = cache.as_deref_mut().map_or(time * rate, |cache| {
        cache.frame += 1;
        cache.played(time, rate)
    });
    let run = Run { key: preset_path, place: place.clone(), span: (0.0, f32::INFINITY), salt, depth: 0 };
    collect_preset(&Collect { presets, table, time, scene }, &run, &mut list, cache.as_deref_mut());
    // A particle not seen this frame has died, or its slot has moved on.
    if let Some(cache) = cache {
        let frame = cache.frame;
        cache.states.retain(|_, (_, seen)| *seen == frame);
        cache.running.retain(|_, (_, seen)| *seen == frame);
        cache.reacting.retain(|_, (_, seen)| *seen == frame);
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

/// Whether any of these presets has something that moves with sound.
pub fn listens(presets: &HashMap<String, Preset>) -> bool {
    let emits = |emitter: &Emitter| emitter.reacts().is_some();
    let moves = |operator: &Operator| matches!(operator, Operator::Turbulence { sound, .. } | Operator::Vortex { sound, .. } if sound.waits());
    presets.values().any(|preset| preset.emitter.iter().any(emits) || preset.operator.iter().any(moves))
}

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

    fn rolls(json: &str, count: u64) -> Vec<Rolled> {
        let p = preset(json);
        (0..count).map(|n| roll(&p, &p.emitter[0], seed(3, n), 0.0, &Dye::NONE)).collect()
    }

    #[test]
    fn a_bound_left_out_is_wallpaper_engines_own() {
        let size = |bounds: &str| {
            let json = format!(r#"{{"emitter":[{{"name":"sphererandom"}}],"initializer":[{{"name":"sizerandom"{bounds}}}]}}"#);
            let sizes: Vec<f32> = rolls(&json, 200).iter().map(|r| r.size).collect();
            (sizes.iter().copied().fold(f32::MAX, f32::min).round(), sizes.iter().copied().fold(0.0, f32::max).round())
        };
        assert_eq!(size(""), (5.0, 50.0));
        assert_eq!(size(r#","min":20"#), (20.0, 50.0));
        assert!(size(r#","max":100"#).0 < 8.0 && size(r#","max":100"#).1 > 98.0);
    }

    #[test]
    fn two_random_sizes_multiply_and_a_preset_with_none_draws_specks() {
        let twice = r#"{"emitter":[{"name":"sphererandom"}],
            "initializer":[{"name":"sizerandom","min":6,"max":6},{"name":"sizerandom","min":4,"max":4}]}"#;
        assert!((rolls(twice, 1)[0].size - 24.0).abs() < 1e-4);
        assert!((rolls(r#"{"emitter":[{"name":"sphererandom"}]}"#, 1)[0].size - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_bare_rotation_initializer_spans_a_whole_turn() {
        // Eleven of the corpus's sixteen are bare, and so is Wallpaper
        // Engine's own preview scene for the element — which would show
        // nothing at all if the absent bounds meant zero.
        let p = preset(r#"{"initializer":[{"name":"rotationrandom"}]}"#);
        let Initializer::RotationRandom { min, max, .. } = &p.initializer[0] else {
            panic!("expected a rotationrandom initializer");
        };
        let rolls = (0..64).map(|n| angles_between(&mut seed(3, n), (*min, *max), 1.0, FULL_TURN));
        let (low, high) = rolls.fold((TAU, 0.0_f32), |(low, high), roll| {
            assert!(roll.truncate() == Vec2::ZERO && (0.0..TAU).contains(&roll.z), "{roll}");
            (low.min(roll.z), high.max(roll.z))
        });
        assert!(high - low > 0.8 * TAU, "{low} to {high}");
    }

    #[test]
    fn a_single_number_turns_about_z_alone() {
        let p = preset(r#"{"initializer":[{"name":"rotationrandom","min":-0.4,"max":-0.3}]}"#);
        let Initializer::RotationRandom { min, max, .. } = &p.initializer[0] else {
            panic!("expected a rotationrandom initializer");
        };
        assert_eq!((min.map(xyz), max.map(xyz)), (Some(Vec3::Z * -0.4), Some(Vec3::Z * -0.3)));
    }

    #[test]
    fn a_named_rotation_bound_still_follows_the_usual_rule() {
        // Three corpus presets pin both ends at half a turn; the value is the
        // shader-author's own rounding of pi, so it is written out rather than
        // reached for as a constant.
        #[expect(clippy::approx_constant, reason = "the corpus's own literal, matched exactly")]
        const HALF_TURN: f32 = 3.141;
        let p = preset(r#"{"initializer":[{"name":"rotationrandom","min":"0 0 3.141","max":"0 0 3.141"}]}"#);
        let Initializer::RotationRandom { min, max, .. } = &p.initializer[0] else {
            panic!("expected a rotationrandom initializer");
        };
        assert_eq!(angles_between(&mut seed(3, 1), (*min, *max), 1.0, FULL_TURN), Vec3::Z * HALF_TURN);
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
        let rope = Renderer::RopeTrail { length: 1.0, segments: 2, subdivision: 0 };
        // The path runs oldest to newest, down the screen.
        let live = Live { trail: vec![(Vec3::new(0.0, 20.0, 0.0), 1.0), (Vec3::new(0.0, 10.0, 0.0), 0.5), (Vec3::ZERO, 0.0)], ..at_rest(4.0 * SIZE_DIVISOR) };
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
            push_rope(&mut list, 0, &test_placement(), particles, 0, model::Blend::Add);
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
        let drawn = shapes(&PLAIN, &at_rest(100.0), &place)[0];
        assert!(near(drawn.right, Vec2::new(500.0 / SIZE_DIVISOR, 0.0)));
        assert!(near(drawn.down, Vec2::new(0.0, 50.0 / SIZE_DIVISOR)));
        // And the object's roll turns what its scale made.
        let quarter = model::Vec3 { x: 0.0, y: 0.0, z: FRAC_PI_2 };
        let turned = shapes(&PLAIN, &at_rest(100.0), &Placement { turn: Turn::new(quarter, wide), ..place })[0];
        assert!(near(turned.right, Vec2::new(0.0, -500.0 / SIZE_DIVISOR)), "{turned:?}");
    }

    #[test]
    fn an_old_override_colour_is_out_of_255() {
        let over = |json: &str| serde_json::from_str::<InstanceOverride>(json).unwrap().colour().map(xyz);
        assert_eq!(over(r#"{"color":"0 51 255"}"#), Some(Vec3::new(0.0, 0.2, 1.0)));
        assert_eq!(over(r#"{"color":"0 51 255","colorn":"1 0 0"}"#), Some(Vec3::X));
    }

    #[test]
    fn only_an_empty_list_of_renderers_draws_nothing() {
        assert!(matches!(preset("{}").renderer[..], [Renderer::Sprite { flags: 0 }]));
        assert!(preset(r#"{"renderer":[]}"#).renderer.is_empty());
    }

    /// The corners of squares recorded under an object scaled `3 1 1`, tilted, and rolled with it or kept upright.
    #[test]
    fn a_sprite_under_a_tilt_faces_the_viewer() {
        let side = 60.0 * SIZE_DIVISOR / 2.0;
        let shape = |angles: model::Vec3, flags: u32| {
            let place = Placement { turn: Turn::new(angles, model::Vec3 { x: 3.0, y: 1.0, z: 1.0 }), ..test_placement() };
            let shape = shapes(&Renderer::Sprite { flags }, &at_rest(side), &place)[0];
            (shape.right, shape.down)
        };
        let tilted = model::Vec3 { x: 0.6, y: 0.8, z: 0.5 };
        for flags in [0, 1] {
            let (right, down) = shape(tilted, flags);
            assert!((right - Vec2::new(18.4, 0.0)).length() < 0.1 && (down - Vec2::new(-17.8, 20.6)).length() < 0.1, "{right} {down}");
        }
        let rolled = model::Vec3 { x: 0.0, y: 0.0, z: 0.5 };
        assert!(shape(rolled, 0).0.y < -1.0 && shape(rolled, 1).0.y.abs() < 1e-3);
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
        let rolls: Vec<Rolled> = (0..64).map(|n| roll(&p, &p.emitter[0], seed(7, n), 0.0, &Dye::NONE)).collect();
        assert!(rolls.iter().all(|r| r.velocity.y >= 0.0 && (39.9..120.1).contains(&r.velocity.length())));
        assert!(rolls.iter().any(|r| r.velocity.x > 20.0) && rolls.iter().any(|r| r.velocity.x < -20.0));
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
        let flat = shapes(&PLAIN, &near_one, &test_placement())[0];
        assert!(near(flat.center, Vec2::new(16.0, 0.0)) && near(flat.right, Vec2::new(2.0, 0.0)), "{flat:?}");
        let place = Placement { perspective: true, ..test_placement() };
        let seen = shapes(&PLAIN, &near_one, &place)[0];
        assert!(near(seen.center, Vec2::new(24.0, -8.0)) && near(seen.right, Vec2::new(4.0, 0.0)), "{seen:?}");
        // A streak that runs past the camera stops in front of it, and still starts where it did.
        let seen = place.see(Vec3::new(8.0, 0.0, 900.0)).expect("in front of the camera");
        let streak = place.lay(seen, Vec3::X, Vec3::new(0.0, 0.0, -400.0), (0.0, 1.0));
        let (middle, down) = streak.flat((1, 1));
        assert!(near(middle + down, Vec2::new(8.0, 8.0 - 8.0 / 0.5)) && (middle - down).is_finite(), "{streak:?}");
        // A ribbon past the camera keeps the part before it, and the share of its texture that goes with it.
        let ribbon = |far: f32, close: f32| ribbon(&place, Vec3::new(8.0, 0.0, far), Vec3::new(8.0, 0.0, close), 1.0, (0.0, 1.0));
        let cut = ribbon(495.0, 1495.0).expect("half of it is in front");
        assert!((cut.rows.0 - 0.5).abs() < 1e-3 && (cut.rows.1 - 1.0).abs() < 1e-6, "{cut:?}");
        assert!(ribbon(1200.0, 1100.0).is_none(), "all of it has gone past");
        assert!(place.see(Vec3::new(0.0, 0.0, 994.0)).is_some() && place.see(Vec3::new(0.0, 0.0, 996.0)).is_none());
        let behind = Live { pos: Vec3::new(0.0, 0.0, 1001.0), ..at_rest(4.0 * SIZE_DIVISOR) };
        assert!(shapes(&PLAIN, &behind, &place).is_empty(), "what has passed the camera is not seen");
    }

    #[test]
    fn a_tilted_system_moves_out_of_the_canvas_with_its_sprites_still_facing_us() {
        // A third of a turn about y halves what is across and turns it round; falling is still falling.
        let tilt = model::Vec3 { x: 0.0, y: TAU / 3.0, z: 0.0 };
        let place = Placement { turn: Turn::new(tilt, model::Vec3::splat(1.0)), ..test_placement() };
        let world = place.world(Vec3::new(10.0, 4.0, 0.0));
        assert!((world - Vec3::new(-5.0, -4.0, -8.660_254)).length() < 1e-4, "{world}");
        let flake = shapes(&PLAIN, &at_rest(4.0 * SIZE_DIVISOR), &place)[0];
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
        let colors: Vec<Vec3> = (0..16).map(|n| roll(&p, &p.emitter[0], seed(3, n), 0.0, &Dye::NONE).color).collect();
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

    /// 2994243715's rain asks for `10 10 10`.
    #[test]
    fn a_sign_of_any_size_keeps_to_its_side() {
        let p = preset(r#"{"emitter":[{"name":"sphererandom","distancemax":100,"directions":"1 1 1","sign":"10 0 -1"}]}"#);
        let mut rng = seed(1, 7);
        let at: Vec<Vec3> = (0..64).map(|_| emitter_sample(&p.emitter[0], &mut rng).0).collect();
        assert!(at.iter().all(|at| at.x >= 0.0 && at.z <= 0.0) && at.iter().any(|at| at.y < 0.0));
        assert!(at.iter().all(|at| at.length() < 100.1), "and stretches nothing");
    }

    #[test]
    fn a_hole_in_an_emitter_is_round_in_a_sphere_and_square_in_a_box() {
        let reach = |emitter: &str| {
            let p = preset(&format!(r#"{{"emitter":[{emitter}]}}"#));
            let mut rng = seed(1, 7);
            (0..256).map(|_| emitter_sample(&p.emitter[0], &mut rng).0).collect::<Vec<Vec3>>()
        };
        let ring = reach(r#"{"name":"sphererandom","distancemin":150,"distancemax":200,"directions":"1 0.3 0"}"#);
        assert!(ring.iter().all(|at| (149.9..200.1).contains(&at.length())) && ring.iter().any(|at| at.y.abs() > 100.0));
        let frame = reach(r#"{"name":"boxrandom","distancemin":"100 50 0","distancemax":"200 100 0"}"#);
        assert!(frame.iter().all(|at| (100.0..=200.0).contains(&at.x.abs()) && (50.0..=100.0).contains(&at.y.abs())));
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
                "initializer":[{"name":"remapinitialvalue"}]}"#,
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
        let em = Emission { rate: 10.0, maxcount: 40, burst: 0, began: 0.0, ended: f32::INFINITY, full: false };
        assert!(alive_at(&em, -1.0, 2.0).is_empty(), "nothing before it began");
        assert_eq!(alive_at(&em, 0.95, 2.0), (0..=8).collect::<Vec<_>>(), "the first comes an interval in");
        assert_eq!(alive_at(&em, 5.05, 2.0), (30..=49).collect::<Vec<_>>());
        // Begun two seconds before the scene, it opens with those two seconds' particles, at every age.
        assert_eq!(alive_at(&Emission { began: -2.0, ..em }, 0.05, 2.0).len(), 20);
    }

    #[test]
    fn a_burst_is_all_born_at_once_and_only_once() {
        let em = Emission { rate: 1e-9, maxcount: 8, burst: 8, began: 1.0, ended: f32::INFINITY, full: false };
        assert_eq!(alive_at(&em, 1.0, 0.5), (0..8).collect::<Vec<_>>());
        assert_eq!(alive_at(&em, 1.6, 0.5).len(), 0);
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
        let flow = Forces::of(7, 1.0);
        let rolled = roll(&drifting, &drifting.emitter[0], seed(7, 3), 0.0, &Dye::NONE);
        let (cold, _) = integrate_stepped(&drifting, &rolled, &flow, 12.345, None);
        let mut resume: Option<Resume> = None;
        for age in [0.01, 1.0, 1.5, 7.77, 12.0] {
            resume = integrate_stepped(&drifting, &rolled, &flow, age, resume.as_ref()).1;
        }
        let (warm, _) = integrate_stepped(&drifting, &rolled, &flow, 12.345, resume.as_ref());
        assert_eq!((cold.pos, cold.vel, cold.rotation), (warm.pos, warm.vel, warm.rotation));
    }

    /// WE's own trails, recorded behind a square moving at 300 a second: a 1 s trail of 4 segments is 225 to 300 long, its
    /// end standing still for a quarter of a second at a time.
    #[test]
    fn a_trail_keeps_as_many_points_as_it_has_segments() {
        let p = preset(
            r#"{"emitter":[{"name":"sphererandom"}],"initializer":[{"name":"velocityrandom","min":"300 0 0","max":"300 0 0"}],
                "operator":[{"name":"movement"}],"renderer":[{"name":"ropetrail","length":1}]}"#,
        );
        let r = roll(&p, &p.emitter[0], seed(7, 0), 0.0, &Dye::NONE);
        let at = |age: f32| integrate_stepped(&p, &r, &Forces::of(7, 1.0), age, None).0.trail;
        let reach = |age: f32| at(age).last().unwrap().0.x - at(age)[0].0.x;
        assert!((reach(5.01) - 228.0).abs() < 1.0 && (reach(5.24) - 297.0).abs() < 1.0, "{} {}", reach(5.01), reach(5.24));
        assert!((at(5.01)[0].0.x - at(5.24)[0].0.x).abs() < 1e-3);
        // Its sprite is as long as it gets, so it is not all used up until then; one still growing shows it all.
        assert!((at(5.01)[0].1 - 0.76).abs() < 0.01 && (at(0.6)[0].1 - 1.0).abs() < 1e-3, "{:?}", at(5.01));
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
        let flow = Forces::of(7, 1.0);
        for n in 0..6 {
            let star = roll(&stars, &stars.emitter[0], seed(7, n), 0.0, &Dye::NONE);
            assert!(star.start.z.abs() < 1e-6);
            let (seen, resume) = integrate_stepped(&stars, &star, &flow, 100.3, None);
            let (first, last) = (seen.trail[0].0.truncate(), seen.trail[seen.trail.len() - 1].0.truncate());
            assert_eq!((seen.trail.len(), last), (17, seen.pos.truncate()));
            let turned = first.angle_to(last);
            assert!((0.35..0.5).contains(&turned), "turned {turned} the other way than a positive speed, clockwise");
            // Resumed a frame later, it is the same trail.
            let (warm, _) = integrate_stepped(&stars, &star, &flow, 101.7, resume.as_ref());
            let (cold, _) = integrate_stepped(&stars, &star, &flow, 101.7, None);
            assert_eq!(warm.trail, cold.trail);
        }
    }

    /// What Wallpaper Engine drew of squares under `colorn` 0.5 0.25 0.75, by the scene's version.
    #[test]
    fn a_colour_moves_every_colour_and_a_size_is_worn_again() {
        let worn = |initializers: &str, operators: &str, twice: bool| {
            let p = preset(&format!(r#"{{"emitter":[{{"name":"sphererandom"}}],"initializer":[{initializers}],"operator":[{operators}]}}"#));
            let worn = Worn { dye: Dye::new(&p, Some(Vec3::new(0.5, 0.25, 0.75)), twice), size: 0.5 };
            let born = roll(&p, &p.emitter[0], seed(3, 4), 0.0, &worn.dye);
            let live = simulate(&p, &born, &Forces::of(1, 1.0), 0.5, MAX_STEPS, worn);
            ((live.color * 100.0).round().to_array().map(|c| c as u8), live.size)
        };
        let own = |color: &str| format!(r#"{{"name":"colorrandom","min":"{color}","max":"{color}"}}"#);
        let change = |from: &str, to: &str, end: &str| format!(r#"{{"name":"colorchange","startvalue":"{from}","endvalue":"{to}","endtime":{end}}}"#);
        let (white, orange) = (own("255 255 255"), own("255 127.5 63.75"));
        // At birth it is the tint, whatever it was, and in an old scene the tint of that.
        for (own, twice, seen) in [(&white, false, [50, 25, 75]), (&orange, false, [50, 25, 75]), (&white, true, [25, 6, 56])] {
            assert_eq!(worn(own, "", twice).0, seen);
        }
        assert_eq!(worn("", "", true).0, [50, 25, 75]);
        // Past its end (`endtime` 0), a change is as far from the tint as it was from the preset's own colour.
        let flame = change("1 0.75 0", "1 0 0", "0");
        assert_eq!(worn("", &flame, false).0, [25, 38, 75]);
        assert_eq!(worn(&white, &flame, false).0, [19, 0, 56]);
        assert_eq!(worn(&white, &change("1 1 1", "0.5 0.2 0.2", "0"), false).0, [6, 0, 19]);
        assert_eq!(worn(&orange, &change("0.2 0.4 0.8", "0.8 0.3 0.5", "0"), false).0, [13, 8, 41]);
        // A grey turns to the tint's hue, not by as much as the others.
        assert_eq!(worn(&own("255 178.5 140.25"), &change("1 1 1", "1 1 1", "1"), false).0, [33, 15, 56]);
        // Two colours at birth multiply, and the last is the preset's own.
        assert_eq!(worn(&format!("{orange},{}", own("127.5 255 255")), "", false).0, [9, 19, 5]);
        let still = r#"{"name":"sizechange","startvalue":1,"endvalue":1}"#;
        assert!((worn("", still, false).1 - 0.5).abs() < 1e-6, "and once more when it is drawn");
        assert!((worn("", &format!("{still},{still}"), false).1 - 0.25).abs() < 1e-6);
    }

    /// Recorded: the steps through part of the circle take in both ends of it; through all of it those are one hue.
    #[test]
    fn random_hues_come_in_steps() {
        let hues = |fields: &str| {
            let p = preset(&format!(r#"{{"emitter":[{{"name":"sphererandom"}}],"initializer":[{{"name":"hsvcolorrandom"{fields}}}]}}"#));
            let hue = |n| (to_hsv(roll(&p, &p.emitter[0], seed(3, n), 0.0, &Dye::NONE).color).x * 1000.0).round() as u32;
            (0..200).map(hue).collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>()
        };
        assert_eq!(hues(""), [0, 167, 333, 500, 667, 833]);
        assert_eq!(hues(r#","huemin":0.4915,"huemax":0.9327,"saturationmin":1"#), [492, 580, 668, 756, 844, 933]);
    }

    /// A point's particles, recorded four seconds on: swaying at 1 rad/s by 60, `A (sin(4 + φ) - sin φ)` from it.
    #[test]
    fn a_swaying_particle_sways_from_where_it_was_born() {
        let p = preset(r#"{"emitter":[{"name":"sphererandom","distancemax":0}],
            "operator":[{"name":"oscillateposition","frequencymin":1,"frequencymax":1,"scalemin":60,"scalemax":60,"phasemin":0.5,"phasemax":0.5}]}"#);
        let at = |n: u64, age: f32| {
            let r = roll(&p, &p.emitter[0], seed(3, n), 0.0, &Dye::NONE);
            simulate(&p, &r, &Forces::of(1, 1.0), age, MAX_STEPS, BARE).pos
        };
        assert!((0..32).all(|n| at(n, 0.0).length() < 0.1 && (at(n, 4.0).x + 87.4).abs() < 0.2));
        assert!((0..32).any(|n| at(n, 4.0).y > 60.0) && (0..32).any(|n| at(n, 4.0).y < -60.0));
    }

    /// Recorded: a particle 100 from a pull of 50 that reaches 200 is at 87, 43 and -30 after one, two and three seconds,
    /// and one 190 away has come 1 in the first.
    #[test]
    fn a_pull_fades_out_at_its_threshold() {
        let after = |from: f32, time: f32| {
            let p = preset(&format!(
                r#"{{"emitter":[{{"name":"sphererandom","distancemax":0,"origin":"{from} 0 0"}}],
                    "operator":[{{"name":"movement"}},{{"name":"controlpointattract","scale":50,"threshold":200}}]}}"#
            ));
            let r = roll(&p, &p.emitter[0], seed(3, 4), 0.0, &Dye::NONE);
            simulate(&p, &r, &Forces::of(1, 1.0), time, MAX_STEPS, BARE).pos.x
        };
        for (from, time, seen) in [(100.0, 1.0, 87.0), (100.0, 2.0, 43.0), (100.0, 3.0, -30.0), (190.0, 1.0, 189.0)] {
            assert!((after(from, time) - seen).abs() < 4.0, "{} from {from} at {time}, not {seen}", after(from, time));
        }
    }

    #[test]
    fn a_turbulent_launch_goes_one_way_at_a_time() {
        let p = preset(r#"{"emitter":[{"name":"sphererandom","distancemax":0}],
            "initializer":[{"name":"turbulentvelocityrandom","phasemax":0,"scale":0.5,"speedmin":60,"speedmax":60}]}"#);
        let way = |n: u64, since: f32| roll(&p, &p.emitter[0], seed(3, n), since, &Dye::NONE).velocity;
        assert!((way(0, 0.0) - Vec3::new(0.0, 60.0, 0.0)).length() < 1e-3, "straight up as it begins");
        assert!((way(1, 0.3) - way(2, 0.3)).length() < 1e-3);
        let turned = Vec2::Y.angle_to(way(1, 0.3).truncate()).to_degrees();
        assert!((turned - 56.5).abs() < 2.0, "{turned}");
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
        let em = emission(&birds, &birds.emitter[0], &over, (0.0, f32::INFINITY));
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
        let em = emission(&p, &p.emitter[0], &InstanceOverride::default(), (0.0, f32::INFINITY));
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
        let points = control_points(&p, &place, None);
        assert_eq!(points[0], Some(Vec3::ZERO));
        assert_eq!(points[1], Some(Vec3::new(4118.0, 170.0, 0.0)), "the override wins");
        assert_eq!(points[2], Some(Vec3::ZERO), "a point the preset never declared is at the origin");
    }

    const PLAIN: Renderer = Renderer::Sprite { flags: 0 };
    const BARE: Worn = Worn { dye: Dye::NONE, size: 1.0 };

    fn test_placement() -> Placement {
        Placement {
            origin_px: Vec2::ZERO,
            depth: 0.0,
            scene_px: Vec2::ZERO,
            turn: Turn::new(model::Vec3::default(), model::Vec3::splat(1.0)),
            eye: 1000.0,
            perspective: false,
            spatial: false,
            px_per_unit: 1.0,
            canvas_px: (16, 16),
            tint: Vec3::ONE,
            alpha: 1.0,
            overrides: InstanceOverride::default(),
            tints_twice: false,
            seed: 0,
            max_sim_steps: MAX_STEPS,
            pointer: None,
            heard: None,
            released: Arc::default(),
        }
    }

    /// Recorded: a child that may run twice starts for the first two particles, and again only once one of them is over.
    #[test]
    fn a_child_runs_no_more_often_than_it_may() {
        let parent = r#"{"emitter":[{"name":"boxrandom","rate":2,"distancemax":0}],"initializer":[{"name":"lifetimerandom","min":4,"max":4}],
            "renderer":[],"children":[{"name":"kid","type":"eventfollow","maxcount":2}],"maxcount":64}"#;
        let kid = r#"{"emitter":[{"name":"boxrandom","rate":0,"instantaneous":1,"distancemax":0}],"renderer":[{"name":"sprite"}],
            "initializer":[{"name":"lifetimerandom","min":2,"max":2},{"name":"sizerandom","min":8,"max":8}],"maxcount":2}"#;
        let presets = HashMap::from([("root".to_string(), sheeted(parent, 1)), ("kid".to_string(), sheeted(kid, 1))]);
        let table = sprite_table(&presets);
        let mut cache = SimCache::default();
        let mut starts = Vec::new();
        for step in 1..40 {
            let time = f64::from(step) as f32 * 0.1 + 0.05;
            let shown = |cache| build_draw_list(&presets, &table, "root", &test_placement(), time, cache).unwrap().items.len();
            let (kept, afresh) = (shown(Some(&mut cache)), shown(None));
            assert_eq!(kept, afresh, "a frame does not depend on those before it: {time}");
            let running = cache.running.values().next().map_or(Vec::new(), |(running, _)| running.taken.clone());
            starts.extend(running.iter().map(|born| born.n));
            assert_eq!(kept, running.len(), "{time}");
        }
        starts.sort_unstable();
        starts.dedup();
        // Born at .5, 1, 1.5 and so on. The third to the fifth find two running, the fifth at the moment the first ends.
        assert_eq!(starts, [0, 1, 5, 6]);
    }

    /// Recorded at 3 s: how long each square has been moving, of a parent and of its child, by whose `starttime` is 5.
    #[test]
    fn a_system_has_a_head_start_of_its_own() {
        let seen = |parent: u32, child: u32, event: &str| {
            let body = |start: u32, size: u32, more: &str| {
                let json = format!(
                    r#"{{"emitter":[{{"name":"boxrandom","rate":1,"distancemax":0}}],"initializer":[{{"name":"lifetimerandom","min":99,"max":99}},
                    {{"name":"sizerandom","min":{size},"max":{size}}}],"maxcount":64,"starttime":{start}{more}}}"#
                );
                sheeted(&json, 1)
            };
            let kid = format!(r#","children":[{{"name":"kid","type":"{event}"}}]"#);
            let presets = HashMap::from([("root".to_string(), body(parent, 8, &kid)), ("kid".to_string(), body(child, 16, ""))]);
            let items = build_draw_list(&presets, &sprite_table(&presets), "root", &test_placement(), 3.5, None).unwrap().items;
            let count = |half: f32| items.iter().filter(|item| (item.shape.right.length() - half / SIZE_DIVISOR).abs() < 1e-3).count();
            (count(4.0), count(8.0))
        };
        assert_eq!((seen(5, 0, "static"), seen(0, 5, "static"), seen(5, 5, "static")), ((8, 3), (3, 8), (8, 8)));
        // A particle is born each second. Those of the head start have no children: the three since have been emitting for 0.5
        // to 2.5 s, or for 5 longer.
        assert_eq!((seen(5, 0, "eventspawn"), seen(0, 5, "eventspawn")), ((8, 3), (3, 18)));
    }

    /// Counted in recordings: an object's `count` is how often particles come, not how many there may be nor a burst's size.
    #[test]
    fn count_is_how_often_and_not_how_many() {
        let alive = |emitter: &str, maxcount: u32, count: f32, time: f32| {
            let p = preset(&format!(r#"{{"emitter":[{{"name":"boxrandom",{emitter}}}],"maxcount":{maxcount}}}"#));
            let over = InstanceOverride { count, ..InstanceOverride::default() };
            emitted(&emission(&p, &p.emitter[0], &over, (0.0, f32::INFINITY)), time, 0.0, 5.0, |_| 5.0)
        };
        let burst = r#""rate":0,"instantaneous":20"#;
        assert_eq!([0.5, 1.0, 2.0].map(|count| alive(burst, 64, count, 1.0).len()), [20; 3]);
        assert_eq!([0.5, 1.0, 2.0].map(|count| alive(r#""rate":2"#, 64, count, 4.1).len()), [4, 8, 16]);
        assert_eq!(alive(r#""rate":4"#, 10, 2.0, 4.9).len(), 10);
        // Ten that live 5 s, four a second: the first one's place is filled an interval after it is gone, at 5.5 and 10.75.
        let first = |time: f32| alive(r#""rate":4"#, 10, 1.0, time).iter().map(|born| born.birth).fold(f32::INFINITY, f32::min);
        assert_eq!((first(4.0), first(10.4), first(15.7)), (0.25, 5.5, 10.75));
    }

    /// The places of recorded squares, five of eight round a point and eight of five along a line (plan.md §4.43).
    #[test]
    fn a_sequence_sets_particles_round_a_point_or_along_a_line() {
        let place = |json: &str, n: u64| {
            let p = preset(json);
            let points = control_points(&p, &test_placement(), None);
            let r = roll_born(&p, &p.emitter[0], &points, 7, &Born { n, birth: 0.0, lifetime: 1.0 }, 0.0, None, &Dye::NONE, None);
            (r.start.truncate().round(), r.velocity.truncate().round(), r.size)
        };
        let round = |more: &str| {
            format!(
                r#"{{"emitter":[{{"name":"sphererandom","distancemin":100,"distancemax":100}}],
                "initializer":[{{"name":"mapsequencearoundcontrolpoint"{more}}}]}}"#
            )
        };
        let eighths = round(r#","count":8,"speedmin":"0 20 0","speedmax":"0 20 0""#);
        let at: Vec<Vec2> = (0..5).map(|n| place(&eighths, n).0).collect();
        assert_eq!(at, [(0.0, 100.0), (71.0, 71.0), (100.0, 0.0), (71.0, -71.0), (0.0, -100.0)].map(Vec2::from));
        assert_eq!(place(&eighths, 2).1, Vec2::new(20.0, 0.0), "outwards");
        // Half a turn in four: there is a fifth place at its end, and the sixth is the second again, or the fourth.
        let half = |limit: &str| place(&round(&format!(r#","count":4,"bounds":"0 0.5","limitbehavior":"{limit}""#)), 5).0;
        assert_eq!((half("repeat"), half("mirror")), (Vec2::new(71.0, 71.0), Vec2::new(71.0, -71.0)));

        let line = |more: &str| {
            format!(
                r#"{{"controlpoint":[{{"id":1,"offset":"200 0 0"}}],"emitter":[{{"name":"sphererandom","distancemax":0,"origin":"0 50 0"}}],
                "initializer":[{{"name":"sizerandom","min":16,"max":16}},{{"name":"mapsequencebetweencontrolpoints"{more}}}]}}"#
            )
        };
        let along = |more: &str| (0..8).map(|n| place(&line(more), n).0.x).collect::<Vec<_>>();
        assert_eq!(along(r#","count":5"#), [0.0, 50.0, 100.0, 150.0, 200.0, 0.0, 50.0, 100.0]);
        assert_eq!(along(r#","count":5,"limitbehavior":"mirror""#), [0.0, 50.0, 100.0, 150.0, 200.0, 150.0, 100.0, 50.0]);
        let (at, _, size) = place(&line(r#","count":10,"flags":5"#), 1);
        assert!((at.y - 20.0).abs() < 0.1 && (size - 16.0 * 0.395).abs() < 0.01, "{at} {size}");
        let moved = r#"{"controlpoint":[{"id":0,"offset":"-220 0 0"},{"id":1,"offset":"220 0 0"}],"emitter":[{"name":"boxrandom","distancemax":"0 0 0"}],
            "initializer":[{"name":"mapsequencebetweencontrolpoints","count":60}]}"#;
        assert_eq!((place(moved, 0).0.x, place(moved, 19).0.x), (-220.0, -78.0), "from the first point, wherever that is");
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
            "initializer":[{"name":"lifetimerandom","min":0.5,"max":0.5},{"name":"sizerandom","min":8,"max":8}],"renderer":[{"name":"sprite"}],"maxcount":2}"#;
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

    /// Squares recorded in WE a second after they were let go in its turbulence, still or scrolled by 10 units a second.
    #[test]
    fn turbulence_pushes_as_wallpaper_engine_does() {
        for (timescale, from, moved) in [
            (0, (-627.0, 140.0), (28.0, 22.0)),
            (0, (-639.0, 407.0), (-27.0, 3.0)),
            (0, (632.0, -176.0), (12.0, -18.0)),
            (0, (501.0, 213.0), (12.0, 13.0)),
            (0, (-761.0, -367.0), (-14.0, -1.0)),
            (10, (67.0, -129.0), (-22.0, -23.0)),
            (10, (-328.0, 69.0), (2.0, -22.0)),
            (10, (-93.0, -18.0), (-18.0, 0.0)),
        ] {
            let p = preset(&format!(
                r#"{{"emitter":[{{"name":"boxrandom","distancemax":"0 0 0","origin":"{} {} 0"}}],
                    "operator":[{{"name":"movement"}},{{"name":"turbulence","scale":0.005,"speedmin":60,"speedmax":60,"timescale":{timescale}}}]}}"#,
                from.0, from.1
            ));
            let r = Rolled { start: Vec3::new(from.0, from.1, 0.0), velocity: Vec3::ZERO, ..roll(&p, &p.emitter[0], seed(1, 0), 0.0, &Dye::NONE) };
            let gone = simulate(&p, &r, &Forces::of(1, 1.0), 1.025, MAX_STEPS, BARE).pos - r.start;
            assert!(gone.truncate().distance(Vec2::new(moved.0, moved.1)) < 1.6, "from {from:?} it went {gone}, not {moved:?}");
        }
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
        let flow = Forces::of(7, 1.0);
        let a = simulate(&p, &roll(&p, &p.emitter[0], seed(3, 4), 0.0, &Dye::NONE), &flow, 2.5, MAX_STEPS, BARE);
        let b = simulate(&p, &roll(&p, &p.emitter[0], seed(3, 4), 0.0, &Dye::NONE), &flow, 2.5, MAX_STEPS, BARE);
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
        let flow = Forces::of(0, 1.0);
        let r = roll(&p, &p.emitter[0], seed(0, 0), 0.0, &Dye::NONE);
        let early = simulate(&p, &r, &flow, 0.5, MAX_STEPS, BARE).alpha; // half way through fade-in
        let mid = simulate(&p, &r, &flow, 5.0, MAX_STEPS, BARE).alpha; // fully faded in, not yet out
        let late = simulate(&p, &r, &flow, 9.0, MAX_STEPS, BARE).alpha; // half way through fade-out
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
        p.sprite = Some(sprite::Sprite { cells: vec![[0.0, 0.0, 1.0, 1.0]; frames.len()], levels: vec![Vec::new(); frames.len()], frames });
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
        let r = roll(&p, &p.emitter[0], seed(0, 0), 0.0, &Dye::NONE);
        let live = simulate(&p, &r, &Forces::of(1, 0.18), 2.0, MAX_STEPS, BARE);
        assert!((live.rotation.z.abs() - 2.5 * 0.18 * 2.0).abs() < 1e-3, "{}", live.rotation);
    }

    /// 3497488774's petals: its emitter has a rate of 0, and a click has a script ask for five.
    #[test]
    fn a_script_has_particles_come_out() {
        let petals = r#"{"emitter":[{"name":"sphererandom","rate":0}],"maxcount":8,"renderer":[{"name":"sprite"}],
            "initializer":[{"name":"lifetimerandom","min":6,"max":6},{"name":"sizerandom","min":8,"max":8}]}"#;
        let presets = HashMap::from([("root".to_string(), sheeted(petals, 1))]);
        let table = sprite_table(&presets);
        let count = |time| {
            let place = Placement { released: Arc::from([(1.0, 0, 5), (2.0, 5, 5), (8.0, 10, 5)]), ..test_placement() };
            build_draw_list(&presets, &table, "root", &place, time, None).unwrap().items.len()
        };
        assert_eq!([0.9, 1.5, 2.5, 7.5, 8.5].map(count), [0, 5, 8, 3, 5], "no more at once than the system may have");
    }

    /// 3450697231's `reactive Stars`: none in silence, as in a muted capture, and as many as the sound asks for.
    #[test]
    fn sound_draws_particles_out() {
        let stars = r#"{"emitter":[{"name":"sphererandom","rate":20,"audioprocessingmode":3,"audioprocessingbounds":"0.5 1"}],"maxcount":64,
            "renderer":[{"name":"sprite"}],"initializer":[{"name":"lifetimerandom","min":9,"max":9},{"name":"sizerandom","min":8,"max":8}]}"#;
        let presets = HashMap::from([("root".to_string(), sheeted(stars, 1))]);
        assert!(listens(&presets));
        let table = sprite_table(&presets);
        let mut cache = SimCache::default();
        let mut after = |level: f32, from: u8| {
            let heard = Some(Arc::new(Levels { sides: [[level; 64]; 2] }));
            let place = Placement { heard, ..test_placement() };
            (1..=20).map(|step| {
                let time = f32::from(from) + f32::from(step as u8) * 0.05;
                build_draw_list(&presets, &table, "root", &place, time, Some(&mut cache)).unwrap().items.len()
            }).last()
        };
        assert_eq!(after(0.0, 0), Some(0));
        assert_eq!(after(0.5, 1), Some(0), "below its bounds");
        assert!((9..=11).contains(&after(0.75, 2).unwrap()), "half way between them, half as many");
    }

    /// 2992022633's mouse trail: a particle is born where the pointer is and stays there when the pointer goes on.
    #[test]
    fn a_trail_stays_where_the_pointer_was() {
        let trail = r#"{"emitter":[{"name":"sphererandom","rate":10,"distancemax":0}],"renderer":[{"name":"sprite"}],"maxcount":64,
            "initializer":[{"name":"lifetimerandom","min":9,"max":9},{"name":"sizerandom","min":8,"max":8}],
            "controlpoint":[{"id":0,"offset":"0 0 0","flags":1}]}"#;
        let presets = HashMap::from([("root".to_string(), sheeted(trail, 1))]);
        let table = sprite_table(&presets);
        let mut cache = SimCache::default();
        let mut at = |pointer, time| {
            let place = Placement { pointer, ..test_placement() };
            let list = build_draw_list(&presets, &table, "root", &place, time, Some(&mut cache)).unwrap();
            list.items.iter().map(|item| item.shape.center.x.round()).collect::<Vec<_>>()
        };
        assert!(at(None, 0.05).is_empty(), "no pointer, no trail");
        assert_eq!(at(Some(Vec2::new(100.0, 0.0)), 0.15), [100.0]);
        assert_eq!(at(Some(Vec2::new(300.0, 0.0)), 0.25), [100.0, 300.0]);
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
