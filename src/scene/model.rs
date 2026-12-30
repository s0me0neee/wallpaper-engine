//! Serde types for the JSON files inside a scene package.
//!
//! `scene.json` is the root. Each object names a model under `models/`, which
//! names a material under `materials/`, which names the textures it samples.
//! Resolving that chain is what turns a scene into pixels.
//!
//! Numbers arrive in two shapes: real JSON numbers, and space-separated
//! strings like `"3840.00000 2160.00000 0.00000"`. Both appear in the same
//! file, sometimes for the same concept, so vectors get a custom deserializer.
//!
//! These types describe the file format, not only the parts the current
//! compositor reads. Fields like `camera`, `zoom` and the effect passes are
//! parsed and left unused on purpose: they are what the shader renderer will
//! bind to, and discovering their shape is most of the work. Hence the
//! module-wide allow — every other module keeps the warning.
#![allow(dead_code)]

use crate::scene::puppet::{self, ClipEvent, ClipPose, Puppet};
use anyhow::Result;
use std::sync::Arc;
use serde::{Deserialize, Deserializer, de};
use serde_json::{Map, Value, json};

/// A 2- or 3-component vector, however the file spelled it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn splat(value: f32) -> Self {
        Vec3 { x: value, y: value, z: value }
    }
}

/// Parse `"1.0 2.0 3.0"`, tolerating two components or a bare scalar.
///
/// A missing component is 0 rather than an error: Wallpaper Engine writes
/// two-component vectors for anything with no depth, and a scalar where a
/// uniform happens to be uniform.
fn parse_vec3(raw: &str) -> Option<Vec3> {
    let mut parts = raw
        .split_whitespace()
        .map(|part| part.parse::<f32>().ok());

    let x = parts.next()??;
    let y = parts.next().unwrap_or(Some(0.0))?;
    let z = parts.next().unwrap_or(Some(0.0))?;
    if parts.next().is_some() {
        return None;
    }
    Some(Vec3 { x, y, z })
}

impl<'de> Deserialize<'de> for Vec3 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::String(raw) => parse_vec3(&raw)
                .ok_or_else(|| de::Error::custom(format!("malformed vector {raw:?}"))),
            Value::Number(number) => {
                // Scene values are small (scale factors, unit vectors); the
                // precision f32 drops here is well below what the format
                // itself carries (5 decimal digits, per the doc comment above).
                #[expect(clippy::cast_possible_truncation, reason = "scene values are small")]
                let value = number.as_f64().unwrap_or_default() as f32;
                Ok(Vec3::splat(value))
            }
            other => Err(de::Error::custom(format!(
                "expected a vector, got {other}"
            ))),
        }
    }
}

fn one() -> f32 {
    1.0
}

fn vec3_one() -> Vec3 {
    Vec3::splat(1.0)
}

fn r#true() -> bool {
    true
}

/// Parse `scene.json`, reducing driven values to static ones first: a user-bound value to its setting in
/// `properties` (`project.json`'s `general.properties`), anything else to the value it was published with.
pub fn parse_scene(bytes: &[u8], properties: &Map<String, Value>) -> Result<Scene, serde_json::Error> {
    let mut document: Value = serde_json::from_slice(bytes)?;
    hoist_text_scripts(&mut document);
    hoist_property_scripts(&mut document);
    gather_control_points(&mut document);
    strip_driven_values(&mut document, properties);
    let mut scene = Scene::deserialize(document)?;
    resolve_shapes(&mut scene);
    // WE draws in floating point for the bloom's sake: without one, an HDR scene comes out as any other (recorded, plan.md §4.50).
    scene.general.hdr &= scene.general.bloom;
    lift_brightness(&mut scene);
    Ok(scene)
}

/// An HDR frame keeps what a layer's `brightness` lifts past white, which its own 8-bit picture cannot hold: 3291326967's
/// clock, twice as bright at 0.3 opacity, is all but solid, and 2862539849's date, blended by what it has over white, is
/// nothing at all without it. The excess is left for the compositor.
fn lift_brightness(scene: &mut Scene) {
    if !scene.general.hdr {
        return;
    }
    for object in scene.objects.iter_mut().filter(|object| object.text.is_some()) {
        object.gain = object.brightness.max(1.0);
        object.brightness = object.brightness.min(1.0);
    }
}

/// The image a `"shape": "quad"` object is given: no file, a transparent rectangle (`compose::static_solid`).
pub const SHAPE_QUAD: &str = "models/util/shapequad.json";

/// WE's light-shaft asset is a bare quad (`"shape": "quad"`) whose `lightshafts` pass draws the rays itself
/// (`DIRECTDRAW`). It has no image and no size; the quad is a square as tall as the canvas. Fitted to WE's own frames
/// of 3497488774: a canvas-shaped quad correlates with its rays at 0.00, this one at 0.31 with nothing left to explain
/// but a dozen pixels.
fn resolve_shapes(scene: &mut Scene) {
    let Some(canvas) = scene.general.orthographic else { return };
    for object in &mut scene.objects {
        if object.shape.as_deref() == Some("quad") && object.image.is_none() {
            object.image = Some(SHAPE_QUAD.to_string());
            #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near f32's 2^24 exact range")]
            let size = Vec3 { x: canvas.height as f32, y: canvas.height as f32, z: 0.0 };
            object.size.get_or_insert(size);
        }
    }
}

/// What can sit beside `value` and turn a plain number into a driven one.
///
/// - `user` — bound to one of the wallpaper's own settings
///   (`project.json`'s `general.properties`), written as
///   `{"user": "moon", "value": true}`, or as
///   `{"user": {"name": "clock", "condition": "1"}, "value": false}` when a
///   layer belongs to one setting of a combo.
/// - `script` / `scriptproperties` — driven by the wallpaper's own JavaScript.
///   `scene_example6` positions a layer with a script that multiplies a slider
///   by the canvas size, and writes the JS source inline.
/// - `animation` — driven by a keyframe track.
/// - `frame` — a keyframe control point (`c0`/`c1`/`c2`, each with `back`,
///   `front`, `lockangle` and `locklength` beside it).
const DRIVER_KEYS: [&str; 5] = ["user", "script", "scriptproperties", "animation", "frame"];

/// Replace every driven value in the document with the static value under it.
///
/// Any value in `scene.json` can be driven rather than fixed, and is then
/// written as an object carrying the driver plus a `value` — the one the
/// wallpaper was published with, and the one we take. It reaches keys no struct
/// here names (`pointsize`, `text.scriptproperties.use24hFormat`, individual
/// `constantshadervalues` entries), which is why this runs over the whole
/// document rather than field by field.
///
/// A driver key has to be present: `constantshadervalues` is a free-form map of
/// material keys, so an object that merely *has* a `value` key may well be a
/// pass's uniform table with a uniform called "value" in it.
///
/// A user-bound value takes the setting's value from `project.json` instead,
/// which is what Wallpaper Engine plays before anyone touches the settings: the
/// `value` beside it is only what the editor saw last, and across an 87-scene
/// library 29 scenes disagree with their own settings, 816 values in all
/// (`scene_example4`'s cloud opacity is 0.3 here and 0.2 there; ⟦Horror⟧ hides
/// its album widget behind a `media` checkbox that ships unticked). Script- and
/// animation-driven values are simply frozen at their published value.
/// Where `hoist_text_scripts` parks a text layer's script and its properties.
const HOISTED_SCRIPT: &str = "textscript";
const HOISTED_SCRIPT_PROPERTIES: &str = "textscriptproperties";

/// Copy a text layer's script and script properties out of `text` before the
/// strip below collapses that object to its `value`.
///
/// `value` is the design-time preview the editor last saw: sometimes a real
/// string frozen at the moment the wallpaper was published (`"12:34"` on a
/// clock that has been running for years), sometimes a bare `"<Date>"` that was
/// never drawable at all. Running the script gives the live string instead.
///
/// The properties are deliberately left as a `Value` rather than resolved here:
/// their entries are themselves driven (`{"user": "_24hourformat", "value":
/// false}`), and parking them under a key of our own lets `strip_driven_values`
/// walk them on its way past and leave plain values behind.
fn hoist_text_scripts(node: &mut Value) {
    let Some(objects) = node.get_mut("objects").and_then(Value::as_array_mut) else {
        return;
    };
    for object in objects {
        let Some(map) = object.as_object_mut() else { continue };
        let Some(text) = map.get("text") else { continue };
        let (script, properties) = (text.get("script").cloned(), text.get("scriptproperties").cloned());
        if let Some(script) = script.filter(Value::is_string) {
            map.insert(HOISTED_SCRIPT.to_string(), script);
        }
        if let Some(properties) = properties.filter(Value::is_object) {
            map.insert(HOISTED_SCRIPT_PROPERTIES.to_string(), properties);
        }
    }
}

/// Where `hoist_property_scripts` parks an object's scripted and animated values.
const HOISTED_PROPERTY_SCRIPTS: &str = "propertyscripts";
const HOISTED_PROPERTY_TRACKS: &str = "propertytracks";

/// Record every scripted value an object carries, wherever it sits, before the strip freezes it.
///
/// 53 of an 87-scene library script something — `visible` 277 times, `scale` 267, `origin` 257,
/// `alpha` 189 — and the published `value` beside each is only the editor's last preview. The entry keeps
/// the source, its `scriptproperties` and that preview (`initial`, not `value`, so the strip resolves what
/// is inside it instead of collapsing the entry), under a dotted path: `alpha`, or
/// `effects.0.passes.0.constantshadervalues.multiply`.
fn hoist_property_scripts(node: &mut Value) {
    fn collect(node: &Value, path: &str, out: &mut Vec<Value>, tracks: &mut Vec<Value>) {
        match node {
            Value::Object(map) => {
                // Keyframes likewise: 150 tracks in 26 library scenes, only 42 of them on `alpha` —
                // 3438699689 opens by sliding two black bars (`origin`) off a frame faded up from black.
                // A value can carry a script as well (91 in the library): the script starts, stops and scrubs the
                // track through `getAnimation()` and has the last word on the value.
                let scripted = map.get("script").is_some_and(Value::is_string);
                if let Some(track) = map.get("animation").filter(|track| track.is_object()) {
                    tracks.push(json!({ "path": path, "track": track, "scripted": scripted }));
                    if !scripted {
                        return;
                    }
                }
                if let Some(Value::String(script)) = map.get("script") {
                    let mut entry = Map::new();
                    entry.insert("path".to_string(), Value::String(path.to_string()));
                    entry.insert("script".to_string(), Value::String(script.clone()));
                    if let Some(properties) = map.get("scriptproperties").filter(|value| value.is_object()) {
                        entry.insert("properties".to_string(), properties.clone());
                    }
                    if let Some(initial) = map.get("value") {
                        entry.insert("initial".to_string(), initial.clone());
                    }
                    out.push(Value::Object(entry));
                    return;
                }
                for (key, value) in map {
                    if key != HOISTED_SCRIPT && key != HOISTED_SCRIPT_PROPERTIES && !(path.is_empty() && key == "published") {
                        collect(value, &if path.is_empty() { key.clone() } else { format!("{path}.{key}") }, out, tracks);
                    }
                }
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    collect(item, &format!("{path}.{index}"), out, tracks);
                }
            }
            _ => {}
        }
    }
    let Some(objects) = node.get_mut("objects").and_then(Value::as_array_mut) else {
        return;
    };
    for object in objects {
        let (mut scripts, mut tracks) = (Vec::new(), Vec::new());
        collect(object, "", &mut scripts, &mut tracks);
        let Some(map) = object.as_object_mut() else { continue };
        if !scripts.is_empty() {
            map.insert(HOISTED_PROPERTY_SCRIPTS.to_string(), Value::Array(scripts));
        }
        if !tracks.is_empty() {
            map.insert(HOISTED_PROPERTY_TRACKS.to_string(), Value::Array(tracks));
        }
    }
}

/// Fold `instanceoverride`'s `controlpoint1`..`controlpoint7` into one array.
///
/// serde has no way to gather numbered sibling keys into a field, and the
/// alternative — eight named `Option<Vec3>`s — puts the numbering in the struct
/// where nothing else can use it. Rewriting the JSON is how the other driven
/// fields are already handled.
fn gather_control_points(node: &mut Value) {
    let Some(objects) = node.get_mut("objects").and_then(Value::as_array_mut) else {
        return;
    };
    for object in objects {
        let Some(map) = object.get_mut("instanceoverride").and_then(Value::as_object_mut) else {
            continue;
        };
        let points: Vec<Value> = (0..CONTROL_POINTS)
            .map(|id| map.get(&format!("controlpoint{id}")).cloned().unwrap_or(Value::Null))
            .collect();
        if points.iter().any(|point| !point.is_null()) {
            map.insert("controlpoints".to_string(), Value::Array(points));
        }
    }
}

/// The same for a document of its own: a material binds its colours to the wallpaper's settings too.
pub fn settle(document: &mut Value, properties: &Map<String, Value>) {
    strip_driven_values(document, properties);
}

fn strip_driven_values(node: &mut Value, properties: &Map<String, Value>) {
    match node {
        Value::Object(map) => {
            // A driver can itself be null (`"user": null`) and still marks the `value` beside it.
            if DRIVER_KEYS.iter().any(|key| map.contains_key(*key))
                && let Some(mut value) = map.remove("value")
            {
                strip_driven_values(&mut value, properties);
                let setting = map.get("user").and_then(|user| user_setting(user, properties));
                *node = match setting {
                    Some(setting) => coerce_setting(setting, value),
                    None => value,
                };
                return;
            }
            // An explicit `null` means "not set" to Wallpaper Engine; dropping it lets the field's default apply.
            map.retain(|_, value| !value.is_null());
            for (key, value) in map.iter_mut() {
                // `hoist_property_scripts` put the keyframe tracks here precisely
                // so they would survive; every control point in one carries
                // `frame`, which is itself a driver key, so stripping would
                // collapse the whole track to a list of bare numbers.
                if key == HOISTED_PROPERTY_TRACKS {
                    continue;
                }
                strip_driven_values(value, properties);
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_driven_values(item, properties);
            }
        }
        _ => {}
    }
}

/// The value a `user` driver names, or `None` when the setting is missing and the published value stands.
///
/// `{"name": "weather", "condition": "2"}` ties a value to one choice of a combo: true exactly when the
/// setting is that choice.
fn user_setting(user: &Value, properties: &Map<String, Value>) -> Option<Value> {
    match user {
        Value::String(name) => properties.get(name)?.get("value").cloned(),
        Value::Object(binding) => {
            let live = properties.get(binding.get("name")?.as_str()?)?.get("value")?;
            Some(Value::Bool(setting_text(live)? == setting_text(binding.get("condition")?)?))
        }
        _ => None,
    }
}

/// A setting as a combo compares it: a checkbox is `"1"`/`"0"`, and a whole number has no decimals.
fn setting_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Bool(flag) => Some(if *flag { "1" } else { "0" }.to_string()),
        Value::Number(number) => Some(match number.as_f64() {
            Some(float) if float.fract() == 0.0 && number.as_i64().is_none() => format!("{float:.0}"),
            _ => number.to_string(),
        }),
        _ => None,
    }
}

/// A setting in the shape of the value it replaces, so the field still deserializes.
///
/// Settings are typed by their control rather than by what they drive: a slider is a number even where
/// it scales a `"0.61400 0.61400 0.61400"` vector (spread to every component). A checkbox says nothing about a
/// vector: 3416928710 ties its ring's `origin` to the switch that shows it, and WE leaves the ring where it was put.
fn coerce_setting(setting: Value, published: Value) -> Value {
    let number = match &setting {
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        Value::Number(number) => number.as_f64(),
        _ => None,
    };
    match (&published, number) {
        (Value::Bool(_), Some(number)) => Value::Bool(number != 0.0),
        (Value::Number(_), Some(number)) => serde_json::Number::from_f64(number).map_or(published, Value::Number),
        (Value::Number(_), None) => setting
            .as_str()
            .and_then(|text| text.trim().parse::<f64>().ok())
            .and_then(serde_json::Number::from_f64)
            .map_or(published, Value::Number),
        (Value::String(vector), Some(number)) => {
            let components = vector.split_whitespace().filter(|part| part.parse::<f64>().is_ok()).count();
            match components {
                2.. if setting.is_boolean() => published,
                0 => Value::String(setting_text(&setting).unwrap_or_default()),
                _ => Value::String(vec![number.to_string(); components].join(" ")),
            }
        }
        (Value::String(_), None) => match setting {
            Value::String(_) => setting,
            _ => published,
        },
        (Value::Bool(_), None) => published,
        _ if setting.is_null() => published,
        _ => setting,
    }
}

/// The root of `scene.json`.
#[derive(Debug, Deserialize)]
pub struct Scene {
    #[serde(default)]
    pub camera: Camera,
    #[serde(default)]
    pub general: General,
    #[serde(default)]
    pub objects: Vec<Object>,
    /// Of the editor's scene format; 5 is the newest, and the oldest name none.
    #[serde(default)]
    pub version: u32,
}

#[derive(Debug, Default, Deserialize)]
pub struct Camera {
    /// Camera position. Under an orthographic projection this is the centre of
    /// the visible rectangle, so it offsets the whole scene.
    #[serde(default)]
    pub eye: Vec3,
    #[serde(default)]
    pub center: Vec3,
    #[serde(default)]
    pub up: Vec3,
}

#[derive(Debug, Default, Deserialize)]
#[expect(clippy::struct_excessive_bools, reason = "scene.json's own switches, one field each")]
pub struct General {
    /// The canvas. Present on every wallpaper-shaped scene; absent means the scene is seen through a perspective
    /// camera, and is laid out in space (`compose::Eye`).
    #[serde(rename = "orthogonalprojection")]
    pub orthographic: Option<Orthographic>,
    #[serde(default)]
    pub clearcolor: Vec3,
    #[serde(default = "r#true")]
    pub clearenabled: bool,
    #[serde(default = "one")]
    pub zoom: f32,
    /// The scene camera's vertical field of view in degrees, and the one a flat scene's perspective particles are seen
    /// with instead. 52 of the library's 111 scenes leave the latter out; that they then get the former is assumed.
    #[serde(default = "field_of_view")]
    pub fov: f32,
    #[serde(default)]
    pub perspectiveoverridefov: Option<f32>,
    /// How near and far that camera sees.
    #[serde(default = "near_plane")]
    pub nearz: f32,
    #[serde(default = "far_plane")]
    pub farz: f32,
    /// The light on a model from above, and from below.
    #[serde(default)]
    pub ambientcolor: Vec3,
    #[serde(default)]
    pub skylightcolor: Vec3,
    /// Scene-wide bloom over the finished frame. On for `scene_example4` and
    /// `scene_example8`, and on the latter it is the whole sunset: without it
    /// the sun is a few lit cloud edges rather than a glow.
    #[serde(default)]
    pub bloom: bool,
    /// Render the frame in floating point. Without it a shader result above 1.0
    /// clamps at the end of every pass, and a bloom threshold has nothing left
    /// to extract — see `pass::Format`.
    #[serde(default)]
    pub hdr: bool,
    #[serde(default = "bloom_strength")]
    pub bloomstrength: f32,
    #[serde(default = "bloom_threshold")]
    pub bloomthreshold: f32,
    #[serde(default = "vec3_one")]
    pub bloomtint: Vec3,
    /// The HDR bloom's own strength/threshold, plus how far it spreads. A scene
    /// with `hdr` set tunes these and leaves the pair above at their defaults —
    /// `scene_example8` writes 0.12/0.55/0.67 here and stock 2.0/0.65 there —
    /// so reading the wrong pair drives the bloom at sixteen times its
    /// intended strength.
    #[serde(default = "bloom_hdr_strength")]
    pub bloomhdrstrength: f32,
    #[serde(default = "bloom_hdr_threshold")]
    pub bloomhdrthreshold: f32,
    #[serde(default = "bloom_hdr_scatter")]
    pub bloomhdrscatter: f32,
    /// How softly its threshold sets in.
    #[serde(default = "bloom_hdr_feather")]
    pub bloomhdrfeather: f32,
    #[serde(default = "bloom_hdr_iterations")]
    pub bloomhdriterations: u32,
    /// Camera parallax: root layers pushed away from a focus point by their `parallaxDepth`
    /// (`compose::Parallax`, plan.md §4.33). On in 3 of the 8 scenes WE crashes on under Wine, ex3 and ex8.
    #[serde(default)]
    pub cameraparallax: bool,
    #[serde(default)]
    pub cameraparallaxamount: f32,
    /// How far the cursor drags the focus point off the canvas centre; negative drags it the other way.
    #[serde(default)]
    pub cameraparallaxmouseinfluence: f32,
    /// How long the parallax takes to follow the pointer, in seconds (`compose::Cursor::follow`).
    #[serde(default)]
    pub cameraparallaxdelay: f32,
    /// Camera shake (`compose::Shake`): on in 8 of a 153-item library, and in ex8.
    #[serde(default)]
    pub camerashake: bool,
    /// The shake's reach, in hundredths of the canvas height.
    #[serde(default)]
    pub camerashakeamplitude: f32,
    /// Its frequency goes with the square of this.
    #[serde(default)]
    pub camerashakespeed: f32,
    /// Changes nothing measurable between 0 and 1 (plan.md §4.35); parsed so that is on record.
    #[serde(default)]
    pub camerashakeroughness: f32,
}

fn field_of_view() -> f32 {
    50.0
}

fn near_plane() -> f32 {
    0.01
}

fn far_plane() -> f32 {
    10_000.0
}

/// The canvas's size in scene units, which shaders know as the screen.
pub fn screen(scene: &Scene) -> (f32, f32) {
    scene.general.orthographic.map_or((1920.0, 1080.0), screen_of)
}

#[expect(clippy::cast_precision_loss, reason = "a canvas is a few thousand units a side")]
pub fn screen_of(canvas: Orthographic) -> (f32, f32) {
    (canvas.width as f32, canvas.height.max(1) as f32)
}

/// `downsample_quarter_bloom.frag`'s own annotation defaults.
fn bloom_strength() -> f32 {
    2.0
}

fn bloom_threshold() -> f32 {
    0.65
}

fn bloom_hdr_strength() -> f32 {
    2.0
}

fn bloom_hdr_threshold() -> f32 {
    1.0
}

fn bloom_hdr_scatter() -> f32 {
    1.619
}

fn bloom_hdr_feather() -> f32 {
    0.1
}

fn bloom_hdr_iterations() -> u32 {
    8
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Orthographic {
    pub width: u32,
    pub height: u32,
}

/// One entry in the scene's object list. Layer order is array order.
///
/// The same struct covers images, particle systems and sound emitters, because
/// that is how the file models them — they are distinguished by which of
/// `image`, `particle` and `sound` is present, not by a type tag.
#[derive(Debug, Deserialize)]
#[expect(clippy::struct_excessive_bools, reason = "the format's own independent flags")]
pub struct Object {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub id: i64,

    /// Id of the object this one is parented to. A scene is a tree, and
    /// `origin`/`scale`/`angles` below are relative to this parent.
    #[serde(default)]
    pub parent: Option<i64>,

    /// The object is one a script makes, the how manieth, and `published` what `getInitialLayerConfig` says of any object, for a
    /// scene that asks (`scene::made`).
    #[serde(default)]
    pub made: Option<i64>,
    #[serde(default)]
    pub published: Option<Value>,

    /// Path to a model JSON, for image layers.
    #[serde(default)]
    pub image: Option<String>,
    /// The film the layer shows instead, and the sound with it: a video wallpaper's (`scene::film`).
    #[serde(skip)]
    pub film: Option<super::film::Film>,
    /// What fills the texture slots of that model's material on this layer alone.
    #[serde(default)]
    pub instance: Option<EffectPass>,
    /// A built-in primitive in place of an image; `quad` is the only one in the library.
    #[serde(default)]
    pub shape: Option<String>,
    /// The parent puppet's bone this object hangs from, by name; `origin` is then relative to that bone.
    #[serde(default)]
    pub attachment: Option<String>,
    /// That bone's resting place in the parent, `(x, y, roll)` in its units, once `scene::load` found it.
    #[serde(skip)]
    pub attached: Option<(f32, f32, f32)>,
    /// Path to a 3D model.
    #[serde(default)]
    pub model: Option<String>,
    /// That model, once `scene::load` read it.
    #[serde(skip)]
    pub mesh: Option<std::sync::Arc<super::mesh::Mesh>>,
    /// The object is the scene's camera, of this name, looking down its own -z.
    #[serde(default)]
    pub camera: Option<String>,
    /// That camera's vertical field of view in degrees.
    #[serde(default)]
    pub fov: Option<f32>,
    /// Path to a particle preset.
    #[serde(default)]
    pub particle: Option<String>,
    /// Per-instance tweaks a scene applies on top of a shared particle preset
    /// (the sliders in WE's own particle panel): emission count, rate, size,
    /// speed and an optional flat colour.
    #[serde(default)]
    pub instanceoverride: Option<InstanceOverride>,
    /// Audio tracks (`sound.rs`), and how they are played: `loop`, `random` or `single`, `random` with a pause of `mintime` to
    /// `maxtime` seconds between two of them. `startsilent` leaves it to a script to start.
    #[serde(default)]
    pub sound: Option<Vec<String>>,
    #[serde(default)]
    pub playbackmode: Option<String>,
    #[serde(default)]
    pub mintime: f32,
    #[serde(default)]
    pub maxtime: f32,
    #[serde(default)]
    pub startsilent: bool,
    #[serde(default = "one")]
    pub volume: f32,

    /// A text layer's string. Usually the design-time preview of a script — see
    /// `scene::text`.
    #[serde(default)]
    pub text: Option<String>,
    /// That script's source, and the properties it was configured with, lifted
    /// clear of the driver strip by `hoist_text_scripts`.
    #[serde(default, rename = "textscript")]
    pub text_script: Option<String>,
    #[serde(default, rename = "textscriptproperties")]
    pub text_script_properties: Option<serde_json::Map<String, Value>>,
    /// Every scripted value on the object, lifted clear of the strip by `hoist_property_scripts`.
    #[serde(default, rename = "propertyscripts")]
    pub scripts: Vec<PropertyScript>,
    /// Every keyframe-animated value on the object, by path.
    #[serde(default, rename = "propertytracks")]
    pub tracks: Vec<PropertyTrack>,
    /// The font: a path inside the package or the engine's assets, or
    /// `systemfont_<family>`.
    #[serde(default)]
    pub font: Option<String>,
    #[serde(default = "text_point_size")]
    pub pointsize: f32,
    #[serde(default)]
    pub horizontalalign: Option<String>,
    #[serde(default)]
    pub verticalalign: Option<String>,
    /// Wrap lines at `maxwidth`, in the layer's own units.
    #[serde(default)]
    pub limitwidth: bool,
    #[serde(default)]
    pub maxwidth: f32,
    /// Draw no more than `maxrows` lines, the last ending in an ellipsis if `limituseellipsis`.
    #[serde(default)]
    pub limitrows: bool,
    #[serde(default)]
    pub maxrows: usize,
    #[serde(default)]
    pub limituseellipsis: bool,
    /// The room around a text in its layer's texture.
    #[serde(default)]
    pub padding: Option<Vec3>,
    /// Layer units added between a text's letters (x) and between its lines (y).
    #[serde(default)]
    pub spacing: Option<Vec3>,
    /// Draw an edge around a text's letters, `outlinethickness` layer units wide.
    #[serde(default)]
    pub outline: bool,
    #[serde(default)]
    pub outlinecolor: Option<Vec3>,
    #[serde(default)]
    pub outlinethickness: f32,
    /// Fill a text's box, padding and all, with `backgroundcolor`. `backgroundbrightness` changes nothing.
    #[serde(default)]
    pub opaquebackground: bool,
    #[serde(default)]
    pub backgroundcolor: Option<Vec3>,

    /// Where the object sits in scene units: its centre, unless `alignment` says otherwise.
    #[serde(default)]
    pub origin: Vec3,
    /// Which edge or corner of an image layer sits at `origin` (`topleft`, `right`, ...); absent or `center`, its
    /// centre. Text has its own two (`horizontalalign`).
    #[serde(default)]
    pub alignment: Option<String>,
    /// Extent in scene units, before `scale`. Absent for non-image objects.
    #[serde(default)]
    pub size: Option<Vec3>,
    #[serde(default = "vec3_one")]
    pub scale: Vec3,
    #[serde(default)]
    pub angles: Vec3,
    /// Per-axis weight of camera parallax (`compose::Parallax`). Only a root object's is read: WE leaves
    /// 3483456356's vinyl widget, whose layers carry (0, 0.5) under a depth-0 root, where it is.
    ///
    /// Left out it is 1, not 0, which the editor writes out: 3689822347's audio bars say nothing, and WE draws them
    /// 120 px further out than their origin, amount 0.21 times their distance from the centre.
    #[serde(default = "vec3_one", rename = "parallaxDepth")]
    pub parallax_depth: Vec3,

    #[serde(default = "one")]
    pub alpha: f32,
    #[serde(default = "vec3_one")]
    pub color: Vec3,
    #[serde(default = "one")]
    pub brightness: f32,
    /// What the compositor multiplies the finished layer's colour by (`lift_brightness`).
    #[serde(skip, default = "one")]
    pub gain: f32,
    #[serde(default = "r#true")]
    pub visible: bool,
    /// Photoshop-style blend of this layer against the frame beneath it, in
    /// `weBlendColor`'s numbering. Distinct from the material's
    /// `translucent`/`additive`, which is GL blend state; this one needs the
    /// destination in the shader. Zero — plain alpha-over — on every corpus
    /// object but four, all in `scene_example8`.
    #[serde(default, rename = "colorBlendMode")]
    pub color_blend_mode: i32,
    /// Light the machine's LEDs with this layer. A text that does is drawn by way of a buffer (`text_buffered`).
    #[serde(default)]
    pub ledsource: bool,

    /// Whether a composition layer starts from the frame beneath it. False starts it transparent, holding only
    /// its own children: 3497488774's notice, which another layer samples and crops. Absent means it copies.
    #[serde(default, rename = "copybackground")]
    pub copy_background: Option<bool>,

    /// Post-process effects. Not applied yet; their presence is what tells the
    /// user the still is missing something.
    #[serde(default)]
    pub effects: Vec<Effect>,
    /// Puppet-warp clips bound to this object. Each names a baked animation id
    /// inside the model's `*_puppet.mdl`; `rate` scales playback speed.
    #[serde(default)]
    pub animationlayers: Vec<AnimationLayer>,
    /// The layer's puppet, once `scene::load` parsed it: for an object that plays clips or that others hang from.
    #[serde(skip)]
    pub puppet: Option<Arc<Puppet>>,
    /// The layer's texture when that is an animated one, filled in by `scene::load` too.
    #[serde(skip)]
    pub sheet: Option<Arc<crate::tex::Sheet>>,
    /// What shines on the layer, for one whose material asks for light; `scene::load` fills it in as well.
    #[serde(skip)]
    pub lit: Option<Arc<crate::scene::light::Lit>>,
    /// For a light: its kind (`lspot`, `lpoint`), how strong it is, and the half angles of its cone in degrees.
    #[serde(default)]
    pub light: Option<String>,
    #[serde(default = "one")]
    pub intensity: f32,
    #[serde(default)]
    pub radius: f32,
    #[serde(default)]
    pub innercone: f32,
    #[serde(default)]
    pub outercone: f32,
    /// Whether the air around it is lit (`light::haze`), how thick that air is and how soon the light fades in it.
    #[serde(default)]
    pub castvolumetrics: bool,
    #[serde(default = "one")]
    pub density: f32,
    #[serde(default = "one")]
    pub volumetricsexponent: f32,
    #[serde(default)]
    pub castshadow: bool,
}

/// One scripted value (`hoist_property_scripts`): where it sits in the object, its source, the
/// `scriptproperties` it was configured with (user bindings already resolved), and its published value.
#[derive(Debug, Clone, Deserialize)]
pub struct PropertyScript {
    pub path: String,
    pub script: String,
    #[serde(default)]
    pub properties: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    pub initial: Value,
}

#[derive(Debug, Deserialize)]
#[expect(clippy::struct_excessive_bools, reason = "scene.json's own switches, one field each")]
pub struct AnimationLayer {
    /// What a script's `getAnimationLayer` calls it.
    #[serde(default)]
    pub name: String,
    /// The baked clip's id inside the puppet `.mdl`.
    #[serde(default)]
    pub animation: Option<u32>,
    #[serde(default = "one")]
    pub rate: f32,
    #[serde(default = "r#true")]
    pub visible: bool,
    #[serde(default = "one")]
    pub blend: f32,
    #[serde(default)]
    pub additive: bool,
    /// Fade in over `blendtime` seconds when it starts, and out before it ends.
    #[serde(default)]
    pub blendin: bool,
    #[serde(default)]
    pub blendout: bool,
    #[serde(default)]
    pub blendtime: f32,
}

/// The clips `object` plays `time` seconds in, as published: every visible one, bottom first.
pub fn published_clips(object: &Object, puppet: &Puppet, time: f32) -> Vec<ClipPose> {
    object
        .animationlayers
        .iter()
        .filter(|layer| layer.visible)
        .filter_map(|layer| {
            let animation = match layer.animation {
                Some(id) => puppet::clip(puppet, id),
                None => puppet.animations.first(),
            }?;
            let frame = puppet::frame_at(animation, time, layer.rate);
            Some(ClipPose { id: animation.id, frame, blend: layer.blend, additive: layer.additive })
        })
        .collect()
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct InstanceOverride {
    #[serde(default = "one")]
    pub count: f32,
    #[serde(default = "one")]
    pub rate: f32,
    #[serde(default = "one")]
    pub size: f32,
    #[serde(default = "one")]
    pub speed: f32,
    #[serde(default = "one")]
    pub lifetime: f32,
    #[serde(default = "one")]
    pub alpha: f32,
    /// Parsed for the record: WE draws a particle no differently for it (plan.md §4.42).
    #[serde(default = "one")]
    pub brightness: f32,
    /// A normalised RGB the preset's own colour is moved to, and its others by as much (`particle::Dye`).
    #[serde(default)]
    pub colorn: Option<Vec3>,
    /// The same out of 255, as scenes without a `version` write it (1416262313's three fogs, 1467733347's fires).
    #[serde(default)]
    pub color: Option<Vec3>,
    /// Control point offsets this instance overrides, by the point's own id,
    /// as gathered by `gather_control_points`. Local to the system, like the
    /// preset's own `controlpoint.offset` they replace — see plan.md §4.27 for
    /// why, since the two corpus users do not settle it on their own.
    #[serde(default)]
    pub controlpoints: [Option<Vec3>; CONTROL_POINTS],
}

/// How many control points a particle system has. Wallpaper Engine's editor
/// exposes eight, and every preset in the corpus declares all eight.
pub const CONTROL_POINTS: usize = 8;

impl Default for InstanceOverride {
    fn default() -> Self {
        InstanceOverride {
            count: 1.0,
            rate: 1.0,
            size: 1.0,
            speed: 1.0,
            lifetime: 1.0,
            alpha: 1.0,
            brightness: 1.0,
            colorn: None,
            color: None,
            controlpoints: [None; CONTROL_POINTS],
        }
    }
}

impl InstanceOverride {
    /// `colorn`, or the older `color`.
    pub fn colour(&self) -> Option<Vec3> {
        let part = |v: f32| v / 255.0;
        self.colorn.or_else(|| self.color.map(|c| Vec3 { x: part(c.x), y: part(c.y), z: part(c.z) }))
    }
}

/// What kind of object this is, by which field is populated.
pub fn is_image(object: &Object) -> bool {
    object.image.is_some()
}

pub fn is_particle(object: &Object) -> bool {
    object.particle.is_some()
}

pub fn is_sound(object: &Object) -> bool {
    object.sound.is_some()
}

pub fn is_text(object: &Object) -> bool {
    object.text.is_some()
}

/// A keyframe track: one channel per component (`c0`..`c2`), so a vector property animates each on its own.
///
/// The control points carry bezier tangents (`back`/`front`), and 233 of the library's 541 segments bend
/// by more than 2 % of their own rise.
#[derive(Debug, Clone, Deserialize)]
pub struct Track {
    #[serde(default)]
    pub c0: Vec<Keyframe>,
    #[serde(default)]
    pub c1: Vec<Keyframe>,
    #[serde(default)]
    pub c2: Vec<Keyframe>,
    #[serde(default)]
    pub options: TrackOptions,
    /// The keyframes are offsets from the published value rather than values: 3438699689's letterbox
    /// bars keyframe `origin.y` from 0 to 730 over a published 1440.
    #[serde(default)]
    pub relative: bool,
}

/// One animated value (`hoist_property_scripts`): where it sits in the object, as a script's path does.
#[derive(Debug, Clone, Deserialize)]
pub struct PropertyTrack {
    pub path: String,
    pub track: Track,
    /// A script drives the value too, and what it makes of the track is the value.
    #[serde(default)]
    pub scripted: bool,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct Keyframe {
    #[serde(default)]
    pub frame: f32,
    #[serde(default)]
    pub value: f32,
    /// Towards the key before.
    #[serde(default)]
    pub back: Tangent,
    /// Towards the key after.
    #[serde(default)]
    pub front: Tangent,
}

/// A bezier handle, relative to its key: `x` as a fraction of the segment (never past its other end), `y` in
/// the value's units.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct Tangent {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub x: f32,
    #[serde(default)]
    pub y: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrackOptions {
    #[serde(default = "track_fps")]
    pub fps: f32,
    #[serde(default)]
    pub length: f32,
    /// `"single"` plays once and holds; anything else repeats.
    #[serde(default)]
    pub mode: String,
    /// Waits at its first frame until something plays it — a script, or the cursor (a hover animation).
    #[serde(default)]
    pub startpaused: bool,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub events: Vec<ClipEvent>,
    /// The sibling value whose animation this one belongs to, and plays with.
    #[serde(default)]
    pub parent: Option<TrackLink>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrackLink {
    pub key: String,
}

impl Default for TrackOptions {
    fn default() -> Self {
        TrackOptions {
            fps: track_fps(),
            length: 0.0,
            mode: String::new(),
            startpaused: false,
            name: String::new(),
            events: Vec::new(),
            parent: None,
        }
    }
}

fn track_fps() -> f32 {
    60.0
}

/// The frame `track` is on `seconds` in, when no script plays it.
pub fn frame_at(track: &Track, seconds: f32) -> f32 {
    if track.options.startpaused {
        return 0.0;
    }
    let frame = seconds * track.options.fps.max(1e-3);
    let length = track.options.length;
    match track.options.mode.as_str() {
        _ if length <= 0.0 => frame,
        "single" => frame.min(length),
        "mirror" => {
            let cycle = frame.rem_euclid(length * 2.0);
            if cycle <= length { cycle } else { length * 2.0 - cycle }
        }
        _ => frame.rem_euclid(length),
    }
}

/// Sample channel `channel` (0..=2) of `track` at `frame`, or `None` when that channel has no keyframes.
pub fn sample_channel(track: &Track, channel: usize, frame: f32) -> Option<f32> {
    let keys = match channel {
        0 => &track.c0,
        1 => &track.c1,
        _ => &track.c2,
    };
    let first = keys.first()?;
    let last = keys.last()?;
    if frame <= first.frame {
        return Some(first.value);
    }
    if frame >= last.frame {
        return Some(last.value);
    }
    let pair = keys.windows(2).find(|pair| frame <= pair[1].frame)?;
    let (a, b) = (pair[0], pair[1]);
    let span = b.frame - a.frame;
    Some(if span <= 0.0 { b.value } else { ease(a, b, (frame - a.frame) / span) })
}

/// The value `x` of the way (0..1) from key `a` to key `b`, along the bezier their tangents bend. A tangent's `x` is a share of
/// half the way, and its `y` is in the value's own units (ten curves recorded, plan.md §4.50).
fn ease(a: Keyframe, b: Keyframe, x: f32) -> f32 {
    if !a.front.enabled && !b.back.enabled {
        return a.value + (b.value - a.value) * x;
    }
    let handle = |tangent: Tangent| if tangent.enabled { (tangent.x, tangent.y) } else { (0.0, 0.0) };
    let ((front_x, front_y), (back_x, back_y)) = (handle(a.front), handle(b.back));
    let (x1, x2) = ((front_x / 2.0).clamp(0.0, 1.0), (1.0 + back_x / 2.0).clamp(0.0, 1.0));
    let bezier = |p0: f32, p1: f32, p2: f32, p3: f32, t: f32| {
        let u = 1.0 - t;
        u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3
    };
    // With both handles inside the segment `x` only ever grows with `t`, so halving finds it.
    let (mut low, mut high) = (0.0f32, 1.0f32);
    for _ in 0..24 {
        let middle = f32::midpoint(low, high);
        if bezier(0.0, x1, x2, 1.0, middle) < x { low = middle } else { high = middle }
    }
    bezier(a.value, a.value + front_y, b.value + back_y, b.value, f32::midpoint(low, high))
}

/// Wallpaper Engine's own default point size for a text layer.
fn text_point_size() -> f32 {
    32.0
}

/// A human name for an object: its `name` when it has one, else `object <id>`.
pub fn label(object: &Object) -> String {
    if object.name.is_empty() {
        format!("object {}", object.id)
    } else {
        object.name.clone()
    }
}

/// Whether WE draws this text into a buffer that starts from the frame beneath it (`LiveLayer::ink` in `simulate`), as it does
/// for effects, a blend mode or `ledsource`; what is translucent comes out of it fainter (plan.md §4.45).
pub fn text_buffered(object: &Object) -> bool {
    object.ledsource || object.color_blend_mode != 0 || visible_effects(object).next().is_some()
}

/// Effects that would actually be drawn.
pub fn visible_effects(object: &Object) -> impl Iterator<Item = &Effect> {
    object.effects.iter().filter(|effect| effect.visible)
}

/// The effects `simulate` prepares, with their places: the visible ones, and those a script of the object may show, as a new
/// album cover does (3113287126, 3483456356).
pub fn live_effects(object: &Object) -> impl Iterator<Item = (usize, &Effect)> {
    let switched = |index: usize| object.scripts.iter().any(|script| script.path == format!("effects.{index}.visible"));
    object.effects.iter().enumerate().filter(move |&(index, effect)| effect.visible || switched(index))
}

impl Object {
    /// The covers the layer or its effects show (`EffectPass::cover`).
    pub fn covers(&self) -> impl Iterator<Item = usize> {
        let passes = self.instance.iter().chain(self.effects.iter().flat_map(|effect| &effect.passes));
        passes.flat_map(|pass| (0..pass.usertextures.len()).filter_map(|slot| pass.cover(slot)))
    }
}

#[derive(Debug, Deserialize)]
pub struct Effect {
    #[serde(default)]
    pub name: String,
    /// Path to the effect definition inside the package.
    #[serde(default)]
    pub file: String,
    #[serde(default = "r#true")]
    pub visible: bool,
    #[serde(default)]
    pub passes: Vec<EffectPass>,
}

#[derive(Debug, Deserialize)]
pub struct EffectPass {
    /// Material keys bound to shader uniforms for this pass.
    #[serde(default)]
    pub constantshadervalues: Map<String, Value>,
    /// Combo values the wallpaper picked for this pass, overriding the
    /// shader's own `[COMBO]` defaults. This is how a separable blur's second
    /// pass is told to run vertically: `godrays`, `shine` and `blurprecise`
    /// all write `{"VERTICAL": 1}` here, and without it both halves of the
    /// gaussian blur the same axis.
    #[serde(default)]
    pub combos: Map<String, Value>,
    /// Texture slots, indexed by slot number: `textures[1]` is `g_Texture1`.
    /// Entry 0 stands for `g_Texture0`, which is always the previous pass, and
    /// is written as `null`. `null` elsewhere means "use the shader's own
    /// annotation default", e.g. `util/noflow`.
    ///
    /// The corpus pins the indexing down: `shake`'s pass writes `util/white`
    /// at index 2 and `godrays_downsample2`'s writes `util/clouds_256` at
    /// index 2, each the declared default of that shader's `g_Texture2`.
    #[serde(default)]
    pub textures: Vec<Option<String>>,
    /// What replaces a slot's texture, by slot number: a picture the user chose, or one of the system's.
    #[serde(default)]
    pub usertextures: Vec<Value>,
}

impl EffectPass {
    /// Which cover of the song that is playing fills `slot`, if one does: 0 is this song's, 1 the one before it. The slot's
    /// own texture shows until there is one.
    pub fn cover(&self, slot: usize) -> Option<usize> {
        match self.usertextures.get(slot)?.get("name")?.as_str()? {
            "$mediaThumbnail" => Some(0),
            "$mediaPreviousThumbnail" => Some(1),
            _ => None,
        }
    }
}

/// `effects/<name>/effect.json` — names the material(s) an effect instance's
/// passes run, one per entry in `EffectPass` above, in the same order.
#[derive(Debug, Deserialize)]
pub struct EffectDefinition {
    #[serde(default)]
    pub passes: Vec<EffectDefinitionPass>,
    /// Intermediate render targets the passes write to and read back.
    #[serde(default)]
    pub fbos: Vec<EffectFbo>,
}

/// One intermediate render target. `scale` is a divisor on the layer's size,
/// not a multiplier: `blur` does its gaussian at 4 (quarter resolution) and
/// `godrays`/`shine` at 2. Ignoring it does not merely cost sharpness — the
/// blur offsets are in texels of *this* target, so running the same pass at
/// full size blurs by a quarter as much.
#[derive(Debug, Deserialize)]
pub struct EffectFbo {
    pub name: String,
    #[serde(default = "one")]
    pub scale: f32,
    /// The longer side at most, in place of `scale`: the simulations of `cursorripple` and `fluidsimulation`.
    #[serde(default)]
    pub fit: Option<u32>,
    #[serde(default)]
    pub format: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct EffectDefinitionPass {
    /// Path to the `materials/*.json` this pass renders with. Absent on a pass
    /// that is a render-target command instead of a draw: `motionblur` writes
    /// `{"command":"copy","target":"_rt_FullCompoBuffer1", ...}` to carry its
    /// accumulation buffer over to the next frame. Such a pass has no entry in
    /// the scene's own `passes` list either — `scene_example3` gives motionblur
    /// two, for the three here.
    #[serde(default)]
    pub material: Option<String>,
    /// What such a command does and what it takes from; `target` is what it writes.
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    /// The `fbos` entry this pass renders into. Absent means the chain's own
    /// output, which is what the last pass of an effect writes.
    #[serde(default)]
    pub target: Option<String>,
    /// Where this pass's sampler slots come from. This — not the scene's
    /// `textures[]` — is what decides a pass's inputs: `godrays`'s combine
    /// pass binds its half-res rays at slot 0 and `previous` at slot 1, and
    /// `blur`'s binds `previous` at slot 2.
    #[serde(default)]
    pub bind: Vec<EffectBind>,
    /// Combos the effect must have for this pass to run, any one of the sets. The scene has an entry for it all the same.
    #[serde(default)]
    pub conditions: Vec<std::collections::BTreeMap<String, i64>>,
}

impl EffectDefinitionPass {
    /// Whether an effect with these passes runs this one: `fluidsimulation` makes its normals only for `LIGHTING`.
    pub fn runs(&self, passes: &[EffectPass]) -> bool {
        let chosen = |(name, value): (&String, &i64)| {
            passes.iter().find_map(|pass| pass.combos.get(name)?.as_i64()).unwrap_or(0) == *value
        };
        self.conditions.is_empty() || self.conditions.iter().any(|set| set.iter().all(chosen))
    }
}

/// One entry of a pass's `bind` list. `name` is either `"previous"` — the
/// image the *effect* was handed, not the previous pass's output — or one of
/// the effect's own `fbos`.
#[derive(Debug, Deserialize)]
pub struct EffectBind {
    pub name: String,
    #[serde(default)]
    pub index: usize,
}

/// `models/*.json` — the indirection between an object and its material.
#[derive(Debug, Deserialize)]
pub struct Model {
    pub material: String,
    /// Take the layer's extent from the texture rather than from `size`.
    #[serde(default)]
    pub autosize: bool,
    /// Path to a binary `*_puppet.mdl` when the layer is a warp puppet.
    #[serde(default)]
    pub puppet: Option<String>,
    /// A packaged model standing in for a solid-colour layer, whose material
    /// (`materials/util/solidlayer_instance*.json`) ships with the program.
    #[serde(default)]
    pub solidlayer: bool,
}

/// `materials/*.json`.
#[derive(Debug, Default, Deserialize)]
pub struct Material {
    #[serde(default)]
    pub passes: Vec<MaterialPass>,
}

#[derive(Debug, Deserialize)]
pub struct MaterialPass {
    #[serde(default)]
    pub shader: String,
    #[serde(default)]
    pub blending: String,
    /// Texture names, relative to `materials/` and without the `.tex`
    /// extension. A slot may be null when the shader supplies it another way.
    #[serde(default)]
    pub textures: Vec<Option<String>>,
    /// Combo values the material pins on its shader.
    #[serde(default)]
    pub combos: Map<String, Value>,
    #[serde(default)]
    pub constantshadervalues: Map<String, Value>,
}

/// The texture the layer is actually made of: slot 0 of the first pass.
pub fn base_texture(material: &Material) -> Option<&str> {
    texture_slot(material, 0)
}

/// What the first pass binds at `slot`.
pub fn texture_slot(material: &Material, slot: usize) -> Option<&str> {
    material.passes.first()?.textures.get(slot)?.as_deref().filter(|name| !name.is_empty())
}

/// A number the first pass sets on its shader.
#[expect(clippy::cast_possible_truncation, reason = "shader values are f32 on the GPU anyway")]
pub fn shader_value(material: &Material, key: &str) -> Option<f32> {
    material.passes.first()?.constantshadervalues.get(key)?.as_f64().map(|value| value as f32)
}

/// How a layer's pixels combine with what is already on the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Blend {
    /// Standard alpha "over". WE's `translucent`, and also `normal` — no
    /// corpus scene leans on `normal`'s opaque-replace nuance, so folding it
    /// in here keeps flat scenes byte-identical.
    #[default]
    Over,
    /// `dst + src·srcAlpha`, saturating. How WE draws glow and particle layers.
    Add,
}

/// The blend mode string WE records for a material pass.
pub fn parse_blend(name: &str) -> Blend {
    match name {
        "additive" => Blend::Add,
        _ => Blend::Over,
    }
}

/// The blend mode of the layer's base pass (slot 0 of the first pass).
pub fn base_blend(material: &Material) -> Blend {
    material.passes.first().map_or(Blend::Over, |pass| parse_blend(&pass.blending))
}

/// Whether the material's base pass refracts the frame behind it.
///
/// `genericparticle.frag` under `#if REFRACT` binds `_rt_FullFrameBuffer` and
/// finishes with `color.rgb *= texSample2D(g_Texture3, refractTexCoord).rgb` —
/// the particle shows what is behind it, bent by its normal map, rather than
/// covering it. A white sprite over a dark sky therefore disappears, which is
/// why `scene_example8`'s wet snow is invisible in Wallpaper Engine and was a
/// field of white discs here. Nine of `scene_example6`'s particle materials
/// declare it too.
pub fn base_refracts(material: &Material) -> bool {
    material.passes.first().is_some_and(|pass| {
        pass.combos.get("REFRACT").and_then(Value::as_i64).unwrap_or(0) != 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `track`'s first channel, `seconds` in.
    fn sample(track: &Track, seconds: f32) -> Option<f32> {
        sample_channel(track, 0, frame_at(track, seconds))
    }

    /// Recorded: such a text at 0.4 shows at 0.064, and one of its own at 0.4 (plan.md §4.45).
    #[test]
    fn a_text_that_lights_leds_or_blends_is_buffered() {
        let buffered = |fields: &str| {
            let object: Object = crate::json::from_slice(format!(r#"{{"text":"a"{fields}}}"#).as_bytes()).unwrap();
            text_buffered(&object)
        };
        assert_eq!(["", r#","ledsource":true"#, r#","colorBlendMode":7"#, r#","ledsource":false"#].map(buffered), [false, true, true, false]);
    }

    #[test]
    fn a_tangent_bends_the_segment_it_leaves() {
        // 3438699689's sliding bars: 230 units over 58 frames, eased by handles that overlap.
        let key = |frame, value, back, front| Keyframe { frame, value, back, front };
        let tangent = |x, y| Tangent { enabled: true, x, y };
        let straight = [key(0.0, 0.0, Tangent::default(), Tangent::default()), key(58.0, 230.0, Tangent::default(), Tangent::default())];
        let eased = [key(0.0, 0.0, Tangent::default(), tangent(0.5, 0.0)), key(58.0, 230.0, tangent(-0.5, 0.0), Tangent::default())];
        let at = |keys: &[Keyframe], frame| {
            let track = Track { c0: keys.to_vec(), c1: Vec::new(), c2: Vec::new(), options: TrackOptions::default(), relative: false };
            sample_channel(&track, 0, frame).unwrap()
        };
        assert!((at(&straight, 14.5) - 57.5).abs() < 1e-3);
        assert!((at(&eased, 29.0) - 115.0).abs() < 0.01, "an even ease crosses the middle on time");
        assert!((at(&eased, 14.5) / 230.0 - 0.182).abs() < 2e-3, "and sets off as slowly as in WE, got {}", at(&eased, 14.5));
        assert_eq!((at(&eased, 0.0), at(&eased, 58.0)), (0.0, 230.0));
    }

    #[test]
    fn a_value_with_a_script_and_a_track_keeps_both() {
        let scene = parse_published(
            br#"{"objects":[{"image":"models/a.json","scale":{"value":"1 1 1","script":"export function init(v) {}",
                "animation":{"c0":[{"frame":0,"value":0}],"options":{"name":"pop","startpaused":true}}}}]}"#,
        )
        .unwrap();
        let object = &scene.objects[0];
        assert_eq!((object.scripts.len(), object.tracks.len()), (1, 1));
        assert!(object.tracks[0].scripted && object.tracks[0].track.options.name == "pop");
    }

    fn parse_published(bytes: &[u8]) -> Result<Scene, serde_json::Error> {
        parse_scene(bytes, &Map::new())
    }

    #[test]
    fn parses_a_three_component_vector() {
        assert_eq!(
            parse_vec3("3840.00000 2160.00000 0.00000"),
            Some(Vec3 { x: 3840.0, y: 2160.0, z: 0.0 })
        );
    }

    #[test]
    fn pads_shorter_vectors_with_zero() {
        // Two-component vectors are written for anything flat, e.g. `size`.
        assert_eq!(parse_vec3("206 74"), Some(Vec3 { x: 206.0, y: 74.0, z: 0.0 }));
        assert_eq!(parse_vec3("-1.5"), Some(Vec3 { x: -1.5, y: 0.0, z: 0.0 }));
    }

    #[test]
    fn rejects_junk_and_overlong_vectors() {
        assert_eq!(parse_vec3("1 2 3 4"), None);
        assert_eq!(parse_vec3("left right"), None);
        assert_eq!(parse_vec3(""), None);
    }

    #[test]
    fn a_scalar_deserializes_as_a_uniform_vector() {
        // `scale` is sometimes a bare number rather than a vector string.
        let value: Vec3 = serde_json::from_str("2.5").unwrap();
        assert_eq!(value, Vec3::splat(2.5));
    }

    #[test]
    fn object_defaults_match_wallpaper_engine() {
        // Most objects omit most fields; the defaults have to be the identity
        // transform or every such layer renders wrong.
        let object: Object = serde_json::from_str(r#"{"name":"x"}"#).unwrap();
        assert_eq!(object.scale, Vec3::splat(1.0));
        assert_eq!(object.color, Vec3::splat(1.0));
        assert_eq!(object.alpha, 1.0);
        assert_eq!(object.brightness, 1.0);
        assert!(object.visible);
        assert!(object.size.is_none());
    }

    #[test]
    fn a_user_bound_value_parses_as_the_value_it_wraps() {
        // scene_example3 hides its girl layer behind a "girl" checkbox, and
        // scene_example4 binds a cloud's opacity to a slider.
        let scene = parse_published(
            br#"{"objects":[
                {"image":"models/a.json","visible":{"user":"girl","value":false}},
                {"image":"models/b.json","alpha":{"user":"opacity","value":0.25},
                 "color":{"user":"color","value":"0.5 0.25 1.0"}}
            ]}"#,
        )
        .unwrap();

        assert!(!scene.objects[0].visible);
        assert_eq!(scene.objects[1].alpha, 0.25);
        assert_eq!(scene.objects[1].color, Vec3 { x: 0.5, y: 0.25, z: 1.0 });
    }

    /// Workshop item 1195626192 writes `"bloomstrength": null`, which failed the whole scene.
    #[test]
    fn a_null_field_takes_its_default() {
        let scene = parse_published(br#"{"general":{"bloomstrength":null,"clearenabled":null},"objects":[]}"#).unwrap();
        assert_eq!(scene.general.bloomstrength, 2.0);
        assert!(scene.general.clearenabled);
    }

    /// Workshop item 3307673833 (Magic-Hat) binds a particle's colour with `"user": null`.
    #[test]
    fn a_null_driver_still_unwraps_its_value() {
        let scene = parse_published(
            br#"{"objects":[{"image":"models/a.json","color":{"user":null,"value":"0.5 0.25 1.0"}}]}"#,
        )
        .unwrap();
        assert_eq!(scene.objects[0].color, Vec3 { x: 0.5, y: 0.25, z: 1.0 });
    }

    #[test]
    fn a_scripted_or_animated_value_falls_back_to_its_static_default() {
        // `scene_example6` drives a layer's origin from inline JavaScript and
        // `scene_example8` drives a strength from a keyframe track; both write
        // the published value beside the driver.
        let scene = parse_published(
            br#"{"objects":[
                {"image":"models/a.json","origin":{"script":"export function update(v){return v}",
                 "scriptproperties":{"x":0.5},"value":"1362.5 736.7 0.0"},
                 "alpha":{"animation":{"c0":[{"frame":0,"value":1}],
                                       "options":{"fps":60,"length":420,"mode":"single"}},"value":0.25}}
            ]}"#,
        )
        .unwrap();

        assert_eq!(scene.objects[0].origin, Vec3 { x: 1362.5, y: 736.7, z: 0.0 });
        assert_eq!(scene.objects[0].alpha, 0.25);
    }

    #[test]
    fn an_alpha_track_survives_the_strip_that_flattens_everything_else() {
        // The strip collapses driven values to their published one, which is
        // right for a slider and wrong for a fade: every control point carries
        // `frame`, itself a driver key, so an unprotected track would come back
        // as a list of bare numbers.
        let scene = parse_published(
            br#"{"objects":[
                {"image":"models/a.json",
                 "alpha":{"animation":{"c0":[{"frame":0,"value":1},{"frame":420,"value":0}],
                                       "options":{"fps":60,"length":420,"mode":"single"}},"value":1.0}}
            ]}"#,
        )
        .unwrap();

        let track = &scene.objects[0].tracks[0].track;
        assert_eq!(track.c0.len(), 2);
        // `scene_example8`'s intro watermark fades over seven seconds; halfway
        // in it is half gone, and past the end it stays gone.
        assert!((sample(track, 0.0).unwrap() - 1.0).abs() < 1e-6);
        assert!((sample(track, 3.5).unwrap() - 0.5).abs() < 1e-3);
        assert!((sample(track, 30.0).unwrap() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn a_looping_track_wraps_instead_of_holding() {
        let scene = parse_published(
            br#"{"objects":[
                {"image":"models/a.json",
                 "alpha":{"animation":{"c0":[{"frame":0,"value":0},{"frame":60,"value":1}],
                                       "options":{"fps":60,"length":60,"mode":"loop"}},"value":1.0}}
            ]}"#,
        )
        .unwrap();

        let track = &scene.objects[0].tracks[0].track;
        // At 2.5s a one-second loop is halfway through its second repeat.
        assert!((sample(track, 2.5).unwrap() - 0.5).abs() < 1e-3);
    }

    #[test]
    fn a_uniform_table_is_not_mistaken_for_a_driven_value() {
        // `constantshadervalues` is a free-form map, so a shader uniform may
        // simply be called "value"; without a driver key beside it there is
        // nothing to unwrap.
        let scene = parse_published(
            br#"{"objects":[{"image":"models/a.json","effects":[{"file":"e.json",
                "passes":[{"constantshadervalues":{"value":0.75}}]}]}]}"#,
        )
        .unwrap();

        let pass = &scene.objects[0].effects[0].passes[0];
        assert_eq!(pass.constantshadervalues["value"], Value::from(0.75));
    }

    #[test]
    fn user_bindings_are_stripped_wherever_they_appear() {
        // The wrapper reaches keys no struct here names, and `user` is itself a
        // map when a layer is tied to one setting of a combo.
        let scene = parse_published(
            br#"{"objects":[{
                "image":"models/a.json",
                "visible":{"user":{"name":"clock","condition":"1"},"value":true},
                "pointsize":{"user":"size","value":30.0},
                "effects":[{"file":"effects/blur/effect.json","passes":[
                    {"constantshadervalues":{"scale":{"user":"blur","value":"0.4 0.4"}}}
                ]}]
            }]}"#,
        )
        .unwrap();

        let object = &scene.objects[0];
        assert!(object.visible);
        assert_eq!(
            object.effects[0].passes[0].constantshadervalues["scale"],
            Value::String("0.4 0.4".to_string())
        );
    }

    #[test]
    fn scripted_and_animated_values_are_kept_by_path() {
        let scene = parse_published(
            br#"{"objects":[{"image":"models/a.json",
                "visible":{"script":"export function update() { return true; }","value":false},
                "origin":{"animation":{"c0":[{"frame":0,"value":0,"back":{"x":1}},{"frame":30,"value":-12}],
                    "c1":[{"frame":0,"value":5}],"options":{"fps":30,"length":60,"mode":"single"}},"value":"0 5 0"},
                "effects":[{"file":"effects/blend/effect.json","passes":[{"constantshadervalues":{"multiply":
                    {"script":"export function update(v) { return 0; }","scriptproperties":{"k":{"user":"x","value":2}},
                     "value":1}}}]}]}]}"#,
        )
        .unwrap();
        let object = &scene.objects[0];
        assert!(!object.visible, "the published value still stands for a renderer without scripts");
        let paths: Vec<&str> = object.scripts.iter().map(|script| script.path.as_str()).collect();
        assert_eq!(paths, ["effects.0.passes.0.constantshadervalues.multiply", "visible"]);
        assert_eq!(object.scripts[0].properties.as_ref().unwrap()["k"], Value::from(2), "bindings in it resolve");
        assert_eq!(object.scripts[0].initial, Value::from(1));
        assert_eq!(object.tracks[0].path, "origin");
        let track = &object.tracks[0].track;
        assert_eq!(sample_channel(track, 0, frame_at(track, 0.5)), Some(-6.0));
        assert_eq!(sample_channel(track, 1, frame_at(track, 0.5)), Some(5.0));
        assert_eq!(sample_channel(track, 2, frame_at(track, 0.5)), None);
    }

    #[test]
    fn a_user_bound_value_takes_its_setting_over_the_published_one() {
        // scene_example4 publishes its cloud opacity as 0.3 but ships the slider at 0.2, and blurs by a
        // slider that is one number where the uniform is two.
        let properties = serde_json::from_str::<Map<String, Value>>(
            r#"{"cloud":{"type":"slider","value":0.2},"blur":{"type":"slider","value":0.5},
                "media":{"type":"bool","value":false},"weather":{"type":"combo","value":2},
                "tint":{"type":"color","value":"0.1 0.2 0.3"},"depth":{"type":"bool","value":false}}"#,
        )
        .unwrap();
        let scene = parse_scene(
            br#"{"objects":[
                {"image":"models/a.json","visible":{"user":"media","value":true},"alpha":{"user":"cloud","value":0.3},
                 "color":{"user":"tint","value":"1 1 1"},"parallaxDepth":{"user":"depth","value":"1 1"},
                 "effects":[{"file":"effects/blur/effect.json","passes":[
                    {"constantshadervalues":{"scale":{"user":"blur","value":"0.4 0.4"}}}]}]},
                {"image":"models/b.json","visible":{"user":{"name":"weather","condition":"2"},"value":false},
                 "alpha":{"user":"gone","value":0.5}}
            ]}"#,
            &properties,
        )
        .unwrap();

        let (first, second) = (&scene.objects[0], &scene.objects[1]);
        assert!(!first.visible);
        assert_eq!(first.alpha, 0.2);
        assert_eq!(first.color, Vec3 { x: 0.1, y: 0.2, z: 0.3 });
        assert_eq!(first.effects[0].passes[0].constantshadervalues["scale"], Value::String("0.5 0.5".to_string()));
        assert!(second.visible, "combo choice 2 is the one selected");
        assert_eq!(second.alpha, 0.5, "a setting the project lacks keeps the published value");
        let depth = first.parallax_depth;
        assert_eq!((depth.x, depth.y), (1.0, 1.0), "a checkbox is no vector");
    }

    #[test]
    fn object_kind_comes_from_which_field_is_present() {
        let image: Object = serde_json::from_str(r#"{"image":"models/a.json"}"#).unwrap();
        let particle: Object =
            serde_json::from_str(r#"{"particle":"particles/presets/ember.json"}"#).unwrap();
        let sound: Object = serde_json::from_str(r#"{"sound":["sounds/a.mp3"]}"#).unwrap();

        assert!(is_image(&image) && !is_particle(&image) && !is_sound(&image));
        assert!(is_particle(&particle) && !is_image(&particle));
        assert!(is_sound(&sound) && !is_image(&sound));
    }

    #[test]
    fn an_effect_pass_may_be_a_command_rather_than_a_material() {
        // motionblur's middle pass copies one render target to another; a
        // definition that fails to parse takes the layer's whole chain with it.
        let definition: EffectDefinition = serde_json::from_str(
            r#"{"passes":[
                {"material":"materials/effects/motionblur_accumulation.json","target":"_rt_FullCompoBuffer2"},
                {"command":"copy","target":"_rt_FullCompoBuffer1","source":"_rt_FullCompoBuffer2"},
                {"material":"materials/effects/motionblur_combine.json"}
            ]}"#,
        )
        .unwrap();

        assert_eq!(definition.passes.len(), 3);
        assert!(definition.passes[1].material.is_none());
    }

    #[test]
    fn reads_the_base_texture_out_of_a_material() {
        let material: Material = serde_json::from_str(
            r#"{"passes":[{"shader":"genericimage2","textures":["yilaina",null]}]}"#,
        )
        .unwrap();
        assert_eq!(base_texture(&material), Some("yilaina"));
    }

    #[test]
    fn blend_mode_comes_from_the_first_pass() {
        let additive: Material =
            serde_json::from_str(r#"{"passes":[{"blending":"additive","textures":["glow"]}]}"#).unwrap();
        assert_eq!(base_blend(&additive), Blend::Add);

        // `translucent`, `normal` and an absent string all mean plain "over".
        for value in ["translucent", "normal", ""] {
            let material: Material =
                serde_json::from_str(&format!(r#"{{"passes":[{{"blending":{value:?}}}]}}"#)).unwrap();
            assert_eq!(base_blend(&material), Blend::Over, "for {value:?}");
        }

        let no_pass: Material = serde_json::from_str(r#"{"passes":[]}"#).unwrap();
        assert_eq!(base_blend(&no_pass), Blend::Over);
    }

    #[test]
    fn a_material_with_no_texture_has_no_base() {
        // Solid-colour layers and effect-only passes both look like this.
        let empty: Material = serde_json::from_str(r#"{"passes":[{"textures":[null]}]}"#).unwrap();
        assert_eq!(base_texture(&empty), None);

        let blank: Material = serde_json::from_str(r#"{"passes":[{"textures":[""]}]}"#).unwrap();
        assert_eq!(base_texture(&blank), None);
    }
}
