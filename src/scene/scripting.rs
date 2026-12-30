//! `SceneScript`: the JavaScript a wallpaper runs every frame to drive its own values.
//!
//! Any value in `scene.json` can be a script instead of a number (`model::PropertyScript`), and 53 of an
//! 87-scene library use one: `visible` 277 times, `scale` 267, `origin` 257, `alpha` 189. Each is an ES
//! module that WE calls `init(value)` on once and `update(value)` on every frame, taking what comes back as
//! the property's new value. They reach one another through `shared`, other layers through
//! `thisScene.getLayer`, and the host through `engine` (clock, time of day, canvas, user settings, audio,
//! timers) — `scripting.js` is that host.
//!
//! One `QuickJS` context runs the whole scene, since `shared` and the layers are scene-wide; each script is
//! wrapped in a function of its own, which is the isolation a module would have given it. A script that
//! fails to load or throws is dropped from then on, and its value stays wherever it last was — at worst
//! the published value, which is where a scene without scripting was.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use regex::Regex;
use rquickjs::{Context, Ctx, Function, Runtime};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::scene::model::{self, Object, PropertyTrack, Scene, Track};
use crate::scene::puppet::{self, ClipPose, Mode};

const HOST: &str = include_str!("scripting.js");

/// The functions of a script that the host calls.
const EXPORTS: [&str; 15] = [
    "init",
    "update",
    "applyUserProperties",
    "cursorMove",
    "cursorEnter",
    "cursorLeave",
    "cursorDown",
    "cursorUp",
    "cursorClick",
    "animationEvent",
    "mediaStatusChanged",
    "mediaPlaybackChanged",
    "mediaPropertiesChanged",
    "mediaThumbnailChanged",
    "mediaTimelineChanged",
];

/// How long one call into the scripts may run before it is interrupted: a script stuck in a loop costs
/// a frame, not the wallpaper.
const BUDGET: Duration = Duration::from_millis(250);

/// A layer as the scripts left it after a step, `angles` back in radians. Index-aligned with `scene.objects`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LayerState {
    pub visible: bool,
    pub alpha: f32,
    pub origin: [f32; 3],
    pub scale: [f32; 3],
    pub angles: [f32; 3],
    pub color: [f32; 3],
    pub depth: [f32; 2],
    pub text: Option<String>,
    /// Its `horizontalalign` and `verticalalign`.
    pub align: Option<(String, String)>,
    /// The puppet clips it plays, bottom first; empty without any, or when the scripts hid them all.
    pub clips: Vec<ClipPose>,
    /// The frame each of the object's `tracks` is on.
    pub tracks: Vec<f32>,
    /// The frame its animated texture is on, if it has one.
    pub sheet: Option<usize>,
    /// How many seconds its video has played, once a script has taken hold of it.
    pub video: Option<f32>,
    /// What it had a particle system emit (`particle::Placement::released`).
    pub released: Vec<(f32, u64, u32)>,
    /// A sound layer's: whether it plays (0), waits (1) or has stopped (2), how often it was started, and its volume.
    pub sound: Option<(u8, u32, f32)>,
}

/// The scene's bloom as the scripts left it.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct SceneBloom {
    pub on: bool,
    pub strength: f32,
    pub threshold: f32,
}

/// One step's result.
#[derive(Debug, Deserialize)]
pub struct Frame {
    pub layers: Vec<LayerState>,
    /// The value of each script not bound to a layer field (an effect uniform, say), in registration order.
    pub values: Vec<Value>,
    /// Why each script stopped, if it did.
    pub failures: Vec<Option<String>>,
    /// What the scripts logged through `console`, capped.
    pub messages: Vec<String>,
    /// `None` while the scripts leave the published bloom alone.
    pub bloom: Option<SceneBloom>,
}

/// Where each registered script sits: `(object index, path)`, in the order `Frame::values` lists them.
pub type Bindings = Vec<(usize, String)>;

pub struct ScriptHost {
    // Declared before `runtime` so the context is dropped first.
    context: Context,
    runtime: Runtime,
    deadline: Rc<Cell<Option<Instant>>>,
    pub bindings: Bindings,
    /// Scripts that did not even compile, with why.
    pub load_failures: Vec<String>,
}

/// The scene's scripts, loaded and `init`ed, or `None` when it has none.
///
/// `properties` is `project.json`'s `general.properties` (what `engine.userProperties` exposes);
/// `epoch_ms` pins the scripts' clock (`Date`, `engine.timeOfDay`) to a moment, for comparing against a
/// capture taken then — `None` is the real clock.
pub fn start(scene: &Scene, properties: &Map<String, Value>, canvas: (u32, u32), epoch_ms: Option<f64>) -> Result<Option<ScriptHost>> {
    begin(scene, properties, canvas, epoch_ms, false)
}

fn begin(scene: &Scene, properties: &Map<String, Value>, canvas: (u32, u32), epoch_ms: Option<f64>, rehearsal: bool) -> Result<Option<ScriptHost>> {
    if scene.objects.iter().all(|object| object.scripts.is_empty()) {
        return Ok(None);
    }
    let runtime = Runtime::new().context("starting the script runtime")?;
    runtime.set_memory_limit(512 << 20);
    let deadline: Rc<Cell<Option<Instant>>> = Rc::new(Cell::new(None));
    let watch = Rc::clone(&deadline);
    runtime.set_interrupt_handler(Some(Box::new(move || watch.get().is_some_and(|at| Instant::now() > at))));
    let context = Context::full(&runtime).context("creating the script context")?;
    let mut host = ScriptHost { context, runtime, deadline, bindings: Vec::new(), load_failures: Vec::new() };

    let user: Map<String, Value> =
        properties.iter().filter_map(|(name, spec)| Some((name.clone(), spec.get("value")?.clone()))).collect();
    let is_color = |spec: &Value| spec.get("type").and_then(Value::as_str) == Some("color") && spec.get("value").is_some();
    let colors: Vec<&String> = properties.iter().filter(|(_, spec)| is_color(spec)).map(|(name, _)| name).collect();
    let mut sampled = Vec::new();
    let layers: Vec<Value> = scene.objects.iter().map(|object| layer_config(object, &mut sampled)).collect();
    let config = json!({
        "canvas": [canvas.0, canvas.1],
        "userProperties": user,
        "colors": colors,
        "epoch": epoch_ms,
        "bloom": [scene.general.bloom, scene.general.bloomstrength, scene.general.bloomthreshold],
        "layers": layers,
        "rehearsal": rehearsal,
    });
    host.share_tracks(sampled).map_err(|error| anyhow!("sharing the keyframe tracks: {error}"))?;
    host.eval(HOST).map_err(|error| anyhow!("the script host: {error}"))?;
    host.eval(&format!("__we.configure({config});")).map_err(|error| anyhow!("configuring the scripts: {error}"))?;

    for (index, object) in scene.objects.iter().enumerate() {
        for script in &object.scripts {
            let properties = script.properties.as_ref().map_or(Value::Null, |map| Value::Object(map.clone()));
            let exports = EXPORTS.map(|name| format!("{name}: typeof {name} === 'function' ? {name} : undefined")).join(", ");
            let registration = format!(
                "__we.register({index}, {path}, function () {{\n{body}\n;return {{ {exports} }}; }}, {properties}, {initial});",
                path = Value::String(script.path.clone()),
                body = module_body(&script.script),
                initial = script.initial,
            );
            match host.eval(&registration) {
                Ok(()) => host.bindings.push((index, script.path.clone())),
                Err(error) => host.load_failures.push(format!("{}.{}: {error}", crate::scene::model::label(object), script.path)),
            }
        }
    }
    host.run_scripts()?;
    host.eval("__we.begin_stage('apply');").map_err(|error| anyhow!("applying the settings: {error}"))?;
    host.run_scripts()?;
    Ok(Some(host))
}

/// The size a scene's scripts are told the canvas has.
pub fn canvas(scene: &Scene) -> (u32, u32) {
    scene.general.orthographic.map_or((1920, 1080), |ortho| (ortho.width, ortho.height))
}

/// One layer as a rehearsal of the scripts left it, from the bottom of the scene to the top.
#[derive(Debug, Deserialize)]
pub struct Rehearsed {
    /// Which of the scene's objects it is, or `None` for one a script made.
    pub index: Option<usize>,
    /// For one that was made: the how manieth, what the script asked for, and the object whose script it was.
    pub made: Option<i64>,
    pub config: Option<Value>,
    pub by: Option<usize>,
    pub alignment: Option<String>,
}

/// Run the scene's scripts as if it had just opened, to see what layers they make: until none came for a second, or for twenty.
pub fn rehearse(scene: &Scene, properties: &Map<String, Value>) -> Result<Vec<Rehearsed>> {
    const STEP: f32 = 1.0 / 30.0;
    let Some(host) = begin(scene, properties, canvas(scene), Some(0.0), true)? else { return Ok(Vec::new()) };
    let count = || host.eval_string("String(__we.made())").map_err(|error| anyhow!("counting the new layers: {error}"));
    let (mut made, mut since) = (count()?, 0);
    for at in 1..600_u16 {
        advance(&host, f32::from(at) * STEP, STEP)?;
        let now = count()?;
        since = if now == made { since + 1 } else { 0 };
        made = now;
        if since == 30 {
            break;
        }
    }
    let layers = host.eval_string("__we.rehearsed()").map_err(|error| anyhow!("reading the new layers: {error}"))?;
    serde_json::from_str(&layers).context("parsing the new layers")
}

/// Advance every script to `time` seconds, `dt` after the last step, and read the layers back.
pub fn step(host: &ScriptHost, time: f32, dt: f32) -> Result<Frame> {
    advance(host, time, dt)?;
    let state = host.eval_string("__we.state()").map_err(|error| anyhow!("reading the scripts' state: {error}"))?;
    let mut frame: Frame = serde_json::from_str(&state).context("parsing the scripts' state")?;
    for layer in &mut frame.layers {
        layer.angles = layer.angles.map(f32::to_radians);
    }
    Ok(frame)
}

fn advance(host: &ScriptHost, time: f32, dt: f32) -> Result<()> {
    if host.eval(&format!("__we.begin({time}, {dt});")).is_err() {
        // A timer that would not finish; timers are few, so all of them go rather than a guess at which.
        host.eval("__we.dropTimers();").map_err(|error| anyhow!("dropping the timers: {error}"))?;
    }
    host.run_scripts()
}

/// A script's value as uniform components: a number, a bool, a `"r g b"` string, an array or a vector.
pub fn floats(value: &Value) -> Option<Vec<f32>> {
    #[expect(clippy::cast_possible_truncation, reason = "shader uniforms are f32")]
    let number = |value: &Value| value.as_f64().map(|n| n as f32).or_else(|| value.as_bool().map(|b| f32::from(u8::from(b))));
    match value {
        Value::String(text) => text.split_whitespace().map(|part| part.parse().ok()).collect(),
        Value::Array(items) => items.iter().map(number).collect(),
        Value::Object(map) => {
            let components: Vec<f32> = ["x", "y", "z", "w"].iter().map_while(|key| map.get(*key).and_then(number)).collect();
            (!components.is_empty()).then_some(components)
        }
        other => number(other).map(|n| vec![n]),
    }
}

/// The objects with a script that hears of the pointer coming, going or pressing there, by index.
pub fn pressable(scene: &Scene) -> Vec<usize> {
    const HEARD: [&str; 5] = ["cursorEnter", "cursorLeave", "cursorDown", "cursorUp", "cursorClick"];
    let hears = |object: &Object| object.scripts.iter().any(|script| HEARD.iter().any(|name| script.script.contains(name)));
    scene.objects.iter().enumerate().filter(|(_, object)| hears(object)).map(|(index, _)| index).collect()
}

/// Draw a layer whose alpha or colour a script drives at full alpha and in white, so that what the script says can be
/// applied: baked in, a layer published at 0 and faded in by its script would have nothing to show. Call it
/// after `start`, which hands the scripts the published values.
pub fn unbake_scripted(scene: &mut Scene) {
    for object in &mut scene.objects {
        if object.scripts.iter().any(|script| script.path == "alpha") || object.made.is_some() {
            object.alpha = 1.0;
        }
        if tinted(object) {
            object.color = model::Vec3::splat(1.0);
        }
    }
}

/// Whether `simulate` gives the layer the colour its script says: a picture or a text, but for a text whose buffer holds more
/// than itself. 13 of 124 scenes have one, most to follow the colours of an album cover.
pub fn tinted(object: &Object) -> bool {
    let shown = match object.text {
        Some(_) => !model::text_buffered(object),
        None => object.image.is_some() && object.puppet.is_none(),
    };
    shown && (object.made.is_some() || object.scripts.iter().any(|script| script.path == "color"))
}

impl ScriptHost {
    /// Tell the scripts where the pointer has moved to, in fractions of the canvas from its top left. Their
    /// `cursorMove` hears of it at the next step.
    pub fn point_at(&self, (x, y): (f32, f32)) -> Result<()> {
        self.eval(&format!("__we.point({x}, {y});")).map_err(|error| anyhow!("moving the scripts' pointer: {error}"))
    }

    /// Tell the scripts which layers the pointer is over, by object index, and whether its button was pressed or
    /// released there since they were last told.
    pub fn press(&self, over: &[usize], pressed: bool, released: bool) -> Result<()> {
        self.eval(&format!("__we.press({over:?}, {pressed}, {released});")).map_err(|error| anyhow!("telling the scripts of the pointer: {error}"))
    }

    /// Tell the scripts that listen of something the media player did.
    pub fn hear(&self, (name, event): &crate::media::News) -> Result<()> {
        self.eval(&format!("__we.media('{name}', {event});")).map_err(|error| anyhow!("telling the scripts of the song: {error}"))
    }

    /// Tell the scripts what the machine is playing now: what `registerAudioBuffers` gave them changes by itself.
    pub fn listen(&self, heard: &crate::audio::Levels) -> Result<()> {
        let [left, right] = &heard.sides;
        self.eval(&format!("__we.listen({left:?}, {right:?});")).map_err(|error| anyhow!("telling the scripts of the sound: {error}"))
    }

    /// Give the host `__weSample(track, frame)`, so a keyframed value a script also drives bends along the same
    /// curves as one it does not.
    fn share_tracks(&self, tracks: Vec<Track>) -> rquickjs::Result<()> {
        self.context.with(|ctx| {
            let sample = move |track: usize, frame: f32| -> Vec<Option<f32>> {
                let Some(track) = tracks.get(track) else { return Vec::new() };
                (0..3).map(|channel| model::sample_channel(track, channel, frame)).collect()
            };
            ctx.globals().set("__weSample", Function::new(ctx.clone(), sample)?)
        })
    }

    /// Run the current pass over every script, resuming past each one the budget interrupts.
    fn run_scripts(&self) -> Result<()> {
        for _ in 0..=self.bindings.len() {
            if self.eval("__we.run();").is_ok() {
                return Ok(());
            }
            self.eval("__we.interrupted();").map_err(|error| anyhow!("recovering from a script: {error}"))?;
        }
        Err(anyhow!("the scripts kept overrunning"))
    }

    fn eval(&self, source: &str) -> Result<(), String> {
        self.guarded(|ctx| ctx.eval::<(), _>(source))
    }

    fn eval_string(&self, source: &str) -> Result<String, String> {
        self.guarded(|ctx| ctx.eval::<String, _>(source))
    }

    fn guarded<T>(&self, run: impl for<'js> FnOnce(&Ctx<'js>) -> rquickjs::Result<T>) -> Result<T, String> {
        self.deadline.set(Some(Instant::now() + BUDGET));
        let result = self.context.with(|ctx| {
            run(&ctx).map_err(|error| match ctx.catch().as_exception() {
                Some(exception) => exception.to_string(),
                None => error.to_string(),
            })
        });
        self.deadline.set(None);
        self.runtime.run_gc();
        result
    }
}

/// An object's fields as the scripts see them on its layer, with the tracks behind any scripted value added to
/// `sampled`, where the host finds them by number.
fn layer_config(object: &Object, sampled: &mut Vec<Track>) -> Value {
    let clips = object.puppet.as_ref().map_or(&[][..], |puppet| puppet.animations.as_slice());
    let tracks: Vec<Value> = object
        .tracks
        .iter()
        .map(|PropertyTrack { path, track, .. }| {
            let options = &track.options;
            sampled.push(track.clone());
            json!({
                "path": path,
                "name": options.name,
                "fps": options.fps,
                "length": options.length,
                "mode": options.mode,
                "paused": options.startpaused,
                "events": options.events,
                "parent": options.parent.as_ref().map(|link| &link.key),
                "relative": track.relative,
                "sample": sampled.len() - 1,
            })
        })
        .collect();
    let vector = |v: crate::scene::model::Vec3| json!([v.x, v.y, v.z]);
    json!({
        "id": object.id,
        "name": object.name,
        "parentId": object.parent,
        "origin": vector(object.origin),
        "scale": vector(object.scale),
        // Scripts see degrees (3219908811 swings a 5-degree `angles.z` by `smoothValue * 30`); scene.json radians.
        "angles": [object.angles.x.to_degrees(), object.angles.y.to_degrees(), object.angles.z.to_degrees()],
        "color": vector(object.color),
        "size": object.size.map_or(json!([0, 0, 0]), vector),
        "alignment": object.alignment,
        "made": object.made,
        "published": object.published,
        "visible": object.visible,
        "alpha": object.alpha,
        "brightness": object.brightness,
        "text": object.text,
        "horizontalalign": object.horizontalalign.as_deref().unwrap_or("center"),
        "verticalalign": object.verticalalign.as_deref().unwrap_or("center"),
        "parallaxDepth": [object.parallax_depth.x, object.parallax_depth.y],
        // Whether `getVideoTexture` answers: only an image layer can hold a video.
        "imageLayer": object.image.is_some(),
        "particles": object.particle.is_some(),
        "sounds": object.sound.as_ref().map(|_| if object.startsilent { 2 } else { 0 }),
        "volume": object.volume,
        "effects": object.effects.iter().map(|effect| json!({
            "name": effect.name,
            "visible": effect.visible,
            "passes": effect.passes.iter().map(|pass| &pass.constantshadervalues).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "clips": clips.iter().map(|clip| json!({
            "id": clip.id,
            "name": clip.name,
            "fps": clip.fps,
            "frameCount": puppet::last_frame(clip),
            "mode": match clip.mode { Mode::Loop => "loop", Mode::Mirror => "mirror", Mode::Single => "single" },
            "events": clip.events,
        })).collect::<Vec<_>>(),
        "animationLayers": object.animationlayers.iter().map(|layer| json!({
            "name": layer.name,
            "animation": layer.animation,
            "rate": layer.rate,
            "visible": layer.visible,
            "blend": layer.blend,
            "additive": layer.additive,
            "blendin": layer.blendin,
            "blendout": layer.blendout,
            "blendtime": layer.blendtime,
        })).collect::<Vec<_>>(),
        "tracks": tracks,
        "sheet": object.sheet.as_ref().map(|sheet| json!({ "frames": sheet.frames(), "seconds": sheet.seconds })),
    })
}

/// A script module's source as the body of a function: exports become plain declarations and imports
/// read the host's modules.
fn module_body(source: &str) -> String {
    static NAMESPACE: OnceLock<Regex> = OnceLock::new();
    static NAMED: OnceLock<Regex> = OnceLock::new();
    #[expect(clippy::unwrap_used, reason = "fixed literal patterns")]
    let (namespace, named) = (
        NAMESPACE.get_or_init(|| Regex::new(r#"import\s+\*\s+as\s+(\w+)\s+from\s+['"]([\w/.]+)['"]\s*;?"#).unwrap()),
        NAMED.get_or_init(|| Regex::new(r#"import\s*\{([^}]*)\}\s*from\s*['"]([\w/.]+)['"]\s*;?"#).unwrap()),
    );
    let source = namespace.replace_all(source, "const $1 = __we.modules['$2'] || {};");
    let source = named.replace_all(&source, |caps: &regex::Captures| {
        format!("const {{{}}} = __we.modules['{}'] || {{}};", caps[1].replace(" as ", ": "), &caps[2])
    });
    crate::scene::script::strip_exports(&source)
}

#[cfg(test)]
mod tests {
    /// 3509243656 opens its menu when its clock is clicked, and glows where the pointer rests.
    #[test]
    fn a_layer_hears_what_the_pointer_does_on_it() {
        let heard = scene(
            r#"{"objects":[{"id":1,"name":"a","text":{"value":"","script":"let said = ''; const say = (word) => () => { said += word; }; export const cursorEnter = say('enter '); export const cursorLeave = say('leave '); export const cursorDown = say('down '); export const cursorUp = say('up '); export const cursorClick = say('click '); export function update() { return said; }"}}]}"#,
        );
        assert_eq!(super::pressable(&heard), [0]);
        let host = start(&heard, &Map::new(), (1920, 1080), None).unwrap_or_default().expect("a script host");
        let mut time = 0.0;
        let mut said = |over: &[usize], pressed: bool, released: bool| {
            host.press(over, pressed, released).expect("the scripts to hear");
            time += 0.1;
            step(&host, time, 0.1).expect("a step").layers[0].text.clone().unwrap_or_default()
        };
        assert_eq!(said(&[0], false, false), "enter ");
        assert_eq!(said(&[0], true, true), "enter down up click ");
        // Let go of elsewhere, it is not a click.
        said(&[0], true, false);
        assert_eq!(said(&[], false, true), "enter down up click down leave up ");
        assert_eq!(said(&[], true, true), "enter down up click down leave up ");
    }

    /// 3497488774's petals.
    #[test]
    fn a_script_says_when_particles_are_to_come_out() {
        let petals = scene(
            r#"{"objects":[{"id":1,"particle":"p.json","visible":{"value":true,"script":"export function init(v) { thisLayer.emitParticles(5); return v; } export function update(v) { if (engine.runtime > 1.5) thisLayer.emitParticles(); return v; }"}}]}"#,
        );
        let host = start(&petals, &Map::new(), (100, 100), None).unwrap().unwrap();
        let frames: Vec<_> = [1.0, 2.0].map(|time| step(&host, time, 1.0).unwrap().layers[0].released.clone()).into();
        assert_eq!(frames, [vec![(0.0, 0, 5)], vec![(0.0, 0, 5), (2.0, 5, 1)]]);
    }

    /// 3497488774's close button stops being solid with its panel shut.
    #[test]
    fn a_layer_that_is_not_solid_lets_a_click_through() {
        let shy = scene(
            r#"{"objects":[{"id":1,"text":{"value":"-","script":"let said = ''; export function init() { thisLayer.solid = false; } export function cursorClick() { said = 'clicked'; } export function update() { return said; }"}}]}"#,
        );
        let host = start(&shy, &Map::new(), (1920, 1080), None).unwrap_or_default().expect("a script host");
        step(&host, 0.1, 0.1).expect("a step");
        host.press(&[0], true, true).expect("the scripts to hear");
        assert_eq!(step(&host, 0.2, 0.1).expect("a step").layers[0].text.as_deref(), Some(""));
    }

    /// 3448877775 plays its curtain at twice its speed, and 3326873240 pauses the videos it hides.
    #[test]
    fn a_script_sets_the_pace_of_a_video() {
        let film = |script: &str| run(&format!(r#"{{"objects":[{{"id":1,"image":"a.json","visible":{{"value":true,"script":"{script}"}}}}]}}"#), &[0.5, 1.5]).layers[0].video;
        assert_eq!(film("export function update() {}"), None);
        assert_eq!(film("export function init() { thisLayer.getVideoTexture().rate = 2; }"), Some(3.0));
        assert_eq!(film("export function update() { if (engine.runtime > 1) return; thisLayer.getVideoTexture().pause(); }"), Some(0.5));
    }

    /// Recorded: a square stayed at 200 when its script wrote `thisLayer.origin.x = 900`, and at 500 when what it had been
    /// given as its origin moved on.
    #[test]
    fn a_layer_keeps_its_own_vectors() {
        let place = |script: &str| run(&format!(r#"{{"objects":[{{"id":1,"origin":"200 0 0","visible":{{"value":true,"script":"{script}"}}}}]}}"#), &[0.5, 1.0]).layers[0].origin[0];
        assert_eq!(place("export function update() { thisLayer.origin.x = 900; }"), 200.0);
        assert_eq!(place("const o = new Vec3(500, 0, 0); export function init() { thisLayer.origin = o; } export function update() { o.x = 900; }"), 500.0);
    }

    #[test]
    fn the_pointer_is_in_pixels_of_the_screen() {
        let seen = scene(r#"{"objects":[{"id":1,"origin":{"value":"0 0 0","script":"export function update(value) { value.x = input.cursorScreenPosition.x / engine.screenResolution.x; value.y = input.cursorScreenPosition.y; return value; }"}}]}"#);
        let host = start(&seen, &Map::new(), (1920, 1080), None).unwrap_or_default().expect("a script host");
        let at = |time| step(&host, time, 0.1).expect("a step").layers[0].origin;
        assert!((at(0.1)[0] - 0.5).abs() < 1e-6);
        host.point_at((0.25, 0.5)).expect("the pointer to move");
        assert!((at(0.2)[0] - 0.25).abs() < 1e-6);
    }

    use super::*;
    use crate::scene::model::parse_scene;

    fn scene(json: &str) -> Scene {
        parse_scene(json.as_bytes(), &Map::new()).unwrap()
    }

    fn run(json: &str, steps: &[f32]) -> Frame {
        let scene = scene(json);
        let host = start(&scene, &Map::new(), (1920, 1080), Some(0.0)).unwrap().unwrap();
        let mut last = 0.0;
        let mut frame = None;
        for &time in steps {
            frame = Some(step(&host, time, time - last).unwrap());
            last = time;
        }
        frame.unwrap()
    }

    #[test]
    fn a_layer_follows_the_pointer_and_hears_it_move() {
        // 3448877775: `zzz` sits on the pointer, and is stopped by it moving.
        let scene = scene(
            r#"{"general":{"orthogonalprojection":{"width":3840,"height":2160}},
                "objects":[{"id":1,"particle":"zzz.json","origin":{"value":"1906 1654 0",
                "script":"export function update(value) { return input.cursorWorldPosition; } export function cursorMove(event) { thisLayer.stop(); }"}}]}"#,
        );
        let host = start(&scene, &Map::new(), (3840, 2160), Some(0.0)).unwrap().unwrap();
        let resting = step(&host, 0.0, 0.0).unwrap();
        assert_eq!((resting.layers[0].origin, resting.layers[0].visible), ([1920.0, 1080.0, 0.0], true));
        host.point_at((0.25, 0.1)).unwrap();
        let moved = step(&host, 0.1, 0.1).unwrap();
        assert_eq!((moved.layers[0].origin, moved.layers[0].visible), ([960.0, 1944.0, 0.0], false));
    }

    #[test]
    fn a_script_rewrites_its_parallax_depth() {
        // 3497488774: every layer starts from the published depth and moves it by half the scene's deepest.
        let frame = run(
            r#"{"objects":[{"id":1,"image":"a.json","parallaxDepth":{"value":"-1.4 -1.1",
                "script":"export function init(value) { thisLayer.parallaxDepth = value.add(new Vec2(1, 0.5)); return thisLayer.parallaxDepth; }"}}]}"#,
            &[0.1],
        );
        assert!(frame.layers[0].depth.iter().zip([-0.4, -0.6]).all(|(now, wanted)| (now - wanted).abs() < 1e-5));
    }

    #[test]
    fn a_script_drives_the_scenes_bloom() {
        // 3497488774 turns its bloom on and up at nightfall.
        let scene = |body: &str| {
            format!(
                r#"{{"general":{{"bloom":false,"bloomstrength":2,"bloomthreshold":0.65}},"objects":[
                    {{"id":1,"visible":{{"script":"export function update(value) {{ {body} return value; }}","value":true}}}}]}}"#
            )
        };
        let driven = run(&scene("thisScene.bloom = true; thisScene.bloomstrength = 0.35; thisScene.bloomthreshold = 0.1;"), &[0.1]);
        assert_eq!(driven.bloom, Some(SceneBloom { on: true, strength: 0.35, threshold: 0.1 }));
        assert_eq!(run(&scene(""), &[0.1]).bloom, None);
    }

    #[test]
    fn a_script_hears_of_the_song() {
        let json = r#"{"objects":[{"id":1,"name":"song","text":{"value":"","script":"let said = ''; export function mediaPropertiesChanged(event) { said = event.title; } export function mediaThumbnailChanged(event) { said += ' ' + event.primaryColor.multiply(2).y; } export function update() { return said; }"}}]}"#;
        let host = start(&scene(json), &Map::new(), (100, 100), None).unwrap().unwrap();
        host.hear(&("mediaPropertiesChanged", json!({ "title": "it's \"one\"" }))).unwrap();
        host.hear(&("mediaThumbnailChanged", json!({ "primaryColor": [0.0, 0.25, 1.0] }))).unwrap();
        host.hear(&("mediaTimelineChanged", json!({ "position": 1 }))).unwrap();
        assert_eq!(step(&host, 0.1, 0.1).unwrap().layers[0].text.as_deref(), Some("it's \"one\" 0.5"));
    }

    #[test]
    fn update_drives_its_property_and_shared_links_scripts() {
        // 3438699689: one layer's alpha waits on a flag another layer's script sets.
        let frame = run(
            r#"{"objects":[
                {"id":1,"image":"models/a.json","visible":{"script":"export function init(value) { shared.kj = true; return value; }","value":true}},
                {"id":2,"image":"models/b.json","alpha":{"script":"'use strict';\nexport function update(value) { return shared.kj ? 0.2 : 0; }","value":0.6}}
            ]}"#,
            &[0.1],
        );
        assert!((frame.layers[1].alpha - 0.2).abs() < 1e-6);
        assert!(frame.failures.iter().all(Option::is_none), "{:?}", frame.failures);
    }

    #[test]
    fn a_number_returned_for_a_vector_spreads_over_it() {
        let frame = run(
            r#"{"objects":[{"id":1,"image":"models/a.json","scale":{"script":"let s; export function init(v) { s = v.x; } export function update() { return s * 2; }","value":"1.5 1.5 1"}}]}"#,
            &[0.1],
        );
        assert_eq!(frame.layers[0].scale, [3.0, 3.0, 3.0]);
    }

    #[test]
    fn published_script_properties_are_there_while_the_module_loads() {
        // 3497488774 picks its clock's language, and multiplies its saved colours, from module level.
        let frame = run(
            r#"{"objects":[{"id":1,"image":"models/a.json","scale":{"script":"export var scriptProperties = createScriptProperties().addSlider({name: 'n', value: 1}).addCombo({name: 'mode', options: [{label: 'A', value: 4}]}).addColor({name: 'c', value: '0 0 0'}).finish();\nconst atLoad = scriptProperties.c.multiply(scriptProperties.n);\nexport function update() { return new Vec3(atLoad.x, scriptProperties.mode, 1); }","scriptproperties":{"n":2,"c":"0.5 0 0"},"value":"1 1 1"}}]}"#,
            &[0.1],
        );
        assert!(frame.failures.iter().all(Option::is_none), "{:?}", frame.failures);
        assert_eq!(frame.layers[0].scale.map(f32::to_bits), [1.0_f32, 4.0, 1.0].map(f32::to_bits));
    }

    #[test]
    fn modules_timers_and_other_layers_are_reachable() {
        let frame = run(
            r#"{"objects":[
                {"id":1,"name":"target","image":"models/a.json"},
                {"id":2,"image":"models/b.json","origin":{"script":"import * as WEMath from 'WEMath';\nexport function init(v) { engine.setTimeout(() => { thisScene.getLayer('target').visible = false; }, 500); }\nexport function update(v) { return new Vec3(WEMath.mix(0, 100, 0.5), v.y, v.z); }","value":"0 0 0"}}
            ]}"#,
            &[0.25, 0.75],
        );
        assert!(!frame.layers[0].visible, "the timer fired at 0.5 s");
        assert_eq!(frame.layers[1].origin, [50.0, 0.0, 0.0]);
    }

    #[test]
    fn a_script_learns_where_its_layer_is_and_aligns_its_text() {
        // As 3450697231's clock does: the half of the canvas its parent is in decides which edge the text hangs from.
        let frame = run(
            r#"{"objects":[
                {"id":1,"origin":"100 700 0","scale":"2 2 1","angles":"0 0 1.5707963"},
                {"id":2,"parent":1,"origin":{"script":"export function update(v) { const m = thisLayer.getTransformMatrix().m; thisLayer.horizontalalign = m[12] < 50 ? 'right' : 'left'; return new Vec3(v.x, v.y, Math.round(m[13])); }","value":"30 40 0"},"text":"now","verticalalign":"top"}
            ]}"#,
            &[0.1],
        );
        // Turned a quarter anticlockwise and doubled, (30, 40) is (-80, 60) from the parent.
        assert_eq!(frame.layers[1].origin.map(f32::round), [30.0, 40.0, 760.0]);
        assert_eq!(frame.layers[1].align, Some(("right".to_string(), "top".to_string())));
    }

    #[test]
    fn the_last_matchs_groups_are_kept() {
        // 2932157836's clocks fill in their format this way, from a timer, where nothing told that they failed.
        let frame = run(
            r#"{"objects":[{"id":1,"image":"models/a.json","text":{"script":"export function update() { let f = 'HH:mm'; for (const k of ['H+', 'm+']) if (new RegExp('(' + k + ')').test(f)) f = f.replace(RegExp.$1, RegExp.$1.length + k); return f; }","value":"-"}}]}"#,
            &[0.1],
        );
        assert_eq!(frame.layers[0].text.as_deref(), Some("2H+:2m+"));
    }

    #[test]
    fn the_pinned_clock_sets_the_time_of_day() {
        // Noon UTC on 2026-09-29, and a script that shows a layer only by day.
        let scene = scene(
            r#"{"objects":[{"id":1,"image":"models/a.json","visible":{"script":"export function update() { const h = new Date().getUTCHours(); return h >= 7 && h < 18; }","value":false}}]}"#,
        );
        let host = start(&scene, &Map::new(), (1920, 1080), Some(1_790_683_200_000.0)).unwrap().unwrap();
        assert!(step(&host, 0.0, 0.0).unwrap().layers[0].visible);
    }

    #[test]
    fn a_script_switching_video_layers_reaches_their_textures() {
        // 3326873240's day/night script: pause every video layer but the one it shows. With no video texture it
        // threw on the first `pause()` and left the published layer up, a day sky in a night capture.
        let frame = run(
            r#"{"objects":[
                {"id":1,"name":"day","image":"models/a.json","visible":true},
                {"id":2,"name":"night","image":"models/b.json","visible":false},
                {"id":3,"name":"sparks","particle":"particles/a.json"},
                {"id":4,"image":"models/c.json","visible":{"script":"export function update(v) { ['day', 'night'].forEach((name, i) => { const layer = thisScene.getLayer(name); if (i === 1) { layer.getVideoTexture().play(); layer.visible = true; } else { layer.getVideoTexture().pause(); layer.visible = false; } }); return thisScene.getLayer('sparks').getVideoTexture() === null; }","value":false}}
            ]}"#,
            &[0.1],
        );
        assert!(frame.failures.iter().all(Option::is_none), "{:?}", frame.failures);
        assert!(!frame.layers[0].visible && frame.layers[1].visible);
        assert!(frame.layers[3].visible, "a particle layer has no video texture");
    }

    #[test]
    fn a_broken_or_runaway_script_is_dropped_not_fatal() {
        let frame = run(
            r#"{"objects":[
                {"id":1,"image":"models/a.json","alpha":{"script":"export function update() { while (true) {} }","value":0.5}},
                {"id":2,"image":"models/b.json","alpha":{"script":"export function update( {","value":0.5}},
                {"id":3,"image":"models/c.json","alpha":{"script":"export function update() { return 0.25; }","value":0.5}}
            ]}"#,
            &[0.1, 0.2],
        );
        assert!(frame.failures[0].is_some(), "the loop was interrupted");
        assert!((frame.layers[0].alpha - 0.5).abs() < 1e-6, "and its value stays where it was");
        assert!((frame.layers[2].alpha - 0.25).abs() < 1e-6, "the others still run");
    }
}
