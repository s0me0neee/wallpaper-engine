//! Layers a script adds with `thisScene.createLayer`.
//!
//! What a layer needs on the GPU is made once, when the window opens, so the scripts are run beforehand to see which layers
//! they will ask for. Those join the scene as objects of its own, hidden, and `createLayer` then hands them out one by one.
//! Seven of the library's 111 scenes add layers: six draw the bars of a spectrum with them, 64 at a time.

use super::model::{Object, Scene};
use super::scripting;
use crate::pkg::Archive;
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};

/// The first id given to a layer a script made; the editor counts up from 1.
const FIRST_ID: i64 = 1 << 40;

/// `scene::load` for a scene whose scripts are going to run.
pub fn load(archive: &mut Archive, properties: &Map<String, Value>) -> Result<Scene> {
    let bytes = super::read(archive)?;
    let scene = super::parse(archive, properties, &bytes)?;
    let mentions = |name: &str| scene.objects.iter().any(|object| object.scripts.iter().any(|script| script.script.contains(name)));
    if !mentions("createLayer") {
        return Ok(scene);
    }
    let mut document: Value = serde_json::from_slice(&bytes).context("parsing scene.json")?;
    let Some(objects) = document.get_mut("objects").and_then(Value::as_array_mut) else { return Ok(scene) };
    if objects.len() != scene.objects.len() {
        return Ok(scene);
    }
    if mentions("getInitialLayerConfig") {
        for object in objects.iter_mut() {
            let published = object.clone();
            object["published"] = published;
        }
    }
    let published = serde_json::to_vec(&document).context("writing the scene down")?;
    let scene = super::parse(archive, properties, &published)?;
    let rehearsed = match scripting::rehearse(&scene, properties) {
        Ok(layers) => layers,
        Err(error) => {
            println!("  the layers its scripts add are left out: {error:#}");
            return Ok(scene);
        }
    };
    let Some(objects) = document.get_mut("objects").and_then(Value::as_array_mut) else { return Ok(scene) };
    let arranged = arrange(std::mem::take(objects), &scene, rehearsed, |path| archive.contains(path) || archive.read(path).is_ok());
    *objects = arranged;
    let whole = serde_json::to_vec(&document).context("writing the scene down")?;
    super::parse(archive, properties, &whole).context("adding the layers its scripts make")
}

/// The scene's objects with the new ones among them, where the scripts put them.
fn arrange(objects: Vec<Value>, scene: &Scene, rehearsed: Vec<scripting::Rehearsed>, mut exists: impl FnMut(&str) -> bool) -> Vec<Value> {
    let mut originals: Vec<Option<Value>> = objects.into_iter().map(Some).collect();
    let mut all = Vec::with_capacity(rehearsed.len());
    for layer in rehearsed {
        if let Some(index) = layer.index {
            let Some(mut object) = originals.get_mut(index).and_then(Option::take) else { continue };
            let driven = object.get("alignment").is_some_and(Value::is_object);
            if !driven && layer.alignment != scene.objects[index].alignment {
                object["alignment"] = json!(layer.alignment);
            }
            all.push(object);
            continue;
        }
        let Some((mut object, ordinal)) = layer.config.filter(Value::is_object).zip(layer.made) else { continue };
        for path in ["image", "particle"] {
            let Some(named) = object.get(path).and_then(Value::as_str).map(str::to_string) else { continue };
            object[path] = json!(resolve(&named, layer.by.and_then(|at| scene.objects.get(at)), &mut exists));
        }
        if object.get("image").and_then(Value::as_str).is_some_and(|path| !exists(path)) {
            continue;
        }
        object["id"] = json!(FIRST_ID + ordinal);
        object["made"] = json!(ordinal);
        if layer.alignment.is_some() {
            object["alignment"] = json!(layer.alignment);
        }
        all.push(object);
    }
    // A script has no way to lose one of these, but a lost layer would show.
    all.extend(originals.into_iter().flatten());
    all
}

/// Where the file a script names is. One that came with a workshop item says `models/bar.json` and means
/// `models/workshop/2115341179/bar.json`, by the `__workshopId` it carries.
fn resolve(named: &str, by: Option<&Object>, exists: &mut impl FnMut(&str) -> bool) -> String {
    let own = by.into_iter().flat_map(|object| &object.scripts).filter_map(|script| {
        let (_, rest) = script.script.split_once("__workshopId")?;
        let id: String = rest.chars().skip_while(|c| !c.is_ascii_digit()).take_while(char::is_ascii_digit).collect();
        let (folder, file) = named.split_once('/')?;
        Some(format!("{folder}/workshop/{id}/{file}"))
    });
    own.into_iter().find(|path| exists(path)).unwrap_or_else(|| named.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::model::parse_scene;

    fn arranged(json: &str) -> Vec<Value> {
        let document: Value = serde_json::from_str(json).expect("a scene");
        let scene = parse_scene(json.as_bytes(), &Map::new()).expect("a scene");
        let rehearsed = scripting::rehearse(&scene, &Map::new()).expect("a rehearsal");
        let objects = document["objects"].as_array().cloned().unwrap_or_default();
        arrange(objects, &scene, rehearsed, |path| path.contains("workshop/77/") && !path.contains("none"))
    }

    /// As 2549887469 makes the 63 bars around its first.
    #[test]
    fn a_script_adds_layers_beneath_its_own() {
        let objects = arranged(
            r#"{"objects":[{"id":1,"image":"models/a.json"},{"id":2,"image":"models/workshop/77/bar.json","visible":{"value":true,"script":"export let __workshopId = '77'; export function init() { const at = thisScene.getLayerIndex(thisLayer); thisLayer.alignment = 'bottom'; for (let i = 0; i < 2; i += 1) { const bar = thisScene.createLayer('models/bar.json'); bar.alignment = 'top'; thisScene.sortLayer(bar, at); } thisScene.createLayer('models/none.json'); }"}},{"id":3}]}"#,
        );
        let ids: Vec<i64> = objects.iter().filter_map(|object| object["id"].as_i64()).collect();
        assert_eq!(ids, [1, FIRST_ID + 1, FIRST_ID, 2, 3]);
        assert_eq!(objects[1]["image"], "models/workshop/77/bar.json");
        assert_eq!((objects[1]["alignment"].as_str(), objects[3]["alignment"].as_str()), (Some("top"), Some("bottom")));
    }

    /// 3509243656 leaves a trail behind its suns, point by point, once it is running.
    #[test]
    fn layers_made_later_are_found_too() {
        let objects = arranged(
            r#"{"objects":[{"id":1,"visible":{"value":true,"script":"let made = 0; export function update() { if (made < 40) { made += 1; thisScene.createLayer({ image: 'models/workshop/77/dot.json', origin: new Vec3(1, 2, 3) }); } }"}}]}"#,
        );
        assert_eq!(objects.len(), 41);
        assert_eq!(objects[1]["origin"], "1 2 3");
    }
}
