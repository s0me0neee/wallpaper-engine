//! Pictures of the user's own in a scene: a setting of type `scenetexture`, which a material names in `usertextures` for the slot
//! whose texture it replaces.

use crate::pkg::Archive;
use crate::{settings, tex};
use anyhow::{Context, Result};
use image::RgbaImage;
use serde_json::{Map, Value};
use std::path::Path;

/// Pictures are shown on a screen, not studied: a photo's sixty million pixels would only take memory.
const LARGEST: u32 = 4096;

/// Put the pictures that are chosen in the place of the package's own. One that cannot be read leaves what is there.
pub fn place(archive: &mut Archive, properties: &Map<String, Value>) {
    if !properties.values().any(|setting| settings::picked(setting, &["scenetexture"]).is_some()) {
        return;
    }
    let documents: Vec<String> = archive.paths().filter(|path| path.to_ascii_lowercase().ends_with(".json")).map(str::to_string).collect();
    for path in documents {
        let Some(mut document) = archive.read(&path).ok().and_then(|bytes| crate::json::from_slice::<Value>(&bytes).ok()) else { continue };
        let mut found = Vec::new();
        rename(&mut document, properties, &mut found);
        if found.is_empty() {
            continue;
        }
        for Found { setting, name, replaced } in found {
            let Some(picture) = settings::picked(&properties[&setting], &["scenetexture"]) else { continue };
            match texture(archive, picture, replaced.as_deref()) {
                Ok(bytes) => archive.lay_over(&format!("materials/{name}.tex"), bytes),
                Err(error) => {
                    println!("  {setting}: {error:#}");
                    // Under the new name, then, what was there.
                    if let Some(bytes) = replaced.and_then(|replaced| archive.read(&format!("materials/{replaced}.tex")).ok()) {
                        archive.lay_over(&format!("materials/{name}.tex"), bytes);
                    }
                }
            }
        }
        archive.lay_over(&path, document.to_string().into_bytes());
    }
}

/// A slot that shows a chosen picture under `name` from now on, and what it showed before.
struct Found {
    setting: String,
    name: String,
    replaced: Option<String>,
}

fn rename(node: &mut Value, properties: &Map<String, Value>, found: &mut Vec<Found>) {
    match node {
        Value::Object(map) => {
            let names = map.get("usertextures").and_then(Value::as_array).cloned().unwrap_or_default();
            for (slot, name) in names.iter().enumerate() {
                let Some(setting) = name.as_str().or_else(|| name.get("name")?.as_str()) else { continue };
                if properties.get(setting).and_then(|setting| settings::picked(setting, &["scenetexture"])).is_none() {
                    continue;
                }
                let textures = map.entry("textures").or_insert_with(|| Value::Array(Vec::new()));
                let Some(textures) = textures.as_array_mut() else { continue };
                if textures.len() <= slot {
                    textures.resize(slot + 1, Value::Null);
                }
                let replaced = textures[slot].as_str().map(str::to_string);
                // Two materials may show the same picture in the place of textures of different shapes.
                let name = format!("picked/{setting}/{}", replaced.as_deref().unwrap_or("none"));
                textures[slot] = Value::String(name.clone());
                found.push(Found { setting: setting.to_string(), name, replaced });
            }
            map.values_mut().for_each(|value| rename(value, properties, found));
        }
        Value::Array(items) => items.iter_mut().for_each(|item| rename(item, properties, found)),
        _ => {}
    }
}

/// `picture` as a texture, cut to the shape of the one it replaces as an album cover is (plan.md §4.46), and repeating as it does.
fn texture(archive: &mut Archive, picture: &Path, replaced: Option<&str>) -> Result<Vec<u8>> {
    let picture = image::ImageReader::open(picture)
        .and_then(image::ImageReader::with_guessed_format)
        .with_context(|| format!("opening {}", picture.display()))?
        .decode()
        .with_context(|| format!("reading the picture {}", picture.display()))?;
    let picture = if picture.width().max(picture.height()) > LARGEST {
        picture.resize(LARGEST, LARGEST, image::imageops::FilterType::Triangle)
    } else {
        picture
    };
    let before = replaced.and_then(|name| tex::parse_bytes(&archive.read(&format!("materials/{name}.tex")).ok()?).ok());
    let repeats = before.as_ref().is_some_and(tex::Tex::repeats);
    let shape = before.and_then(|before| Some((u32::try_from(before.image_width).ok()?, u32::try_from(before.image_height).ok()?)));
    let picture: RgbaImage = picture.into_rgba8();
    Ok(tex::encode(&shape.map_or_else(|| picture.clone(), |shape| super::compose::cut_to(&picture, shape)), repeats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_chosen_picture_takes_the_place_of_the_texture_it_was_made_for() {
        let dir = tempfile::tempdir().expect("a folder");
        let file = dir.path().join("mine.png");
        RgbaImage::from_fn(40, 20, |x, _| image::Rgba([if x < 10 { 255 } else { 0 }, 7, 0, 255])).save(&file).expect("saved");
        let mut archive = Archive::empty();
        archive.lay_over("materials/bg.tex", tex::encode(&RgbaImage::new(8, 8), true));
        archive.lay_over("materials/bg.json", json!({"passes": [{"textures": ["bg"], "usertextures": ["mine"]}]}).to_string().into_bytes());
        let settings = json!({"mine": {"type": "scenetexture", "value": file.to_string_lossy()}});
        place(&mut archive, settings.as_object().expect("an object"));

        let material: Value = serde_json::from_slice(&archive.read("materials/bg.json").expect("there")).expect("JSON");
        let name = material["passes"][0]["textures"][0].as_str().expect("a name").to_string();
        let texture = tex::parse_bytes(&archive.read(&format!("materials/{name}.tex")).expect("there")).expect("a texture");
        let shown = tex::decode_rgba(&texture, tex::largest_mipmap(&texture).expect("a picture")).expect("decodes");
        assert_eq!((shown.dimensions(), texture.repeats()), ((20, 20), true));
        assert_eq!(shown.get_pixel(0, 0).0, [0, 7, 0, 255], "the middle of it");
        assert_eq!(texture.images[0].len(), 6, "with its smaller copies");
    }

    #[test]
    fn a_picture_that_is_gone_leaves_the_texture() {
        let mut archive = Archive::empty();
        let own = tex::encode(&RgbaImage::from_pixel(4, 4, image::Rgba([9, 9, 9, 255])), false);
        archive.lay_over("materials/bg.tex", own.clone());
        archive.lay_over("materials/bg.json", json!({"passes": [{"textures": ["bg"], "usertextures": [{"name": "mine"}]}]}).to_string().into_bytes());
        place(&mut archive, json!({"mine": {"type": "scenetexture", "value": "C:/nowhere.png"}}).as_object().expect("an object"));
        assert_eq!(archive.read("materials/picked/mine/bg.tex").expect("there"), own);
    }
}
