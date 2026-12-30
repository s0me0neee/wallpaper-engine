//! A video wallpaper, as a scene of one layer that shows the film and plays its sound.

use super::model::{self, Scene};
use crate::export::ffmpeg::{self as ff, Source};
use anyhow::{Context, Result};
use serde_json::{Map, json};
use std::path::Path;

/// What a layer shows in place of a picture from the package.
#[derive(Clone, Debug)]
pub struct Film {
    pub source: Source,
    pub size: (u32, u32),
    /// How long it is before it starts over, and whether there is sound with it.
    pub seconds: f64,
    pub sound: bool,
}

pub fn load(path: &Path) -> Result<Scene> {
    let info = ff::probe(path)?;
    let (width, height) = (info.width.max(1), info.height.max(1));
    let film = Film { source: Source::File(path.to_path_buf()), size: (width, height), seconds: info.duration, sound: info.has_audio };
    let scene = json!({
        "general": { "orthogonalprojection": { "width": width, "height": height }, "clearcolor": "0 0 0" },
        "objects": [{
            "id": 1,
            "name": "video",
            "image": "video",
            "size": format!("{width} {height}"),
            "origin": format!("{} {} 0", f64::from(width) / 2.0, f64::from(height) / 2.0),
        }],
    });
    let mut scene = model::parse_scene(scene.to_string().as_bytes(), &Map::new()).context("making a scene of the video")?;
    for object in &mut scene.objects {
        object.film = Some(film.clone());
    }
    Ok(scene)
}
