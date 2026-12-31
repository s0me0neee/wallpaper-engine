//! Scene wallpapers: the layered, shader-driven kind.
//!
//! Everything a scene needs lives inside `scene.pkg`, so nothing here touches
//! the filesystem beyond opening that archive.

pub mod compose;
pub mod film;
pub mod light;
pub mod made;
pub mod mesh;
pub mod model;
pub mod particle;
pub mod picked;
pub mod puppet;
pub mod render;
pub mod script;
pub mod scripting;
mod simplex;
pub mod sprite;
pub mod text;
pub mod video;

use anyhow::{Context, Result};
use model::Scene;

/// Read and parse `scene.json` out of an open package, with the project's settings applied.
pub fn load(archive: &mut crate::pkg::Archive, properties: &serde_json::Map<String, serde_json::Value>) -> Result<Scene> {
    let bytes = read(archive)?;
    parse(archive, properties, &bytes)
}

fn read(archive: &mut crate::pkg::Archive) -> Result<Vec<u8>> {
    archive.read("scene.json").context("the package has no scene.json")
}

fn parse(archive: &mut crate::pkg::Archive, properties: &serde_json::Map<String, serde_json::Value>, bytes: &[u8]) -> Result<Scene> {
    let mut scene = model::parse_scene(bytes, properties).context("parsing scene.json")?;
    compose::resolve_moving_parts(archive, &mut scene);
    compose::resolve_meshes(archive, &mut scene, properties);
    light::resolve(archive, &mut scene);
    Ok(scene)
}
