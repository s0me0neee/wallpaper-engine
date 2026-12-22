//! Static 3D models (`models/<name>/<name>.mdl`), which a scene places with `"model"`.
//!
//! The container is the puppets' (`scene::puppet`), without bones or clips: a magic, three words, the material's path, a
//! word that is 1 when the indices are 32 bits wide, since `MDLV0017` or so a bounding box, then vertices of 48 bytes
//! (position, normal, tangent and its sign, texture coordinates) and the triangles, counter-clockwise from outside.
//! 3509243656's planet, a sphere of 520 192 vertices, is the one with wide indices.

use crate::pkg::Archive;
use crate::scene::model::{self, Blend, Material, Vec3};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value};

/// Position, normal and texture coordinates: what is kept of a vertex.
pub const FLOATS: usize = 8;
const VERTEX_SIZE: usize = 48;
/// The format word of a vertex laid out like that.
const PLAIN: u32 = 15;

#[derive(Debug)]
pub struct Mesh {
    /// `FLOATS` per vertex.
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
    pub surface: Surface,
}

/// What a `generic4` material sets on its shader, under the names the material gives it.
#[derive(Debug, Clone)]
pub struct Surface {
    /// The colour texture, and the one whose alpha says where the surface glows.
    pub albedo: Option<String>,
    pub masks: Option<String>,
    pub color: Vec3,
    pub alpha: f32,
    pub brightness: f32,
    pub emissive: Vec3,
    pub emissive_brightness: f32,
    pub lighting: bool,
    /// `normal` replaces what is behind it; anything else is blended over it.
    pub opaque: bool,
    pub blend: Blend,
    pub both_sides: bool,
}

/// Read the model at `path` with its material, whose user-bound values come from `properties`.
pub fn load(archive: &mut Archive, path: &str, properties: &Map<String, Value>) -> Result<Mesh> {
    let bytes = archive.read(path)?;
    let (material, vertices, indices) = parse(&bytes).with_context(|| format!("parsing {path}"))?;
    let mut document: Value = crate::json::from_slice(&archive.read(&material)?).with_context(|| format!("parsing {material}"))?;
    let culled = document.pointer("/passes/0/cullmode").and_then(Value::as_str) != Some("nocull");
    model::settle(&mut document, properties);
    let material: Material = serde_json::from_value(document).with_context(|| format!("parsing {material}"))?;
    Ok(Mesh { vertices, indices, surface: Surface { both_sides: !culled, ..surface(&material) } })
}

fn surface(material: &Material) -> Surface {
    let blending = material.passes.first().map_or("", |pass| pass.blending.as_str());
    let color = |key: &str| {
        let value = material.passes.first().and_then(|pass| pass.constantshadervalues.get(key).cloned());
        value.and_then(|value| serde_json::from_value(value).ok()).unwrap_or(Vec3::splat(1.0))
    };
    let number = |key: &str| model::shader_value(material, key).unwrap_or(1.0);
    Surface {
        albedo: model::texture_slot(material, 0).map(str::to_string),
        masks: model::texture_slot(material, 2).map(str::to_string),
        color: color("color"),
        alpha: number("alpha"),
        brightness: number("brightness"),
        emissive: color("emissivecolor"),
        emissive_brightness: number("emissivebrightness"),
        lighting: material.passes.first().and_then(|pass| pass.combos.get("LIGHTING")).and_then(Value::as_i64) != Some(0),
        opaque: matches!(blending, "normal" | "disabled" | ""),
        blend: model::parse_blend(blending),
        both_sides: false,
    }
}

/// The material's path, the vertices and the triangles of a model.
fn parse(bytes: &[u8]) -> Result<(String, Vec<f32>, Vec<u32>)> {
    let version: u32 = bytes
        .strip_prefix(b"MDLV")
        .and_then(|rest| rest.get(..4))
        .and_then(|digits| std::str::from_utf8(digits).ok()?.parse().ok())
        .context("not a model file")?;
    let mut at = 9;
    let word = |at: &mut usize| -> Result<u32> {
        let part = bytes.get(*at..*at + 4).context("the file ends early")?;
        *at += 4;
        Ok(u32::from_le_bytes([part[0], part[1], part[2], part[3]]))
    };
    word(&mut at)?;
    word(&mut at)?;
    let parts = word(&mut at)?;
    ensure!(parts == 1, "it is made of {parts} parts, and only one is understood");
    let name = bytes.get(at..).and_then(|rest| rest.split(|&byte| byte == 0).next()).context("it names no material")?;
    let material = std::str::from_utf8(name).context("its material's path is not text")?.to_string();
    at += name.len() + 1;
    let wide = word(&mut at)? == 1;
    // 0016 has none and 0023 does; which version brought it in is not known.
    if version > 16 {
        at += 24;
    }
    let format = word(&mut at)?;
    if format != PLAIN {
        bail!("vertices of format {format:#x} are not understood");
    }
    let block = |at: &mut usize| -> Result<&[u8]> {
        let size = word(at)? as usize;
        let block = bytes.get(*at..*at + size).context("the file ends early")?;
        *at += size;
        Ok(block)
    };
    let (vertices, triangles) = (block(&mut at)?, block(&mut at)?);
    let floats = vertices.as_chunks::<4>().0.iter().map(|&part| f32::from_le_bytes(part)).collect::<Vec<_>>();
    let kept = floats.as_chunks::<{ VERTEX_SIZE / 4 }>().0.iter().flat_map(|vertex| [&vertex[..6], &vertex[10..]].concat()).collect::<Vec<_>>();
    let indices: Vec<u32> = if wide {
        triangles.as_chunks::<4>().0.iter().map(|&part| u32::from_le_bytes(part)).collect()
    } else {
        triangles.as_chunks::<2>().0.iter().map(|&part| u32::from(u16::from_le_bytes(part))).collect()
    };
    let count = kept.len() / FLOATS;
    ensure!(indices.iter().all(|&index| (index as usize) < count), "a triangle names a vertex past the last");
    Ok((material, kept, indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-triangle model in the layout of 3509243656's, with 16-bit or 32-bit indices.
    fn triangle(version: &str, wide: bool, last: u32) -> Vec<u8> {
        let mut bytes = format!("MDLV{version}\0").into_bytes();
        let word = |bytes: &mut Vec<u8>, value: u32| bytes.extend(value.to_le_bytes());
        for value in [15, 1, 1] {
            word(&mut bytes, value);
        }
        bytes.extend(b"materials/a.json\0");
        word(&mut bytes, u32::from(wide));
        if version != "0016" {
            bytes.extend([0; 24]);
        }
        word(&mut bytes, PLAIN);
        word(&mut bytes, 3 * 48);
        for vertex in 0_u8..3 {
            for value in 0_u8..12 {
                bytes.extend(f32::from(vertex * 12 + value).to_le_bytes());
            }
        }
        let indices = [0, 1, last];
        word(&mut bytes, if wide { 12 } else { 6 });
        for index in indices {
            let index = index.to_le_bytes();
            bytes.extend(&index[..if wide { 4 } else { 2 }]);
        }
        bytes.push(0);
        bytes
    }

    #[test]
    fn a_model_of_either_version_and_index_width_reads_the_same() {
        for (version, wide) in [("0016", false), ("0023", false), ("0023", true)] {
            let (material, vertices, indices) = parse(&triangle(version, wide, 2)).unwrap_or_default();
            assert_eq!((material.as_str(), vertices.len(), indices), ("materials/a.json", 3 * FLOATS, vec![0, 1, 2]));
            // Position, normal, and then the coordinates past the tangent.
            assert_eq!(vertices[8..16].iter().map(|&value| value.round().to_string()).collect::<Vec<_>>().join(" "), "12 13 14 15 16 17 22 23");
        }
    }

    #[test]
    fn a_broken_model_is_refused_rather_than_drawn() {
        assert!(parse(&triangle("0023", false, 3)).is_err());
        let whole = triangle("0023", true, 2);
        for end in 0..whole.len() - 1 {
            assert!(parse(&whole[..end]).is_err(), "cut at {end}");
        }
    }

    #[test]
    fn a_material_is_read_with_its_defaults() {
        let material: Material = serde_json::from_str(
            r#"{"passes":[{"shader":"generic4","blending":"normal","textures":["0aun",null,"masks/glow"],
                "constantshadervalues":{"brightness":0.85,"color":"1 0.6 0.6"}}]}"#,
        )
        .unwrap_or_default();
        let surface = surface(&material);
        assert_eq!((surface.albedo.as_deref(), surface.masks.as_deref()), (Some("0aun"), Some("masks/glow")));
        assert_eq!((surface.color, surface.emissive), (Vec3 { x: 1.0, y: 0.6, z: 0.6 }, Vec3::splat(1.0)));
        assert!(surface.lighting && surface.opaque && (surface.brightness - 0.85).abs() < 1e-6);
    }
}
