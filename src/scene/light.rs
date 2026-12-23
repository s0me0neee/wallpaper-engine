//! Lamps shining on image layers.
//!
//! A scene can hold light objects (`"light": "lspot"`), and an image layer whose material sets the `LIGHTING` combo is
//! lit by them instead of being shown as it is: 3047405322 is a dark sheet of sand under one lamp, and without it was
//! grey from edge to edge. The library has that one lit picture and three scenes with lights; what the other two do
//! with theirs is a haze in the air (`castvolumetrics`), which is not drawn. Models are lit in `render/mesh.rs`.

use crate::pkg::Archive;
use crate::scene::compose;
use crate::scene::model::{self, Object, Scene, Vec3};

/// `LIGHTS` in `shader/glsl/lit.frag.glsl`.
const MOST: usize = 4;

/// What shines on a layer.
#[derive(Debug, Default)]
pub struct Lit {
    /// The uniforms of `lit.frag.glsl`, as the scene was published.
    pub uniforms: Vec<(String, Vec<f32>)>,
    /// Which objects the lights are, whose `intensity` a script may drive.
    pub lights: Vec<usize>,
}

/// The uniform holding the intensity of a layer's light number `light`.
pub fn power(light: usize) -> String {
    format!("u_LightPower[{light}]")
}

/// Work out what shines on each lit image layer.
pub fn resolve(archive: &mut Archive, scene: &mut Scene) {
    let anchors = compose::resolve_anchors(scene);
    let lights: Vec<usize> = (0..scene.objects.len())
        .filter(|&at| anchors[at].visible && matches!(scene.objects[at].light.as_deref(), Some("lspot" | "lpoint")))
        .take(MOST)
        .collect();
    let lit: Vec<usize> = (0..scene.objects.len()).filter(|&at| takes_light(archive, &scene.objects[at])).collect();
    for at in lit {
        let (object, anchor) = (&scene.objects[at], &anchors[at]);
        let Some(size) = object.size else { continue };
        let ambient = scene.general.ambientcolor;
        let mut uniforms = vec![
            ("u_Middle".to_string(), vec![anchor.origin.x, anchor.origin.y, anchor.origin.z]),
            ("u_Size".to_string(), vec![size.x * anchor.scale.x.abs(), size.y * anchor.scale.y.abs()]),
            ("u_Roll".to_string(), vec![anchor.roll]),
            ("u_Ambient".to_string(), vec![ambient.x, ambient.y, ambient.z]),
        ];
        for (number, &light) in lights.iter().enumerate() {
            uniforms.extend(shining(&scene.objects[light], &anchors[light], number));
        }
        scene.objects[at].lit = Some(std::sync::Arc::new(Lit { uniforms, lights: lights.clone() }));
    }
}

/// Whether an image layer's material asks for light, from the shader generation this models.
fn takes_light(archive: &mut Archive, object: &Object) -> bool {
    let mut read = || {
        let path = object.image.as_deref().filter(|path| archive.contains(path))?;
        let model: model::Model = crate::json::from_slice(&archive.read(path).ok()?).ok()?;
        if model.puppet.is_some() || !archive.contains(&model.material) {
            return None;
        }
        let material: model::Material = crate::json::from_slice(&archive.read(&model.material).ok()?).ok()?;
        let pass = material.passes.into_iter().next()?;
        let wanted = pass.combos.get("LIGHTING").and_then(serde_json::Value::as_i64)? != 0;
        Some(wanted && matches!(pass.shader.as_str(), "genericimage2" | "genericimage3"))
    };
    read().unwrap_or(false)
}

/// Light number `number`: a spot shines along its own x axis, `innercone` and `outercone` degrees to either side.
fn shining(object: &Object, anchor: &compose::Anchor, number: usize) -> Vec<(String, Vec<f32>)> {
    let Vec3 { x, y, z } = anchor.origin;
    let reach = object.radius * object.radius;
    let aim = [anchor.roll.cos() * object.angles.y.cos(), anchor.roll.sin() * object.angles.y.cos(), -object.angles.y.sin()];
    let cone = if object.light.as_deref() == Some("lspot") {
        [object.outercone, object.innercone].map(|angle| angle.to_radians().cos())
    } else {
        [-2.0, -2.0]
    };
    let named = |name: &str, value: Vec<f32>| (format!("{name}[{number}]"), value);
    vec![
        named("u_LightPlace", vec![x, y, z]),
        named("u_LightColor", vec![object.color.x * reach, object.color.y * reach, object.color.z * reach]),
        named("u_LightAim", aim.to_vec()),
        named("u_LightCone", cone.to_vec()),
        (power(number), vec![object.intensity]),
    ]
}
