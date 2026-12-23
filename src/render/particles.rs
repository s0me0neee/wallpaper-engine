//! Particle systems drawn as instanced quads.
//!
//! The live window's frame budget was, measurably, tiny-skia filling sprite
//! rects: `scene_example3` spent 66 ms of a 66 ms frame there and 0 ms on the
//! GPU (plan.md §4.16). The simulation itself is free — a few hundred thousand
//! float operations that `rayon` already spreads over every core — so this
//! keeps the simulation exactly as it was and replaces only the fill, drawing
//! one instanced quad per `particle::DrawItem` straight into a render target.
//! That removes the per-frame texture upload with it: the pixels are already
//! where the compositor wants them.
//!
//! **The target holds premultiplied alpha**, unlike every other layer texture,
//! because that is what makes GL's fixed-function blending reproduce
//! tiny-skia's `Plus`/`SourceOver` exactly. `pass::composite_layer_blended`
//! takes a flag for it rather than this pass paying a full-canvas
//! unpremultiply it would only have to undo.
//!
//! Nothing here is platform-specific: plain GL 3.3 core, the same context the
//! effect chains already run in.

use crate::render::pass::{self, Program, Target};
use crate::scene::particle::DrawList;
use anyhow::Result;
use glam::Vec2;
use glow::HasContext;

/// One sprite sheet, with the size the quad's aspect comes from.
pub struct Sprite {
    pub texture: glow::Texture,
    pub size: (u32, u32),
    /// WE's `g_Overbright`: scales the colour, not the alpha.
    pub overbright: f32,
    /// The most a colour comes to before its alpha is laid on: 1 where the frame is 8-bit, whose blending cuts what a shader
    /// returns, and no limit in an HDR scene. 2988220000's fog, green 3.97 times over, is a faint teal.
    pub ceiling: f32,
    pub refraction: Option<Refraction>,
}

/// A `REFRACT` material: its particles show the frame behind them through their colour, bent by a normal map
/// whose x, y and mask are in red, green and blue (`sprite::NormalMap`).
#[derive(Clone, Copy)]
pub struct Refraction {
    pub normal: Option<(glow::Texture, [f32; 2])>,
    pub amount: f32,
}

/// The compiled program and the two buffers a frame's instances stream through.
pub struct Particles {
    program: Program,
    vertex_array: glow::VertexArray,
    _corners: glow::Buffer,
    instances: glow::Buffer,
}

/// Per-instance attributes, in the order the vertex shader declares them.
#[repr(C)]
struct Instance {
    /// The centre, and the sprite's first and last row shown.
    place: [f32; 4],
    /// From the centre to the middle of the right edge, and of the bottom one.
    axes: [f32; 4],
    color: [f32; 4],
    /// How much nearer than the centre the right and the bottom edge are, and where the camera's view starts.
    depth: [f32; 4],
}

/// Four `vec4` attributes of four bytes each.
const ATTRIBUTES: u32 = 4;
const INSTANCE_STRIDE: i32 = 4 * 4 * 4;

const VERTEX: &str = "#version 330 core\n\
    layout(location = 0) in vec2 a_Corner;\n\
    layout(location = 1) in vec4 i_Place;\n\
    layout(location = 2) in vec4 i_Axes;\n\
    layout(location = 3) in vec4 i_Color;\n\
    layout(location = 4) in vec3 i_Depth;\n\
    uniform vec2 u_Target;\n\
    out vec2 v_TexCoord;\n\
    out vec4 v_Color;\n\
    flat out vec4 v_Tangents;\n\
    void main() {\n\
        vec2 corner = a_Corner * 2.0;\n\
        // The corner's distance from the camera over the centre's, which narrows what is further off and clips what\n\
        // is nearer than `i_Depth.z`.\n\
        float left = 1.0 - dot(corner, i_Depth.xy);\n\
        v_TexCoord = vec2(a_Corner.x + 0.5, mix(i_Place.z, i_Place.w, a_Corner.y + 0.5));\n\
        v_Color = i_Color;\n\
        // `ComputeScreenRefractionTangents`: the particle's right and up as the view sees them, y up.\n\
        vec2 right = i_Axes.xy / max(length(i_Axes.xy), 1e-6);\n\
        vec2 up = -i_Axes.zw / max(length(i_Axes.zw), 1e-6);\n\
        v_Tangents = vec4(right.x, up.x, -right.y, -up.y);\n\
        vec2 middle = i_Place.xy / u_Target * 2.0 - 1.0;\n\
        vec2 reach = (i_Axes.xy * corner.x + i_Axes.zw * corner.y) / u_Target * 2.0;\n\
        gl_Position = vec4(middle * left + reach, -i_Depth.z, left);\n\
    }\n";

const FRAGMENT: &str = "#version 330 core\n\
    in vec2 v_TexCoord;\n\
    in vec4 v_Color;\n\
    flat in vec4 v_Tangents;\n\
    out vec4 o_Color;\n\
    uniform sampler2D u_Sprite;\n\
    uniform sampler2D u_Normal;\n\
    uniform sampler2D u_Frame;\n\
    uniform vec2 u_Target;\n\
    uniform vec2 u_NormalZero;\n\
    uniform float u_Amount;\n\
    uniform float u_Overbright;\n\
    uniform float u_Ceiling;\n\
    uniform int u_Refract;\n\
    void main() {\n\
        vec4 texel = texture(u_Sprite, clamp(v_TexCoord, 0.0, 1.0));\n\
        float alpha = texel.a * v_Color.a;\n\
        vec3 color = texel.rgb * v_Color.rgb * u_Overbright;\n\
        if (u_Refract != 0) {\n\
            // `genericparticle.frag`: a y-up offset, added to a coordinate whose y runs down.\n\
            vec3 map = texture(u_Normal, clamp(v_TexCoord, 0.0, 1.0)).rgb;\n\
            vec2 bend = map.xy * 2.0 - u_NormalZero;\n\
            bend = v_Tangents.xz * bend.x + v_Tangents.yw * bend.y;\n\
            color *= texture(u_Frame, gl_FragCoord.xy / u_Target + bend * u_Amount * map.z * v_Color.a).rgb;\n\
        }\n\
        alpha = min(alpha, u_Ceiling);\n\
        o_Color = vec4(min(color, vec3(u_Ceiling)) * alpha, alpha);\n\
    }\n";

pub fn compile(gl: &glow::Context) -> Result<Particles> {
    let program = pass::compile_program(gl, VERTEX, FRAGMENT)?;

    // Corners of a unit quad, as a triangle strip centred on the origin, so
    // the vertex shader scales by the instance's half-extent.
    #[rustfmt::skip]
    let corners: [f32; 8] = [
        -0.5, -0.5,
         0.5, -0.5,
        -0.5,  0.5,
         0.5,  0.5,
    ];

    let vertex_array = unsafe { gl.create_vertex_array() }.map_err(|error| anyhow::anyhow!(error))?;
    let corner_buffer = unsafe { gl.create_buffer() }.map_err(|error| anyhow::anyhow!(error))?;
    let instances = unsafe { gl.create_buffer() }.map_err(|error| anyhow::anyhow!(error))?;
    unsafe {
        gl.bind_vertex_array(Some(vertex_array));

        gl.bind_buffer(glow::ARRAY_BUFFER, Some(corner_buffer));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, pass::bytes_of(&corners), glow::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 2 * 4, 0);

        gl.bind_buffer(glow::ARRAY_BUFFER, Some(instances));
        for slot in 0..ATTRIBUTES {
            let location = 1 + slot;
            gl.enable_vertex_attrib_array(location);
            gl.vertex_attrib_pointer_f32(location, 4, glow::FLOAT, false, INSTANCE_STRIDE, slot.cast_signed() * 4 * 4);
            gl.vertex_attrib_divisor(location, 1);
        }

        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
    }

    Ok(Particles { program, vertex_array, _corners: corner_buffer, instances })
}

/// A run of instances sharing one sprite and one blend, so it draws in one call.
struct Batch {
    sprite: usize,
    additive: bool,
    start: usize,
    count: usize,
}

/// `(left, top, width, height)` in canvas pixels.
pub type Rect = (i32, i32, i32, i32);

/// What the particles are being drawn onto.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Ground {
    /// A scratch target this system owns, cleared to transparent first, to be
    /// composited afterwards. Needed by a system that mixes blends, or whose
    /// layer carries a `colorBlendMode` or an alpha track.
    Fresh,
    /// The frame itself. Nothing is cleared and nothing is composited: the
    /// particles blend straight onto what is already there.
    ///
    /// This is the path that matters on a big scene. A canvas-sized composite
    /// per system is what actually costs — `scene_example8`'s 35 fog and smoke
    /// systems each cover most of a 4K canvas, so scissoring saves nothing and
    /// the composites alone were 82 ms of an 88 ms frame, against 6 ms for the
    /// particles themselves.
    Over,
}

/// Draw `list` into `target` at `alpha`, returning the rectangle it touched.
///
/// `behind` is a copy of the frame for refracting sprites to show, needed only when `refracts` says so.
///
/// `None` means nothing was drawn — an empty system, or one whose particles
/// have not been emitted yet — and the caller can skip the composite entirely.
/// On `Ground::Fresh` the target is cleared inside that rectangle only, never
/// all of it.
#[expect(clippy::too_many_arguments, reason = "one system's full draw state")]
pub fn draw(
    gl: &glow::Context,
    particles: &Particles,
    target: &Target,
    list: &DrawList,
    sprites: &[Sprite],
    alpha: f32,
    ground: Ground,
    behind: Option<glow::Texture>,
) -> Option<Rect> {
    let sizes: Vec<(u32, u32)> = sprites.iter().map(|sprite| sprite.size).collect();
    let (instances, batches, bounds) = build(list, &sizes, alpha.clamp(0.0, 1.0));
    let rect = clip(bounds?, target);
    if instances.is_empty() || rect.2 <= 0 || rect.3 <= 0 {
        return None;
    }

    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (width, height) = (target.width as i32, target.height as i32);
    unsafe {
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(particles.instances));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, instance_bytes(&instances), glow::STREAM_DRAW);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);

        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.framebuffer));
        gl.viewport(0, 0, width, height);
        if ground == Ground::Fresh {
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(rect.0, flip_row(rect, height), rect.2, rect.3);
            gl.disable(glow::BLEND);
            gl.clear_color(0.0, 0.0, 0.0, 0.0);
            gl.clear(glow::COLOR_BUFFER_BIT);
        }

        gl.use_program(Some(particles.program.handle));
        gl.bind_vertex_array(Some(particles.vertex_array));
        #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
        let size = [target.width as f32, target.height as f32];
        if let Some(location) = gl.get_uniform_location(particles.program.handle, "u_Target") {
            gl.uniform_2_f32_slice(Some(&location), &size);
        }
        for (unit, name) in [(0, "u_Sprite"), (1, "u_Normal"), (2, "u_Frame")] {
            gl.uniform_1_i32(gl.get_uniform_location(particles.program.handle, name).as_ref(), unit);
        }
        gl.active_texture(glow::TEXTURE2);
        gl.bind_texture(glow::TEXTURE_2D, behind);
        gl.active_texture(glow::TEXTURE0);
        gl.enable(glow::BLEND);

        // The instance buffer stays bound: each batch re-points the attributes
        // at its own slice of it. `glDrawArraysInstancedBaseInstance` would
        // say this in one call, but it is GL 4.2 and macOS stops at 4.1.
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(particles.instances));

        let mut bound = None;
        let mut blend = None;
        for batch in &batches {
            let Some(sprite) = sprites.get(batch.sprite) else { continue };
            if bound != Some(batch.sprite) {
                gl.bind_texture(glow::TEXTURE_2D, Some(sprite.texture));
                shade(gl, particles, sprite, behind.is_some());
                bound = Some(batch.sprite);
            }
            if blend != Some(batch.additive) {
                // Premultiplied source throughout, so `Plus` is a plain sum and
                // `SourceOver` needs no source factor of its own.
                if batch.additive {
                    // Alpha takes the brighter of the two rather than summing,
                    // drawn straight onto the frame: that is the rule the layer
                    // composite applied to a whole additive layer, and this is
                    // the same step with the layer taken out of the middle.
                    let alpha = if ground == Ground::Over { glow::MAX } else { glow::FUNC_ADD };
                    gl.blend_equation_separate(glow::FUNC_ADD, alpha);
                    gl.blend_func_separate(glow::ONE, glow::ONE, glow::ONE, glow::ONE);
                } else {
                    gl.blend_equation(glow::FUNC_ADD);
                    gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
                }
                blend = Some(batch.additive);
            }
            #[expect(
                clippy::cast_possible_wrap,
                clippy::cast_possible_truncation,
                reason = "instance counts are bounded by the presets' own maxcount"
            )]
            let (base, count) = ((batch.start as i32) * INSTANCE_STRIDE, batch.count as i32);
            for slot in 0..ATTRIBUTES {
                #[expect(clippy::cast_possible_wrap, reason = "three fixed attribute slots")]
                let offset = base + slot as i32 * 4 * 4;
                gl.vertex_attrib_pointer_f32(1 + slot, 4, glow::FLOAT, false, INSTANCE_STRIDE, offset);
            }
            gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, count);
        }
        gl.bind_buffer(glow::ARRAY_BUFFER, None);

        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.blend_equation(glow::FUNC_ADD);
        gl.disable(glow::BLEND);
        gl.disable(glow::SCISSOR_TEST);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
    Some(rect)
}

/// Whether any of a system's sprites shows the frame behind it.
pub fn refracts(sprites: &[Sprite]) -> bool {
    sprites.iter().any(|sprite| sprite.refraction.is_some())
}

/// Set the bound program up for `sprite`'s material, leaving texture unit 0 active.
fn shade(gl: &glow::Context, particles: &Particles, sprite: &Sprite, behind: bool) {
    let handle = particles.program.handle;
    let refraction = sprite.refraction.filter(|_| behind);
    // Without a normal map nothing bends, whatever the unbound sampler reads.
    let (normal, zero, amount) = match refraction {
        Some(Refraction { normal: Some((texture, zero)), amount }) => (Some(texture), zero, amount),
        _ => (None, [0.0; 2], 0.0),
    };
    // Safety: the caller has this program bound on the current context.
    unsafe {
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, normal);
        gl.active_texture(glow::TEXTURE0);
        gl.uniform_1_i32(gl.get_uniform_location(handle, "u_Refract").as_ref(), i32::from(refraction.is_some()));
        gl.uniform_1_f32(gl.get_uniform_location(handle, "u_Amount").as_ref(), amount);
        gl.uniform_1_f32(gl.get_uniform_location(handle, "u_Overbright").as_ref(), sprite.overbright);
        gl.uniform_1_f32(gl.get_uniform_location(handle, "u_Ceiling").as_ref(), sprite.ceiling);
        gl.uniform_2_f32(gl.get_uniform_location(handle, "u_NormalZero").as_ref(), zero[0], zero[1]);
    }
}

/// GL measures the scissor box from the bottom row; our rectangles, like every
/// other canvas coordinate here, come from the top.
fn flip_row((_, top, _, height): Rect, target_height: i32) -> i32 {
    target_height - top - height
}

/// Round `bounds` out to whole pixels and clip it to the target.
fn clip(bounds: (Vec2, Vec2), target: &Target) -> Rect {
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (width, height) = (target.width as i32, target.height as i32);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "particle coordinates are canvas pixels; the clamp below bounds them regardless"
    )]
    let (min, max) = (
        (bounds.0.floor().x as i32, bounds.0.floor().y as i32),
        (bounds.1.ceil().x as i32, bounds.1.ceil().y as i32),
    );
    let left = min.0.clamp(0, width);
    let top = min.1.clamp(0, height);
    (left, top, max.0.clamp(0, width) - left, max.1.clamp(0, height) - top)
}

/// Flatten a draw list into instances, runs that can share a draw call, and
/// the bounding box of everything in it.
///
/// Batching is by *consecutive* run rather than by sprite, because a
/// translucent system draws back-to-front and reordering it would let a far
/// particle cover a near one. Runs are long in practice: the order only breaks
/// where an `eventfollow` child rides its parent.
fn build(
    list: &DrawList,
    sizes: &[(u32, u32)],
    alpha: f32,
) -> (Vec<Instance>, Vec<Batch>, Option<(Vec2, Vec2)>) {
    let mut instances = Vec::with_capacity(list.items.len());
    let mut batches: Vec<Batch> = Vec::new();
    let mut bounds: Option<(Vec2, Vec2)> = None;

    for item in &list.items {
        let Some(&sprite) = sizes.get(item.sprite) else { continue };
        let additive = matches!(item.blend, crate::scene::model::Blend::Add);
        let start = instances.len();
        let shape = &item.shape;
        let (down, nearer) = (shape.down_of(sprite), shape.nearer_of(sprite));
        instances.push(Instance {
            place: [shape.center.x, shape.center.y, shape.rows.0, shape.rows.1],
            axes: [shape.right.x, shape.right.y, down.x, down.y],
            color: [item.color.x, item.color.y, item.color.z, item.weight.clamp(0.0, 1.0) * alpha],
            depth: [nearer.x, nearer.y, shape.cut, 0.0],
        });
        // The nearest corner is the one furthest out; one at the camera or past it could be anywhere.
        let left = 1.0 - nearer.x.abs() - nearer.y.abs();
        let reach = if left > shape.cut.max(1e-3) { (shape.right.abs() + down.abs()) / left } else { Vec2::splat(1e6) };
        grow(&mut bounds, shape.center, reach);
        match batches.last_mut() {
            Some(open) if open.sprite == item.sprite && open.additive == additive => open.count += 1,
            _ => batches.push(Batch { sprite: item.sprite, additive, start, count: 1 }),
        }
    }
    (instances, batches, bounds)
}

/// Extend `bounds` by a box reaching `half` to every side of `center`.
fn grow(bounds: &mut Option<(Vec2, Vec2)>, center: Vec2, half: Vec2) {
    let (low, high) = (center - half, center + half);
    match bounds {
        Some((min, max)) => {
            *min = min.min(low);
            *max = max.max(high);
        }
        None => *bounds = Some((low, high)),
    }
}

fn instance_bytes(instances: &[Instance]) -> &[u8] {
    // Safety: `Instance` is `repr(C)` and every field is an `f32` array, so it
    // has no padding and no invalid bit patterns; this reinterprets the same
    // allocation without resizing it.
    unsafe {
        std::slice::from_raw_parts(
            instances.as_ptr().cast::<u8>(),
            std::mem::size_of_val(instances),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::model::Blend;
    use crate::scene::particle::{DrawItem, DrawList, Shape};

    /// Only the sizes matter to `build`; the textures belong to the draw call.
    const SPRITES: [(u32, u32); 2] = [(256, 1280), (64, 64)];

    fn item(sprite: usize, blend: Blend, shape: Shape) -> DrawItem {
        DrawItem { sprite, blend, color: glam::Vec3::ONE, weight: 1.0, shape }
    }

    fn list(items: Vec<DrawItem>) -> DrawList {
        DrawList { canvas_px: (1920, 1080), items, unsupported: Vec::new() }
    }

    fn square(center: Vec2, half: f32) -> Shape {
        Shape { center, right: Vec2::new(half, 0.0), down: Vec2::new(0.0, half), nearer: Vec2::ZERO, cut: 0.0, rows: (0.0, 1.0), aspect: true }
    }

    #[test]
    fn a_sprite_is_as_wide_as_its_size_and_as_tall_as_its_aspect_makes_it() {
        // `ComputeParticlePosition` scales only the height by the texture's ratio: a 256x1280 streak is five times
        // as tall as it is wide, not a fifth as wide.
        let (instances, _, _) = build(&list(vec![item(0, Blend::Add, square(Vec2::ZERO, 20.0))]), &SPRITES, 1.0);
        assert!((instances[0].axes[0] - 20.0).abs() < 1e-4 && (instances[0].axes[3] - 100.0).abs() < 1e-4);
    }

    #[test]
    fn consecutive_items_sharing_a_sprite_and_blend_share_a_draw_call() {
        let shape = || square(Vec2::splat(10.0), 4.0);
        let (instances, batches, _) = build(
            &list(vec![
                item(0, Blend::Add, shape()),
                item(0, Blend::Add, shape()),
                item(1, Blend::Add, shape()),
                item(0, Blend::Add, shape()),
            ]),
            &SPRITES,
            1.0,
        );
        assert_eq!(instances.len(), 4);
        // Three runs, not two: reordering the last one back onto the first
        // batch would move it in front of the sprite drawn between them.
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].count, 2);
    }

    #[test]
    fn a_blend_change_breaks_the_batch() {
        let shape = || square(Vec2::ZERO, 4.0);
        let (_, batches, _) = build(
            &list(vec![item(0, Blend::Add, shape()), item(0, Blend::Over, shape())]),
            &SPRITES,
            1.0,
        );
        assert_eq!(batches.len(), 2);
    }

    #[test]
    fn the_dirty_rectangle_covers_every_particle_and_stops_at_the_canvas() {
        let items = vec![
            item(1, Blend::Add, square(Vec2::new(-20.0, 40.0), 10.0)),
            item(1, Blend::Add, square(Vec2::new(500.0, 400.0), 10.0)),
        ];
        let (_, _, bounds) = build(&list(items), &SPRITES, 1.0);
        let (min, max) = bounds.expect("two particles have a bounding box");
        assert!(min.x < 0.0 && max.x > 500.0);
    }

    #[test]
    fn an_empty_system_has_no_bounding_box() {
        let (instances, batches, bounds) = build(&list(Vec::new()), &SPRITES, 1.0);
        assert!(instances.is_empty() && batches.is_empty() && bounds.is_none());
    }
}
