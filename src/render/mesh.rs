//! What a scene has in three dimensions: its models (`scene::mesh`), and the flat layers of a scene seen through a
//! perspective camera, each a rectangle standing in space.
//!
//! Both are drawn into the frame against its depth buffer (`attach_depth`). Only what is opaque writes depth, and is drawn
//! before anything translucent: 3509243656 lists its sky after the glow of its suns.

use crate::render::pass::{self, Target};
use crate::scene::mesh::{FLOATS, Mesh};
use crate::scene::model::{Blend, Vec3};
use anyhow::{Result, anyhow, bail};
use glam::Mat4;
use glow::HasContext;
use image::RgbaImage;

const VERTEX: &str = "#version 330 core\n\
    layout(location = 0) in vec3 a_Position;\n\
    layout(location = 1) in vec3 a_Normal;\n\
    layout(location = 2) in vec2 a_TexCoord;\n\
    uniform mat4 u_World;\n\
    uniform mat4 u_Seen;\n\
    out vec2 v_TexCoord;\n\
    out float v_Up;\n\
    void main() {\n\
        v_TexCoord = a_TexCoord;\n\
        vec3 normal = transpose(inverse(mat3(u_World))) * a_Normal;\n\
        v_Up = normal.y / max(length(normal), 1e-9) * 0.5 + 0.5;\n\
        gl_Position = u_Seen * vec4(a_Position, 1.0);\n\
    }\n";

// What WE's `generic4` makes of a surface no lamp shines on: lit from around it, or by its own glow where that is
// brighter, and brighter than white only in an HDR scene.
const FRAGMENT: &str = "#version 330 core\n\
    in vec2 v_TexCoord;\n\
    in float v_Up;\n\
    out vec4 o_Color;\n\
    uniform sampler2D u_Texture;\n\
    uniform sampler2D u_Masks;\n\
    uniform vec4 u_Tint;\n\
    uniform float u_Brightness;\n\
    uniform vec4 u_Emissive;\n\
    uniform vec3 u_Above;\n\
    uniform vec3 u_Below;\n\
    uniform bool u_Hdr;\n\
    uniform bool u_Premultiplied;\n\
    void main() {\n\
        vec4 texel = texture(u_Texture, v_TexCoord);\n\
        if (u_Premultiplied) texel.rgb /= max(texel.a, 1e-4);\n\
        texel *= u_Tint;\n\
        vec3 color = texel.rgb * mix(u_Below, u_Above, v_Up);\n\
        float glows = texture(u_Masks, v_TexCoord).a;\n\
        vec3 glow = u_Emissive.rgb * texel.rgb * glows * u_Emissive.a;\n\
        if (u_Hdr) {\n\
            float bright = length(glow);\n\
            color = clamp(color + glow, 0.0, 1.0) + glow * clamp(bright - 2.0, 0.0, 1.0) * 0.5 / max(bright, 0.01);\n\
            color *= u_Brightness;\n\
            color += u_Emissive.rgb * color * max(glows * (u_Emissive.a - 1.0), 0.0);\n\
        } else {\n\
            color += glow;\n\
        }\n\
        o_Color = vec4(color, texel.a);\n\
    }\n";

/// The program, the rectangle every flat layer is drawn with, and the texture of what has none.
pub struct Space {
    program: pass::Program,
    square: Shape,
    nothing: glow::Texture,
}

/// Triangles on the GPU.
pub struct Shape {
    vertex_array: glow::VertexArray,
    indices: i32,
}

/// How something is painted.
#[expect(clippy::struct_excessive_bools, reason = "a material's own switches, one field each")]
pub struct Paint {
    pub texture: glow::Texture,
    pub masks: Option<glow::Texture>,
    pub color: Vec3,
    pub alpha: f32,
    pub brightness: f32,
    pub emissive: Vec3,
    pub emissive_brightness: f32,
    /// The light from straight above and from below; white for what is not lit.
    pub ambient: (Vec3, Vec3),
    pub hdr: bool,
    pub premultiplied: bool,
    pub opaque: bool,
    pub additive: bool,
    pub both_sides: bool,
}

impl Paint {
    /// A flat layer's own pixels, faded.
    pub fn flat(texture: glow::Texture, alpha: f32, blend: Blend, premultiplied: bool) -> Self {
        let white = Vec3::splat(1.0);
        Paint {
            texture,
            masks: None,
            color: white,
            alpha,
            brightness: 1.0,
            emissive: white,
            emissive_brightness: 1.0,
            ambient: (white, white),
            hdr: false,
            premultiplied,
            opaque: false,
            additive: blend == Blend::Add,
            both_sides: true,
        }
    }
}

pub fn compile(gl: &glow::Context) -> Result<Space> {
    // A unit square about the origin, its texture's first row at the top.
    #[rustfmt::skip]
    let corners = [
        -0.5, -0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0,
         0.5, -0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
         0.5,  0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        -0.5,  0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    Ok(Space {
        program: pass::compile_program(gl, VERTEX, FRAGMENT)?,
        square: upload(gl, &corners, &[0, 1, 2, 0, 2, 3])?,
        nothing: pass::solid_texture(gl, [0; 4])?,
    })
}

pub fn shape_of(gl: &glow::Context, mesh: &Mesh) -> Result<Shape> {
    upload(gl, &mesh.vertices, &mesh.indices)
}

fn upload(gl: &glow::Context, vertices: &[f32], indices: &[u32]) -> Result<Shape> {
    let count = i32::try_from(indices.len())?;
    let bytes: Vec<u8> = indices.iter().flat_map(|index| index.to_ne_bytes()).collect();
    #[expect(clippy::cast_possible_wrap, clippy::cast_possible_truncation, reason = "a vertex is 32 bytes")]
    let stride = (FLOATS * 4) as i32;
    // Safety: plain buffer and vertex-array setup on the current context; both slices outlive their upload.
    unsafe {
        let vertex_array = gl.create_vertex_array().map_err(|error| anyhow!(error))?;
        gl.bind_vertex_array(Some(vertex_array));
        let buffer = gl.create_buffer().map_err(|error| anyhow!(error))?;
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, pass::bytes_of(vertices), glow::STATIC_DRAW);
        for (attribute, size, offset) in [(0, 3, 0), (1, 3, 12), (2, 2, 24)] {
            gl.enable_vertex_attrib_array(attribute);
            gl.vertex_attrib_pointer_f32(attribute, size, glow::FLOAT, false, stride, offset);
        }
        let buffer = gl.create_buffer().map_err(|error| anyhow!(error))?;
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(buffer));
        gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, &bytes, glow::STATIC_DRAW);
        gl.bind_vertex_array(None);
        Ok(Shape { vertex_array, indices: count })
    }
}

/// Upload a model's or a sprite's texture with its mipmaps: it is seen from any distance.
pub fn upload_texture(gl: &glow::Context, image: &RgbaImage, repeats: bool) -> Result<glow::Texture> {
    let texture = if repeats { pass::upload_repeating_texture(gl, image)? } else { pass::upload_texture(gl, image)? };
    shrink_smoothly(gl, texture, false);
    Ok(texture)
}

/// Give `texture` mipmaps of what it holds now, unless it `has` them.
pub fn shrink_smoothly(gl: &glow::Context, texture: glow::Texture, has: bool) {
    if has {
        return;
    }
    #[expect(clippy::cast_possible_wrap, reason = "a small GL enum")]
    let trilinear = glow::LINEAR_MIPMAP_LINEAR as i32;
    // Safety: the texture belongs to this context.
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.generate_mipmap(glow::TEXTURE_2D);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, trilinear);
    }
}

/// Give `target` a depth buffer.
pub fn attach_depth(gl: &glow::Context, target: &Target) -> Result<()> {
    let (width, height) = (i32::try_from(target.width)?, i32::try_from(target.height)?);
    // Safety: the renderbuffer is created here, and the framebuffer on this same context by `Target::with_format`.
    unsafe {
        let depth = gl.create_renderbuffer().map_err(|error| anyhow!(error))?;
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(depth));
        gl.renderbuffer_storage(glow::RENDERBUFFER, glow::DEPTH_COMPONENT32F, width, height);
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.framebuffer));
        gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::DEPTH_ATTACHMENT, glow::RENDERBUFFER, Some(depth));
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            bail!("framebuffer with depth incomplete: {status:#x}");
        }
    }
    Ok(())
}

/// Forget the last frame's depths.
pub fn clear_depth(gl: &glow::Context, target: &Target) {
    // Safety: the framebuffer belongs to this context.
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.framebuffer));
        gl.depth_mask(true);
        gl.clear_depth_f32(1.0);
        gl.clear(glow::DEPTH_BUFFER_BIT);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

/// Draw `shape`, or the unit square without one, standing at `world` and seen through `eye` (world to clip space, y up).
pub fn draw(gl: &glow::Context, space: &Space, target: &Target, shape: Option<&Shape>, world: Mat4, eye: Mat4, paint: &Paint) {
    let shape = shape.unwrap_or(&space.square);
    // The frame's first row is its top one, where clip space has its bottom.
    let seen = Mat4::from_scale(glam::Vec3::new(1.0, -1.0, 1.0)) * eye * world;
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (width, height) = (target.width as i32, target.height as i32);
    let handle = space.program.handle;
    // A flat layer is not lit, and may be flattened to nothing along the axis its normal is on.
    let world = if paint.ambient.0 == paint.ambient.1 { Mat4::IDENTITY } else { world };
    // Safety: every handle was created on this context; the state touched here is reset below.
    unsafe {
        let at = |name: &str| gl.get_uniform_location(handle, name);
        let color = |name: &str, color: Vec3| gl.uniform_3_f32(at(name).as_ref(), color.x, color.y, color.z);
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.framebuffer));
        gl.viewport(0, 0, width, height);
        gl.use_program(Some(handle));
        gl.uniform_matrix_4_f32_slice(at("u_World").as_ref(), false, &world.to_cols_array());
        gl.uniform_matrix_4_f32_slice(at("u_Seen").as_ref(), false, &seen.to_cols_array());
        gl.uniform_4_f32(at("u_Tint").as_ref(), paint.color.x, paint.color.y, paint.color.z, paint.alpha);
        gl.uniform_1_f32(at("u_Brightness").as_ref(), paint.brightness);
        let glow_color = paint.emissive;
        gl.uniform_4_f32(at("u_Emissive").as_ref(), glow_color.x, glow_color.y, glow_color.z, paint.emissive_brightness);
        color("u_Above", paint.ambient.0);
        color("u_Below", paint.ambient.1);
        gl.uniform_1_i32(at("u_Hdr").as_ref(), i32::from(paint.hdr));
        gl.uniform_1_i32(at("u_Premultiplied").as_ref(), i32::from(paint.premultiplied));
        gl.uniform_1_i32(at("u_Texture").as_ref(), 0);
        gl.uniform_1_i32(at("u_Masks").as_ref(), 1);
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, Some(paint.masks.unwrap_or(space.nothing)));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(paint.texture));
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LEQUAL);
        gl.depth_mask(paint.opaque);
        if paint.opaque {
            gl.disable(glow::BLEND);
        } else {
            gl.enable(glow::BLEND);
            gl.blend_equation_separate(glow::FUNC_ADD, glow::MAX);
            let behind = if paint.additive { glow::ONE } else { glow::ONE_MINUS_SRC_ALPHA };
            gl.blend_func_separate(glow::SRC_ALPHA, behind, glow::ONE, glow::ONE);
        }
        if !paint.both_sides {
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
            // Turned over with the picture.
            gl.front_face(glow::CW);
        }
        gl.bind_vertex_array(Some(shape.vertex_array));
        gl.draw_elements(glow::TRIANGLES, shape.indices, glow::UNSIGNED_INT, 0);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.front_face(glow::CCW);
        gl.disable(glow::CULL_FACE);
        gl.disable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.depth_mask(true);
        gl.disable(glow::DEPTH_TEST);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}
