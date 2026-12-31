//! Compiling one preprocessed shader and running it as a fullscreen pass.
//!
//! Post-process effects are, geometrically, always the same quad — so rather
//! than run Wallpaper Engine's own vertex shader (option (a) in plan.md §5.4),
//! every pass here uses one fixed quad and feeds it the `a_Position`/
//! `a_TexCoord` attributes and `g_ModelViewProjectionMatrix`/
//! `g_TextureNResolution` uniforms its vertex shader expects, computed for an
//! identity transform. Effects whose vertex stage displaces geometry (some
//! sway effects) are out of scope until one is found in the corpus.

use anyhow::{Context as _, Result, bail};
use glow::HasContext;
use std::collections::HashMap;

/// GL enum constants are `u32`, but the API's own setter parameters are `i32`
/// — a mismatch from the spec's `GLenum`/`GLint` split, not a real risk: every
/// constant used here is a small fixed value, nowhere near `i32::MAX`.
fn gl_enum(value: u32) -> i32 {
    value.cast_signed()
}

/// A compiled vertex+fragment program.
pub struct Program {
    pub handle: glow::Program,
    /// How many floats each active float/vector uniform actually takes, read
    /// back from the linked program.
    ///
    /// The two stages do not always agree on a uniform's type — WE's own
    /// `clouds` declares `g_CloudSpeeds` as `vec2` in the vertex shader and
    /// `vec4` in the fragment — and only one of the two survives linking.
    /// Uploading the other one's width is an `INVALID_OPERATION` that kills the
    /// draw, so the link is the authority on what to send.
    float_widths: HashMap<String, usize>,
}

pub fn compile_program(gl: &glow::Context, vertex_src: &str, fragment_src: &str) -> Result<Program> {
    let program = unsafe { gl.create_program() }.map_err(|error| anyhow::anyhow!(error))?;

    let vertex = compile_stage(gl, glow::VERTEX_SHADER, vertex_src, "vertex")?;
    let fragment = compile_stage(gl, glow::FRAGMENT_SHADER, fragment_src, "fragment")?;

    unsafe {
        // Where `build_quad` feeds them. A wallpaper's shader has no `layout` to say so, and the order a linker
        // picks on its own is unspecified.
        gl.bind_attrib_location(program, 0, "a_Position");
        gl.bind_attrib_location(program, 1, "a_TexCoord");
        gl.attach_shader(program, vertex);
        gl.attach_shader(program, fragment);
        gl.link_program(program);
    }

    let ok = unsafe { gl.get_program_link_status(program) };
    let log = unsafe { gl.get_program_info_log(program) };
    unsafe {
        gl.detach_shader(program, vertex);
        gl.detach_shader(program, fragment);
        gl.delete_shader(vertex);
        gl.delete_shader(fragment);
    }
    if !ok {
        bail!("linking the shader program: {log}");
    }

    Ok(Program { handle: program, float_widths: float_widths(gl, program) })
}

/// The GL renderer string: which GPU and driver the context is on.
pub fn renderer(gl: &glow::Context) -> String {
    // Safety: a string query on the current context.
    unsafe { gl.get_parameter_string(glow::RENDERER) }
}

/// Limit drawing to `rect`, `[x0, y0, x1, y1)` in the bound target's own rows (row 0 first), or lift it.
pub fn limit_to(gl: &glow::Context, rect: Option<[i32; 4]>) {
    // Safety: plain fixed-function state on the current context.
    unsafe {
        match rect {
            Some([x0, y0, x1, y1]) => {
                gl.enable(glow::SCISSOR_TEST);
                gl.scissor(x0, y0, x1 - x0, y1 - y0);
            }
            None => gl.disable(glow::SCISSOR_TEST),
        }
    }
}

/// Whether the linked program actually reads float uniform `name`.
pub fn uses_uniform(program: &Program, name: &str) -> bool {
    program.float_widths.contains_key(name)
}

/// The spectra a program reads: which uniform, of which side and in how many bands.
pub fn spectra(program: &Program) -> impl Iterator<Item = (&str, usize, usize)> {
    let found = |name: &'_ String| crate::audio::spectrum_uniform(name);
    program.float_widths.keys().filter_map(move |name| found(name).map(|(side, count)| (name.trim_end_matches("[0]"), side, count)))
}

/// Component count per active float-typed uniform, by name.
fn float_widths(gl: &glow::Context, program: glow::Program) -> HashMap<String, usize> {
    let count = unsafe { gl.get_active_uniforms(program) };
    (0..count)
        .filter_map(|index| {
            let uniform = unsafe { gl.get_active_uniform(program, index) }?;
            let width = match uniform.utype {
                glow::FLOAT => 1,
                glow::FLOAT_VEC2 => 2,
                glow::FLOAT_VEC3 => 3,
                glow::FLOAT_VEC4 => 4,
                _ => return None,
            };
            Some((uniform.name, width))
        })
        .collect()
}

fn compile_stage(gl: &glow::Context, kind: u32, source: &str, label: &str) -> Result<glow::Shader> {
    let shader = unsafe { gl.create_shader(kind) }.map_err(|error| anyhow::anyhow!(error))?;
    unsafe {
        gl.shader_source(shader, source);
        gl.compile_shader(shader);
    }
    if unsafe { gl.get_shader_compile_status(shader) } {
        return Ok(shader);
    }
    let log = unsafe { gl.get_shader_info_log(shader) };
    unsafe { gl.delete_shader(shader) };
    bail!("compiling the {label} shader: {log}");
}

/// An off-screen render target: one RGBA8 texture behind one framebuffer.
pub struct Target {
    pub texture: glow::Texture,
    pub framebuffer: glow::Framebuffer,
    pub width: u32,
    pub height: u32,
    format: Format,
}

/// Colour format for a render target.
///
/// `Hdr` is what `general.hdr` means: values above 1.0 survive instead of
/// clamping at the end of every pass. It matters most for bloom, whose
/// threshold is only meaningful if something can exceed it — `scene_example8`'s
/// sun is a shader result well past 1.0, and in an 8-bit target it lands at
/// exactly 1.0 with the rest of the sky, so a 0.65 threshold extracts almost
/// nothing and the sunset loses its glow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Ldr,
    Hdr,
}

impl Format {
    fn internal(self) -> u32 {
        match self {
            Format::Ldr => glow::RGBA8,
            Format::Hdr => glow::RGBA16F,
        }
    }

    fn component(self) -> u32 {
        match self {
            Format::Ldr => glow::UNSIGNED_BYTE,
            Format::Hdr => glow::HALF_FLOAT,
        }
    }
}

impl Target {
    pub fn new(gl: &glow::Context, width: u32, height: u32) -> Result<Target> {
        Target::with_format(gl, width, height, Format::Ldr)
    }

    pub fn with_format(gl: &glow::Context, width: u32, height: u32, format: Format) -> Result<Target> {
        let texture = unsafe { gl.create_texture() }.map_err(|error| anyhow::anyhow!(error))?;
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            allot(gl, width, height, format);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, gl_enum(glow::LINEAR));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, gl_enum(glow::LINEAR));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, gl_enum(glow::CLAMP_TO_EDGE));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, gl_enum(glow::CLAMP_TO_EDGE));
        }

        let framebuffer = unsafe { gl.create_framebuffer() }.map_err(|error| anyhow::anyhow!(error))?;
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture),
                0,
            );
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                bail!("framebuffer incomplete: {status:#x}");
            }
        }

        Ok(Target { texture, framebuffer, width, height, format })
    }

    /// Make it another size, and empty: the same texture, so that whoever reads it still does.
    pub fn resize(&mut self, gl: &glow::Context, (width, height): (u32, u32)) {
        if (width, height) == (self.width, self.height) {
            return;
        }
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
            allot(gl, width, height, self.format);
        }
        (self.width, self.height) = (width, height);
        clear_target(gl, self, [0.0; 4]);
    }
}

/// Room for this many pixels in the texture bound.
unsafe fn allot(gl: &glow::Context, width: u32, height: u32, format: Format) {
    // Wallpaper-sized canvases stay far under i32::MAX; the driver takes
    // signed dimensions because it also accepts negative border sizes we
    // never use.
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (width, height) = (width as i32, height as i32);
    let nothing = glow::PixelUnpackData::Slice(None);
    unsafe { gl.tex_image_2d(glow::TEXTURE_2D, 0, gl_enum(format.internal()), width, height, 0, glow::RGBA, format.component(), nothing) };
}

/// Upload an RGBA image as a `CLAMP_TO_EDGE`, linearly filtered texture.
pub fn upload_texture(gl: &glow::Context, image: &image::RgbaImage) -> Result<glow::Texture> {
    upload_with_wrap(gl, image, glow::CLAMP_TO_EDGE)
}

/// Upload an image with the smaller copies to draw it small from, each half the last; just the one if that is all there is.
pub fn upload_levels(gl: &glow::Context, levels: &[image::RgbaImage]) -> Result<glow::Texture> {
    let texture = upload_texture(gl, levels.first().context("a texture of no images")?)?;
    if levels.len() < 2 {
        return Ok(texture);
    }
    let mut last = 0;
    for (level, image) in (0i32..).zip(levels) {
        let (width, height) = (i32::try_from(image.width())?, i32::try_from(image.height())?);
        let pixels = glow::PixelUnpackData::Slice(Some(image.as_raw()));
        // Safety: `upload_texture` left the texture bound, and the slice is `width * height` RGBA bytes.
        unsafe {
            let format = gl_enum(glow::RGBA8);
            gl.tex_image_2d(glow::TEXTURE_2D, level, format, width, height, 0, glow::RGBA, glow::UNSIGNED_BYTE, pixels);
        }
        last = level;
    }
    // Safety: as above.
    unsafe {
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, last);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, gl_enum(glow::LINEAR_MIPMAP_LINEAR));
    }
    Ok(texture)
}

/// As `upload_texture`, but `REPEAT` — for the synthesized tiling noise
/// builtins, which shaders sample well outside `[0, 1]` (scaled by
/// `g_NoiseScale` and offset by `g_Time`).
pub fn upload_repeating_texture(gl: &glow::Context, image: &image::RgbaImage) -> Result<glow::Texture> {
    upload_with_wrap(gl, image, glow::REPEAT)
}

/// Replace the pixels of an existing texture, which must already be `image`'s
/// dimensions. The live simulator re-uploads a puppet or particle layer's
/// image every frame; reusing the texture object avoids churning GL handles.
///
/// The full re-spec via `tex_image_2d` (rather than `tex_sub_image_2d`) is
/// deliberate: it orphans the old storage so the driver does not stall this
/// upload behind the previous frame's sampling of the same texture.
pub fn update_texture(gl: &glow::Context, texture: glow::Texture, image: &image::RgbaImage) {
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper textures are nowhere near i32::MAX")]
    let (width, height) = (image.width() as i32, image.height() as i32);
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            gl_enum(glow::RGBA8),
            width,
            height,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(Some(image.as_raw())),
        );
    }
}

/// Free a texture handle (used when a per-frame layer image changes size and
/// its texture has to be reallocated).
pub fn delete_texture(gl: &glow::Context, texture: glow::Texture) {
    unsafe { gl.delete_texture(texture) };
}

fn upload_with_wrap(gl: &glow::Context, image: &image::RgbaImage, wrap: u32) -> Result<glow::Texture> {
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper textures are nowhere near i32::MAX")]
    let (width, height) = (image.width() as i32, image.height() as i32);

    let texture = unsafe { gl.create_texture() }.map_err(|error| anyhow::anyhow!(error))?;
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            gl_enum(glow::RGBA8),
            width,
            height,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(Some(image.as_raw())),
        );
        // A tiling texture is sampled at any scale and often at an explicit level: `clouds` reads its
        // noise with textureLod at `smoothness`, through a perspective warp that shrinks it towards the
        // horizon. Without a mip chain every level is the full-detail base, which aliases into bright
        // streaks where WE averages to a faint haze (scene_example4's sky, around its moon).
        let min_filter = if wrap == glow::REPEAT {
            gl.generate_mipmap(glow::TEXTURE_2D);
            glow::LINEAR_MIPMAP_LINEAR
        } else {
            glow::LINEAR
        };
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, gl_enum(min_filter));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, gl_enum(glow::LINEAR));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, gl_enum(wrap));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, gl_enum(wrap));
    }
    Ok(texture)
}

/// A single-pixel texture, for the shim's `util/noflow` and `util/black`
/// stand-ins: a slot whose annotation says "use this when nothing is bound".
pub fn solid_texture(gl: &glow::Context, rgba: [u8; 4]) -> Result<glow::Texture> {
    let texture = unsafe { gl.create_texture() }.map_err(|error| anyhow::anyhow!(error))?;
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            gl_enum(glow::RGBA8),
            1,
            1,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(Some(&rgba)),
        );
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, gl_enum(glow::NEAREST));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, gl_enum(glow::NEAREST));
    }
    Ok(texture)
}

/// The fixed fullscreen quad a pass draws: two triangles, `a_Position`
/// (clip-space xyz) interleaved with `a_TexCoord` (0..1).
pub struct Quad {
    pub vertex_array: glow::VertexArray,
    buffer: glow::Buffer,
}

/// The quad every effect pass uses to resample the previous result: V is
/// aligned so texel row 0 of the input lands at texel row 0 of the output
/// (`glFramebufferTexture`'s own row 0, at the bottom of NDC) — a pass with
/// no displacement leaves row order alone. This is what keeps texel row 0
/// meaning "the base image's own row 0" (its visual top, since that is what
/// `upload_texture` puts there) through any number of chained passes.
pub fn build_quad(gl: &glow::Context) -> Result<Quad> {
    #[rustfmt::skip]
    let vertices: [f32; 20] = [
        // x,    y,    z,   u,   v
        -1.0, -1.0, 0.0,  0.0, 0.0,
         1.0, -1.0, 0.0,  1.0, 0.0,
        -1.0,  1.0, 0.0,  0.0, 1.0,
         1.0,  1.0, 0.0,  1.0, 1.0,
    ];
    build_quad_from(gl, &vertices)
}

/// `build_quad` showing `spread` times the texture space of the layer, about its centre.
pub fn build_wide_quad(gl: &glow::Context, spread: f32) -> Result<Quad> {
    let (low, high) = (0.5 - spread / 2.0, 0.5 + spread / 2.0);
    #[rustfmt::skip]
    let vertices: [f32; 20] = [
        -1.0, -1.0, 0.0,  low, low,
         1.0, -1.0, 0.0,  high, low,
        -1.0,  1.0, 0.0,  low, high,
         1.0,  1.0, 0.0,  high, high,
    ];
    build_quad_from(gl, &vertices)
}

/// `build_quad` for a shader that moves its vertices, and the matrix that goes with it: WE's quad is the layer in its
/// own units about its centre, y up, and such shaders count on it — `transform` adds an offset of 120 units,
/// `foliagesway` 100 times its strength, `perspective` and `skew` a share of the texture's size. `spread` times as
/// much of the plane as the layer covers fits in the target.
pub fn build_unit_quad(gl: &glow::Context, units: (f32, f32), spread: f32) -> Result<(Quad, [f32; 16])> {
    let (vertices, matrix) = unit_quad(units, spread);
    Ok((build_quad_from(gl, &vertices)?, matrix))
}

/// Have a quad of `build_unit_quad` cover a layer of another size; returns its new matrix.
pub fn fit_unit_quad(gl: &glow::Context, quad: &Quad, units: (f32, f32), spread: f32) -> [f32; 16] {
    let (vertices, matrix) = unit_quad(units, spread);
    unsafe {
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad.buffer));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes_of(&vertices), glow::STATIC_DRAW);
    }
    matrix
}

fn unit_quad((width, height): (f32, f32), spread: f32) -> ([f32; 20], [f32; 16]) {
    let (x, y) = (width.max(1.0) / 2.0, height.max(1.0) / 2.0);
    #[rustfmt::skip]
    let vertices: [f32; 20] = [
        -x,  y, 0.0,  0.0, 0.0,
         x,  y, 0.0,  1.0, 0.0,
        -x, -y, 0.0,  0.0, 1.0,
         x, -y, 0.0,  1.0, 1.0,
    ];
    let mut matrix = IDENTITY;
    // Texel row 0, the visual top, is the bottom of NDC.
    (matrix[0], matrix[5]) = (1.0 / (x * spread), -1.0 / (y * spread));
    (vertices, matrix)
}

/// The quad `blit_to_screen` uses instead: going from texel-row-0-is-top
/// texture space to an actual displayed window needs exactly one flip,
/// since GL always rasterizes NDC's top edge to the window's top row. `V=0`
/// at NDC's top supplies that flip directly, the same way `read_rgba`
/// supplies it by reversing rows after `glReadPixels` for the PNG/video path.
pub fn build_display_quad(gl: &glow::Context) -> Result<Quad> {
    #[rustfmt::skip]
    let vertices: [f32; 20] = [
        // x,    y,    z,   u,   v
        -1.0, -1.0, 0.0,  0.0, 1.0,
         1.0, -1.0, 0.0,  1.0, 1.0,
        -1.0,  1.0, 0.0,  0.0, 0.0,
         1.0,  1.0, 0.0,  1.0, 0.0,
    ];
    build_quad_from(gl, &vertices)
}

fn build_quad_from(gl: &glow::Context, vertices: &[f32; 20]) -> Result<Quad> {
    // The vertex layout is fixed (xyz, then uv), so its byte offsets are
    // compile-time constants rather than a `size_of::<f32>()` cast.
    const STRIDE: i32 = 5 * 4;
    const UV_OFFSET: i32 = 3 * 4;
    let bytes = bytes_of(vertices);

    let vertex_array = unsafe { gl.create_vertex_array() }.map_err(|error| anyhow::anyhow!(error))?;
    let buffer = unsafe { gl.create_buffer() }.map_err(|error| anyhow::anyhow!(error))?;
    unsafe {
        gl.bind_vertex_array(Some(vertex_array));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::STATIC_DRAW);

        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, STRIDE, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, STRIDE, UV_OFFSET);

        gl.bind_vertex_array(None);
    }

    Ok(Quad { vertex_array, buffer })
}

pub fn bytes_of(values: &[f32]) -> &[u8] {
    // Safety: any bit pattern is a valid `f32`, and the slice's lifetime and
    // length are carried through unchanged — this is a reinterpretation, not
    // a resize.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

/// Everything one draw call binds beyond the program itself.
pub struct DrawCall<'a> {
    pub program: &'a Program,
    pub quad: &'a Quad,
    pub target: &'a Target,
    /// `(uniform name, texture, texture unit)`.
    pub textures: &'a [(&'a str, glow::Texture)],
    pub floats: &'a [(&'a str, &'a [f32])],
    pub ints: &'a [(&'a str, i32)],
    /// `a_Position`/`a_TexCoord` attribute locations are fixed by `build_quad`;
    /// `mvp` is the 4x4 matrix bound to `g_ModelViewProjectionMatrix`.
    pub mvp: &'a [f32; 16],
    /// `g_EffectTextureProjectionMatrixInverse`: from the canvas to the layer, both running from -1 to 1, y up.
    pub unproject: &'a [f32; 16],
}

/// Bind everything a `DrawCall` names, draw the quad, and leave the GL state
/// as this function found it (program 0, framebuffer 0).
pub const IDENTITY: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

pub fn draw(gl: &glow::Context, call: &DrawCall) -> Result<()> {
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (width, height) = (call.target.width as i32, call.target.height as i32);

    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(call.target.framebuffer));
        gl.viewport(0, 0, width, height);
        gl.use_program(Some(call.program.handle));
        gl.bind_vertex_array(Some(call.quad.vertex_array));
    }

    set_uniform_matrix4(gl, call.program.handle, "g_ModelViewProjectionMatrix", call.mvp);
    // An effect pass draws in its own texture space, so WE's other effect projections are the
    // identity here; left unset they are zero, and `depthparallax` normalises a zero vector
    // taken from one into NaN texture coordinates, blanking the layer.
    for name in [
        "g_ModelViewProjectionMatrixInverse",
        "g_EffectTextureProjectionMatrix",
        "g_EffectModelViewProjectionMatrix",
        "g_EffectModelViewProjectionMatrixInverse",
    ] {
        set_uniform_matrix4(gl, call.program.handle, name, &IDENTITY);
    }
    set_uniform_matrix4(gl, call.program.handle, "g_EffectTextureProjectionMatrixInverse", call.unproject);
    for (name, values) in call.floats {
        // Both stages' declarations reach here, and where they disagree only
        // the linked width can be uploaded.
        if call.program.float_widths.get(*name).is_some_and(|width| *width != values.len()) {
            continue;
        }
        set_uniform_floats(gl, call.program.handle, name, values);
    }
    for (name, value) in call.ints {
        set_uniform_int(gl, call.program.handle, name, *value);
    }
    for (unit, (name, texture)) in call.textures.iter().enumerate() {
        bind_sampler(gl, call.program.handle, name, *texture, unit);
    }

    let error = unsafe {
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        gl.get_error()
    };
    if error != glow::NO_ERROR {
        bail!("GL error {error:#x} drawing the pass");
    }
    Ok(())
}

/// A trivial passthrough program: samples one texture and draws it fullscreen
/// onto whichever framebuffer is bound. Its own attribute locations are
/// pinned explicitly, unlike the effect passes' shim-translated shaders,
/// since this one is ours to write from scratch.
pub struct BlitProgram {
    program: Program,
}

const BLIT_VERTEX: &str = "#version 330 core\n\
    layout(location = 0) in vec3 a_Position;\n\
    layout(location = 1) in vec2 a_TexCoord;\n\
    out vec2 v_TexCoord;\n\
    void main() {\n\
        v_TexCoord = a_TexCoord;\n\
        gl_Position = vec4(a_Position, 1.0);\n\
    }\n";
const BLIT_FRAGMENT: &str = "#version 330 core\n\
    in vec2 v_TexCoord;\n\
    out vec4 o_Color;\n\
    uniform sampler2D u_Texture;\n\
    void main() {\n\
        o_Color = texture(u_Texture, v_TexCoord);\n\
    }\n";

pub fn compile_blit_program(gl: &glow::Context) -> Result<BlitProgram> {
    Ok(BlitProgram { program: compile_program(gl, BLIT_VERTEX, BLIT_FRAGMENT)? })
}

/// What to do when the content and the window it is drawn into disagree about
/// aspect ratio. Never stretches, either way.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// All of the content, with black bars — a window the user resized.
    Contain,
    /// All of the window, overflowing off two edges — a desktop background,
    /// where a black bar is not an option.
    Cover,
}

/// The sub-rectangle of a `window`-sized viewport that shows `content` at its
/// own aspect ratio, centered — `(x, y, width, height)` in the framebuffer's
/// own bottom-left-origin coordinates. Under `Cover` the rectangle is larger
/// than the window and its offsets go negative, which the viewport takes: GL
/// clips whatever falls outside.
pub fn fit_rect(content: (u32, u32), window: (i32, i32), fit: Fit) -> (i32, i32, i32, i32) {
    #[expect(clippy::cast_precision_loss, reason = "wallpaper/window dimensions are nowhere near f32's 2^24 exact range")]
    let (content_w, content_h, window_w, window_h) =
        (content.0 as f32, content.1 as f32, window.0 as f32, window.1 as f32);
    let (by_width, by_height) = (window_w / content_w, window_h / content_h);
    let scale = match fit {
        Fit::Contain => by_width.min(by_height),
        Fit::Cover => by_width.max(by_height),
    };
    #[expect(clippy::cast_possible_truncation, reason = "scaling a window-sized rect; always fits back in i32")]
    let (width, height) = ((content_w * scale) as i32, (content_h * scale) as i32);
    ((window.0 - width) / 2, (window.1 - height) / 2, width, height)
}

/// Draw `texture` to `screen`, the window (`None`) or the framebuffer that stands for it, `fit` within `window`'s
/// dimensions so `content`'s own aspect ratio survives — never stretched to
/// fill an arbitrarily-shaped window. `quad` should be `build_display_quad`'s,
/// not `build_quad`'s — see the difference between the two — but for a
/// framebuffer whose first row is its top.
pub fn blit_to_screen(
    gl: &glow::Context,
    (screen, window): (Option<glow::Framebuffer>, (i32, i32)),
    blit: &BlitProgram,
    quad: &Quad,
    texture: glow::Texture,
    content: (u32, u32),
    fit: Fit,
) {
    let (x, y, width, height) = fit_rect(content, window, fit);
    // Only `Contain` can leave a bar to clear. Under `Cover` the quad covers
    // every pixel of the window, so the clear would write a window's worth of
    // black that the very next draw overwrites. Tested on the extents rather
    // than on `x`/`y`: integer halving can put the offset at 0 while still
    // leaving an odd pixel column uncovered on the far side.
    let bars = width < window.0 || height < window.1;
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, screen);
        if bars {
            gl.viewport(0, 0, window.0, window.1);
            gl.clear_color(0.0, 0.0, 0.0, 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT);
        }

        gl.viewport(x, y, width, height);
        gl.use_program(Some(blit.program.handle));
        gl.bind_vertex_array(Some(quad.vertex_array));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        if let Some(location) = gl.get_uniform_location(blit.program.handle, "u_Texture") {
            gl.uniform_1_i32(Some(&location), 0);
        }
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        gl.bind_vertex_array(None);
        gl.use_program(None);
    }
}

/// Copies a rectangle out of the composited frame into a target of that size —
/// how a composition layer gets its input, since what it renders is whatever
/// the frame already holds underneath it.
pub struct RegionCopy {
    program: Program,
    quad: Quad,
}

const REGION_VERTEX: &str = "#version 330 core\n\
    layout(location = 0) in vec3 a_Position;\n\
    layout(location = 1) in vec2 a_TexCoord;\n\
    uniform vec4 u_Rect;\n\
    uniform vec2 u_Roll;\n\
    uniform vec2 u_Source;\n\
    out vec2 v_TexCoord;\n\
    void main() {\n\
        vec2 local = (a_TexCoord - 0.5) * u_Rect.zw;\n\
        vec2 rolled = vec2(local.x * u_Roll.x + local.y * u_Roll.y, -local.x * u_Roll.y + local.y * u_Roll.x);\n\
        v_TexCoord = (u_Rect.xy + u_Rect.zw * 0.5 + rolled) / u_Source;\n\
        gl_Position = vec4(a_Position, 1.0);\n\
    }\n";
const REGION_FRAGMENT: &str = "#version 330 core\n\
    in vec2 v_TexCoord;\n\
    out vec4 o_Color;\n\
    uniform sampler2D u_Texture;\n\
    uniform int u_Straighten;\n\
    uniform float u_Alpha;\n\
    uniform float u_Gain;\n\
    void main() {\n\
        o_Color = texture(u_Texture, v_TexCoord);\n\
        o_Color.a *= u_Alpha;\n\
        o_Color.rgb *= u_Gain;\n\
        if (u_Straighten != 0) { o_Color.rgb /= max(o_Color.a, 1.0 / 255.0); }\n\
    }\n";

pub fn compile_region_copy(gl: &glow::Context) -> Result<RegionCopy> {
    Ok(RegionCopy { program: compile_program(gl, REGION_VERTEX, REGION_FRAGMENT)?, quad: build_quad(gl)? })
}

/// Fill `region` with the `(left, top, width, height)` rectangle of `source`, turned `roll` about its centre
/// the way `composite_layer_blended` turns a quad, from a `source_size` texture in the same row-preserving
/// orientation as the composite target. A rolled composition layer has to read the pixels it will be drawn
/// back over, or its content lands rotated against the frame (3308867900's `飘动` layers). Sampling is clamped
/// at the edges, so a rectangle that hangs off the canvas smears its border rather than wrapping.
///
/// `straighten` divides the alpha back out: layers stacked over a transparent target leave premultiplied
/// colour, and a chain or the compositor wants it straight.
#[expect(clippy::too_many_arguments, reason = "a rectangle out of one texture into another")]
pub fn copy_region(
    gl: &glow::Context,
    copier: &RegionCopy,
    region: &Target,
    source: glow::Texture,
    source_size: (u32, u32),
    rect: Area,
    roll: f32,
    straighten: bool,
) {
    unsafe { gl.disable(glow::BLEND) };
    draw_region(gl, copier, region, source, source_size, rect, roll, straighten, (1.0, 1.0));
}

/// Blend a text's `glyphs` over the whole of `region`, `(alpha, gain)` times as opaque and as bright, and leave its alpha theirs squared,
/// wherever it was: WE draws them there with one blend for colour and alpha alike (recorded, plan.md §4.44).
pub fn ink_region(gl: &glow::Context, copier: &RegionCopy, region: &Target, glyphs: glow::Texture, strength: (f32, f32)) {
    unsafe {
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA, glow::SRC_ALPHA, glow::ZERO);
    }
    draw_region(gl, copier, region, glyphs, (1, 1), (0.0, 0.0, 1.0, 1.0), 0.0, false, strength);
    unsafe { gl.disable(glow::BLEND) };
}

#[expect(clippy::too_many_arguments, reason = "a rectangle out of one texture into another")]
fn draw_region(
    gl: &glow::Context,
    copier: &RegionCopy,
    region: &Target,
    source: glow::Texture,
    source_size: (u32, u32),
    (left, top, width, height): Area,
    roll: f32,
    straighten: bool,
    (alpha, gain): (f32, f32),
) {
    #[expect(clippy::cast_precision_loss, reason = "canvas coordinates, nowhere near f32's 2^24 exact range")]
    let (rect, source_size) = ([left, top, width, height], [source_size.0 as f32, source_size.1 as f32]);

    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (target_w, target_h) = (region.width as i32, region.height as i32);
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(region.framebuffer));
        gl.viewport(0, 0, target_w, target_h);
        gl.use_program(Some(copier.program.handle));
        gl.bind_vertex_array(Some(copier.quad.vertex_array));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(source));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, gl_enum(glow::CLAMP_TO_EDGE));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, gl_enum(glow::CLAMP_TO_EDGE));
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Texture") {
            gl.uniform_1_i32(Some(&location), 0);
        }
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Alpha") {
            gl.uniform_1_f32(Some(&location), alpha);
        }
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Gain") {
            gl.uniform_1_f32(Some(&location), gain);
        }
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Straighten") {
            gl.uniform_1_i32(Some(&location), i32::from(straighten));
        }
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Rect") {
            gl.uniform_4_f32_slice(Some(&location), &rect);
        }
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Roll") {
            gl.uniform_2_f32_slice(Some(&location), &[roll.cos(), roll.sin()]);
        }
        if let Some(location) = gl.get_uniform_location(copier.program.handle, "u_Source") {
            gl.uniform_2_f32_slice(Some(&location), &source_size);
        }
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

/// Draws one placed layer texture into a canvas-sized target, under a blend
/// mode. The live simulator runs each layer's effect chain separately and then
/// stacks the results here, the GPU equivalent of `compose::flatten`.
pub struct LayerCompositor {
    program: Program,
    quad: Quad,
}

/// Places the layer's quad itself rather than leaning on the viewport, so it
/// can be rolled about its own centre.
///
/// `u_Rect` is the same `(left, top, width, height)` the viewport took before,
/// and at zero roll this reproduces it exactly: the corner at texcoord (s, t)
/// lands at `(left + s·w, top + t·h)`, which is what `glViewport` did.
/// `v_Backdrop` is the place on the target itself, which the backdrop is a copy of.
///
/// A positive roll turns counter-clockwise on screen, as in WE's y-up scene space: `local` is in y-down
/// pixels, hence the signs. 3470764447's text group, scripted to −15°, leans clockwise in WE (plan.md §4.34).
const COMPOSITE_VERTEX: &str = "#version 330 core\n\
    layout(location = 0) in vec3 a_Position;\n\
    layout(location = 1) in vec2 a_TexCoord;\n\
    uniform vec4 u_Rect;\n\
    uniform vec2 u_Target;\n\
    uniform vec2 u_Roll;\n\
    uniform float u_Slant;\n\
    out vec2 v_TexCoord;\n\
    out vec2 v_Backdrop;\n\
    void main() {\n\
        vec2 local = (a_TexCoord - 0.5) * u_Rect.zw;\n\
        local.x -= u_Slant * local.y;\n\
        vec2 rolled = vec2(local.x * u_Roll.x + local.y * u_Roll.y,\n\
                           -local.x * u_Roll.y + local.y * u_Roll.x);\n\
        vec2 pixel = u_Rect.xy + u_Rect.zw * 0.5 + rolled;\n\
        v_TexCoord = a_TexCoord;\n\
        v_Backdrop = pixel / u_Target;\n\
        gl_Position = vec4(pixel / u_Target * 2.0 - 1.0, 0.0, 1.0);\n\
    }\n";

/// `(left, top, width, height)` in pixels from the top left, to a fraction of one.
pub type Area = (f32, f32, f32, f32);

/// The pixels of the frame a blend-mode layer reads, which are copied out before it is drawn.
///
/// It is *not* the layer's own rect. A rolled quad reaches outside it: the layer
/// is drawn by rotating its rect about its own centre, so the corners swing out
/// and the fragments there have no backdrop under the old mapping. They clamped
/// to the copy's edge instead, which reads as a band of the frame's edge row
/// smeared down every column — `scene_example8`'s layer 30 is rolled 0.103 rad
/// across a 5877x3306 rect, which puts 293 rows of it above its own rect, and
/// those rows all soft-lit against canvas row 884 instead of against themselves.
///
/// Clipped to the canvas because nothing outside survives the viewport anyway,
/// and a layer's rect can be much larger than the frame — clipping keeps that
/// same layer's backdrop from being a 19-megatexel copy of a 8-megatexel canvas.
pub fn backdrop_rect(
    (left, top, width, height): Area,
    (roll, slant): (f32, f32),
    (canvas_width, canvas_height): (u32, u32),
) -> (i32, i32, i32, i32) {
    let (half_w, half_h) = (width / 2.0 + (slant * height / 2.0).abs(), height / 2.0);
    // Half-extent of the rotated rect's own bounding box, the standard form.
    let (cos, sin) = (roll.cos().abs(), roll.sin().abs());
    let (bound_w, bound_h) = (half_w * cos + half_h * sin, half_w * sin + half_h * cos);
    let (centre_x, centre_y) = (left + width / 2.0, top + half_h);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "a bounding box around a wallpaper layer, then clipped to the canvas"
    )]
    let (min_x, min_y, max_x, max_y) = (
        (centre_x - bound_w).floor() as i32,
        (centre_y - bound_h).floor() as i32,
        (centre_x + bound_w).ceil() as i32,
        (centre_y + bound_h).ceil() as i32,
    );

    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (canvas_w, canvas_h) = (canvas_width as i32, canvas_height as i32);
    let (clipped_left, clipped_top) = (min_x.max(0), min_y.max(0));
    // Both sides floored at one pixel: a layer entirely off-canvas would
    // otherwise invert the rectangle and divide by zero in the shader.
    let clipped_w = (max_x.min(canvas_w) - clipped_left).max(1);
    let clipped_h = (max_y.min(canvas_h) - clipped_top).max(1);
    (clipped_left, clipped_top, clipped_w, clipped_h)
}
/// The shim's blend-mode dispatch, reused verbatim.
///
/// It is self-contained GLSL — no includes, no HLSL intrinsics — so it drops
/// straight into the compositor, and reusing it means the layer blend and the
/// in-shader `ApplyBlending` an effect pass calls can never disagree. The
/// numbering was checked against Wallpaper Engine's own `common_blending.h`
/// and matches arm for arm.
const BLENDING: &str = include_str!("../shader/glsl/common_blending.glsl");

/// The blend-mode compositor's `main`.
///
/// `scene.json`'s `colorBlendMode` picks a Photoshop-style blend of the layer
/// against the frame beneath it. Unlike `translucent`/`additive` — which are GL
/// blend state — this needs the destination readable, so the backdrop is copied
/// in as a texture and the blend runs here.
///
/// The wiring is `genericimage2.frag`'s, which is where Wallpaper Engine does
/// this: it binds `_rt_FullFrameBuffer` under `#if BLENDMODE` and finishes with
///
/// ```glsl
/// gl_FragColor.rgb = ApplyBlending(BLENDMODE, screen.rgb, gl_FragColor.rgb, gl_FragColor.a);
/// gl_FragColor.a = screen.a;
/// ```
///
/// so the *frame* is the base, the layer is the blend, the layer's own alpha is
/// the opacity, and the result carries the frame's alpha — not the layer's. That
/// output then meets the frame again through the material's ordinary translucent
/// blend, which the `mix` by `dst.a` below folds in; with an opaque frame it is
/// the identity, and `scene_example8` clears to opaque.
///
/// `scene_example8` is the only corpus scene that uses this at all: four
/// objects, at modes 1 (darken), 4 (linear burn), 11 (overlay) and 12 (soft
/// light). All four darken, which is why compositing them plain-over pasted its
/// clouds onto the sky as bright slabs.
const COMPOSITE_MAIN: &str = "\n\
    in vec2 v_TexCoord;\n\
    in vec2 v_Backdrop;\n\
    out vec4 o_Color;\n\
    uniform sampler2D u_Texture;\n\
    uniform sampler2D u_Backdrop;\n\
    uniform int u_Mode;\n\
    uniform float u_Alpha;\n\
    uniform vec3 u_Gain;\n\
    uniform int u_Premultiplied;\n\
    void main() {\n\
        vec4 src = texture(u_Texture, v_TexCoord);\n\
        // Straight alpha takes the layer's alpha on .a alone: the blend's SRC_ALPHA applies it to the\n\
        // colour. Scaling .rgb too drew a fading layer at alpha squared (3326873240's notice panel, a\n\
        // 0.85 hold, measured 0.72 against WE's 0.86). A premultiplied source carries it in both.\n\
        if (u_Premultiplied != 0) { src *= u_Alpha; } else { src.a *= u_Alpha; }\n\
        src.rgb *= u_Gain;\n\
        if (u_Mode == 0) { o_Color = src; return; }\n\
        // The blend arms below are written against straight alpha, so a\n\
        // premultiplied source (the particle pass's target) has to be undone\n\
        // first — this is the path `scene_example8`'s refracting wet snow takes.\n\
        if (u_Premultiplied != 0) { src.rgb /= max(src.a, 1.0 / 255.0); }\n\
        vec4 dst = texture(u_Backdrop, clamp(v_Backdrop, 0.0, 1.0));\n\
        vec3 blended = ApplyBlending(u_Mode, dst.rgb, src.rgb, src.a);\n\
        o_Color = vec4(mix(dst.rgb, blended, dst.a), dst.a);\n\
    }\n";

pub fn compile_layer_compositor(gl: &glow::Context) -> Result<LayerCompositor> {
    let fragment = format!("#version 330 core\n{BLENDING}\n{COMPOSITE_MAIN}");
    Ok(LayerCompositor {
        program: compile_program(gl, COMPOSITE_VERTEX, &fragment)?,
        // Row-preserving, same as an effect pass: the target ends up with
        // texel row 0 == the canvas's visual top, which `blit_to_screen` then
        // flips once for the window.
        quad: build_quad(gl)?,
    })
}

/// Copy `from`'s pixels into `to`, which is of its size and format.
pub fn copy_target(gl: &glow::Context, from: &Target, to: &Target) {
    let (width, height) = (from.width.cast_signed(), from.height.cast_signed());
    unsafe {
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(from.framebuffer));
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(to.framebuffer));
        gl.blit_framebuffer(0, 0, width, height, 0, 0, width, height, glow::COLOR_BUFFER_BIT, glow::NEAREST);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

/// Copy the pixels of `from` in `(left, top, width, height)` to the same place in `to`, a target of its size and format.
pub fn copy_area(gl: &glow::Context, from: &Target, to: &Target, (left, top, width, height): (i32, i32, i32, i32)) {
    let (right, bottom) = (left + width, top + height);
    unsafe {
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(from.framebuffer));
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(to.framebuffer));
        gl.blit_framebuffer(left, top, right, bottom, left, top, right, bottom, glow::COLOR_BUFFER_BIT, glow::NEAREST);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

/// Fill `target` with a solid colour (the scene background) before any layer
/// is composited onto it.
pub fn clear_target(gl: &glow::Context, target: &Target, color: [f32; 4]) {
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (width, height) = (target.width as i32, target.height as i32);
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.framebuffer));
        gl.viewport(0, 0, width, height);
        gl.disable(glow::BLEND);
        gl.clear_color(color[0], color[1], color[2], color[3]);
        gl.clear(glow::COLOR_BUFFER_BIT);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

/// Confine every following draw to `(left, top, width, height)`, measured from
/// the target's top-left — GL's own scissor box counts rows from the bottom.
///
/// The particle pass knows the rectangle its system actually covers, and a
/// canvas-sized composite over a corner of the screen is pure fill.
pub fn set_scissor(gl: &glow::Context, (left, top, width, height): (i32, i32, i32, i32), target_height: i32) {
    unsafe {
        gl.enable(glow::SCISSOR_TEST);
        gl.scissor(left, target_height - top - height, width, height);
    }
}

pub fn clear_scissor(gl: &glow::Context) {
    unsafe { gl.disable(glow::SCISSOR_TEST) };
}

/// Composite `texture` into `target` at pixel rectangle `(left, top, width,
/// height)` measured from the canvas's top-left. `additive` picks between
/// `dst·(1-srcA) + src·srcA` (normal) and `dst + src·srcA` with the alpha
/// lifted to the brighter of the two (additive) — the same two rules
/// `compose::blit` uses on the CPU.
/// Composite a layer with `scene.json`'s `colorBlendMode` applied
/// against `backdrop` — the frame beneath this layer, already copied out of
/// `target` over the rectangle `backdrop_rect` returns for this layer. Mode 0 ignores the
/// backdrop entirely and takes the fixed-function path, which is every layer in
/// the corpus but four.
#[expect(clippy::too_many_arguments, reason = "one layer's full composite state")]
pub fn composite_layer_blended(
    gl: &glow::Context,
    compositor: &LayerCompositor,
    target: &Target,
    texture: glow::Texture,
    (left, top, width, height): Area,
    additive: bool,
    mode: i32,
    backdrop: Option<glow::Texture>,
    (roll, slant): (f32, f32),
    (alpha, gain): (f32, [f32; 3]),
    premultiplied: bool,
) {
    let blended = mode != 0 && backdrop.is_some();
    #[expect(clippy::cast_possible_wrap, reason = "wallpaper canvases are nowhere near i32::MAX")]
    let (target_width, target_height) = (target.width as i32, target.height as i32);
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.framebuffer));
        // The quad places itself now (see `COMPOSITE_VERTEX`), so the viewport
        // is the whole target — a rolled layer reaches outside its own rect.
        gl.viewport(0, 0, target_width, target_height);
        if blended {
            // The shader has already folded the backdrop in, so writing must
            // replace rather than blend a second time.
            gl.disable(glow::BLEND);
        } else {
            // A premultiplied source has its alpha already folded into RGB, so
            // it needs no source factor of its own; everything else is the same
            // rule.
            let source = if premultiplied { glow::ONE } else { glow::SRC_ALPHA };
            gl.enable(glow::BLEND);
            // Alpha keeps the larger of the two under either rule. It shows only inside an isolated group: 3497488774's
            // notice squares its group's alpha, and its 0.65 button over a 0.85 panel then matches WE's to 6 levels this
            // way, where a textbook "over" misses by 24.
            gl.blend_equation_separate(glow::FUNC_ADD, glow::MAX);
            let behind = if additive { glow::ONE } else { glow::ONE_MINUS_SRC_ALPHA };
            gl.blend_func_separate(source, behind, glow::ONE, glow::ONE);
        }

        gl.use_program(Some(compositor.program.handle));
        gl.bind_vertex_array(Some(compositor.quad.vertex_array));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Texture") {
            gl.uniform_1_i32(Some(&location), 0);
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Mode") {
            gl.uniform_1_i32(Some(&location), if blended { mode } else { 0 });
        }
        let rect = [left, top, width, height];
        #[expect(clippy::cast_precision_loss, reason = "canvas dimensions, nowhere near 2^24")]
        let size = [target.width as f32, target.height as f32];
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Rect") {
            gl.uniform_4_f32_slice(Some(&location), &rect);
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Target") {
            gl.uniform_2_f32_slice(Some(&location), &size);
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Roll") {
            gl.uniform_2_f32_slice(Some(&location), &[roll.cos(), roll.sin()]);
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Slant") {
            gl.uniform_1_f32(Some(&location), slant);
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Alpha") {
            gl.uniform_1_f32(Some(&location), alpha.clamp(0.0, 1.0));
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Gain") {
            gl.uniform_3_f32_slice(Some(&location), &gain);
        }
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Premultiplied") {
            gl.uniform_1_i32(Some(&location), i32::from(premultiplied));
        }
        gl.active_texture(glow::TEXTURE1);
        // Bind *something* even when there is no backdrop: the sampler is
        // declared either way, and an incomplete texture unit makes the whole
        // draw undefined on a strict driver (macOS logs it outright).
        gl.bind_texture(glow::TEXTURE_2D, Some(backdrop.unwrap_or(texture)));
        if let Some(location) = gl.get_uniform_location(compositor.program.handle, "u_Backdrop") {
            gl.uniform_1_i32(Some(&location), 1);
        }
        gl.active_texture(glow::TEXTURE0);
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);

        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.disable(glow::BLEND);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    }
}

fn bind_sampler(gl: &glow::Context, program: glow::Program, name: &str, texture: glow::Texture, unit: usize) {
    let Some(location) = (unsafe { gl.get_uniform_location(program, name) }) else {
        return;
    };
    // Wallpaper Engine shaders bind at most a handful of texture slots per
    // pass, nowhere near GL_MAX_TEXTURE_IMAGE_UNITS.
    #[expect(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        reason = "at most a handful of slots per pass"
    )]
    let unit = unit as i32;
    unsafe {
        #[expect(clippy::cast_sign_loss, reason = "unit is a small non-negative index")]
        gl.active_texture(glow::TEXTURE0 + unit as u32);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.uniform_1_i32(Some(&location), unit);
    }
}

fn set_uniform_matrix4(gl: &glow::Context, program: glow::Program, name: &str, values: &[f32; 16]) {
    let Some(location) = (unsafe { gl.get_uniform_location(program, name) }) else {
        return;
    };
    unsafe { gl.uniform_matrix_4_f32_slice(Some(&location), false, values) };
}

/// Set a uniform whose GLSL type is inferred from how many floats it got:
/// 1 -> float, 2 -> vec2, 3 -> vec3, 4 -> vec4, more -> an array of floats.
fn set_uniform_floats(gl: &glow::Context, program: glow::Program, name: &str, values: &[f32]) {
    let Some(location) = (unsafe { gl.get_uniform_location(program, name) }) else {
        return;
    };
    let location = Some(&location);
    unsafe {
        match values {
            [x] => gl.uniform_1_f32(location, *x),
            [x, y] => gl.uniform_2_f32(location, *x, *y),
            [x, y, z] => gl.uniform_3_f32(location, *x, *y, *z),
            [x, y, z, w] => gl.uniform_4_f32(location, *x, *y, *z, *w),
            [] => {}
            _ => gl.uniform_1_f32_slice(location, values),
        }
    }
}

fn set_uniform_int(gl: &glow::Context, program: glow::Program, name: &str, value: i32) {
    let Some(location) = (unsafe { gl.get_uniform_location(program, name) }) else {
        return;
    };
    unsafe { gl.uniform_1_i32(Some(&location), value) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contain_pillarboxes_when_the_window_is_relatively_taller() {
        let (x, y, width, height) = fit_rect((1600, 900), (900, 900), Fit::Contain);
        assert_eq!((width, height), (900, 506), "scaled to fit the narrower dimension");
        assert_eq!(x, 0, "full width used, no horizontal bars");
        assert_eq!(y, 197, "vertical bars split evenly above and below");
    }

    #[test]
    fn contain_letterboxes_when_the_window_is_relatively_wider() {
        let (x, y, width, height) = fit_rect((1600, 900), (1600, 1600), Fit::Contain);
        assert_eq!((width, height), (1600, 900), "scaled to fit the shorter dimension");
        assert_eq!(x, 0, "full width used, no horizontal bars");
        assert_eq!(y, 350, "vertical bars split evenly above and below");
    }

    #[test]
    fn either_fit_fills_the_window_exactly_when_aspect_ratios_match() {
        assert_eq!(fit_rect((1920, 1080), (1920, 1080), Fit::Contain), (0, 0, 1920, 1080));
        assert_eq!(fit_rect((1920, 1080), (1920, 1080), Fit::Cover), (0, 0, 1920, 1080));
    }

    /// The desktop-background case: a 16:9 canvas on the 3420x2214 screen
    /// §14.4 was measured on. Contain would leave a 145-point black bar above
    /// and below; Cover overflows sideways instead and covers every pixel.
    #[test]
    fn cover_overflows_rather_than_leaving_a_bar() {
        let window = (3420, 2214);
        let (x, y, width, height) = fit_rect((3840, 2160), window, Fit::Cover);
        assert_eq!((width, height), (3936, 2214), "scaled to fit the *taller* dimension");
        assert_eq!(y, 0, "no bar above or below — that is the whole point");
        assert_eq!(x, -258, "the overflow is split evenly off the left and right edges");
        assert!(x + width >= window.0, "the right edge of the window is covered");
    }
}
