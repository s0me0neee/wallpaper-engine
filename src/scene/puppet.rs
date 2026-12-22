//! Wallpaper Engine puppet-warp models (`models/*_puppet.mdl`).
//!
//! A puppet layer is a textured 2D triangle mesh with a small bone skeleton
//! and one or more baked animation clips (per-bone translation, Z rotation and
//! scale frames). Playing it means: sample the referenced clip at `g_Time`, build a
//! skin transform per bone (`animated_world * bind_world⁻¹`), blend each
//! vertex by its bone weights, then rasterize the deformed mesh through the
//! layer's texture. The result replaces the flat layer image in the per-layer
//! pipeline (`compose::prepare`), so a layer's effect chain still runs over
//! the warped image.
//!
//! The `MDLV0013` container layout and the skinning maths were reverse-
//! engineered by 3x-haust/workshop-wallpaper-bridge (MIT); ported here with a
//! fix for the 4-byte trailer that separates animation records (a two-clip
//! model in the corpus needs it).
//!
//! This module is coordinate and pixel arithmetic throughout — bone indices,
//! vertex counts, UV/position floats, raster bounds. The lossy-cast pedantic
//! lints fire on nearly every line and add nothing here (a puppet has at most
//! a few hundred vertices and its raster a few thousand pixels a side), so
//! they are scoped off module-wide rather than annotated per site.
#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bounded mesh/pixel arithmetic; see module docs"
)]

use anyhow::{Context, Result, bail};
use byteorder::{LittleEndian, ReadBytesExt};
use image::{Rgba, RgbaImage};
use smallvec::SmallVec;
use std::io::{Cursor, Read, Seek, SeekFrom};

/// A bone-indexed transient collection. Corpus puppets have 2–10 bones; the
/// cap is 256, but the common case stays on the stack.
type PerBone<T> = SmallVec<[T; 16]>;

/// `pos(12) + 4 bone indices(16) + 4 weights(16) + uv(8)`, the layout the
/// vertex-format word's low half calls 9.
const VERTEX_SIZE: usize = 52;
/// The bone indices and weights, present when the format word's high half has `0x0180`.
const SKIN_SIZE: usize = 32;

/// Format 15 inserts a normal, a tangent and a handedness sign between the
/// position and the bone indices: `pos(12) + normal(12) + tangent(12) +
/// handedness(4) + bones(16) + weights(16) + uv(8)`. None of the three matters
/// to a flat warp — every normal in the corpus is exactly `(0, 0, 1)` — so
/// they are skipped, but the stride they add is what tells the two apart.
const VERTEX_SIZE_LIT: usize = 80;
const LIT_VERTEX_PREFIX: i64 = 28;
const FRAME_SIZE: usize = 36; // 9 floats: translation(3), euler(3), scale(3)
const BONE_MATRIX_SIZE: usize = 64; // 4x4 f32 bind matrix, relative to the parent

const MAX_VERTICES: usize = 1 << 17;
const MAX_BONES: usize = 256;
const MAX_FRAMES: usize = 8192;
const MAX_ANIMATIONS: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct Vertex {
    pub x: f32,
    pub y: f32,
    pub u: f32,
    pub v: f32,
    pub bones: [i32; 4],
    pub weights: [f32; 4],
}

#[derive(Debug)]
pub struct Bone {
    pub parent: i32,
    /// Where the mesh was bound to the bone, relative to its parent. Clip frame 0 usually repeats it, but a
    /// piece moved after binding (3340796436's "Lonely Girl Pieces") keeps its texture-atlas spot here.
    pub bind: Affine,
}

/// One sampled bone pose: local translation, rotation about Z (radians) and
/// axis scale. Scale carries the blinks — an eye clip squashes `scale_y` to
/// ~0 and leaves translation and rotation almost untouched.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub x: f32,
    pub y: f32,
    pub rotation: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    /// Rotation about the X and Y axes, which a flat mesh shows only as y and x squashed by their cosine.
    /// 3490034653's halo is bound turned half way about X, so leaving these out flips it against its bind.
    pub tilt_x: f32,
    pub tilt_y: f32,
}

pub const POSE_REST: Pose = Pose { x: 0.0, y: 0.0, rotation: 0.0, scale_x: 1.0, scale_y: 1.0, tilt_x: 0.0, tilt_y: 0.0 };

/// What a clip does at its last frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Loop,
    /// Plays back down to its first frame, and round again.
    Mirror,
    /// Plays once and holds.
    Single,
}

/// A named moment in a clip, which the scripts' `animationEvent` hears.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct ClipEvent {
    #[serde(default)]
    pub frame: f32,
    #[serde(default)]
    pub name: String,
}

#[derive(Debug)]
pub struct Animation {
    pub id: u32,
    pub name: String,
    pub mode: Mode,
    pub fps: f32,
    /// `frames[frame][bone]`.
    pub frames: Vec<Vec<Pose>>,
    /// Which bones the clip moves. The word ahead of each track is 1 for a bone the clip leaves alone: 13098 of
    /// the library's 13100 such tracks never move and sit at the bind pose. It is what lets 3497488774 stack a
    /// body, a head and a leg clip, none of them additive, at full strength.
    pub keyed: Vec<bool>,
    /// `alphas[bone][frame]`: each bone's opacity, in the few clips that carry it — 3497488774's blink fades a
    /// lid out as it closes, and 2925278995's arm swaps one drawing for another.
    pub alphas: Vec<Vec<f32>>,
    pub events: Vec<ClipEvent>,
}

/// One clip as a puppet layer plays it at an instant (`scene.json`'s `animationlayers`, or what the scripts
/// made of them).
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
pub struct ClipPose {
    /// The clip's id in the model.
    pub id: u32,
    pub frame: f32,
    /// How far it pulls the pose built so far towards its own.
    pub blend: f32,
    /// Adds its movement since its own first frame, instead.
    pub additive: bool,
}

#[derive(Debug)]
pub struct Puppet {
    pub vertices: Vec<Vertex>,
    /// Flat triangle list into `vertices`.
    pub triangles: Vec<u32>,
    pub bones: Vec<Bone>,
    pub attachments: Vec<Attachment>,
    pub animations: Vec<Animation>,
}

/// A named point riding a bone (`MDAT0001`), which a child object's `attachment` hangs from. Bones themselves
/// are unnamed throughout the library; these names are the ones scenes use.
#[derive(Debug)]
pub struct Attachment {
    pub name: String,
    pub bone: usize,
    /// Relative to the bone.
    pub offset: Affine,
}

/// A NUL-terminated string, as the `.mdl` format uses for the material path
/// and clip names.
fn read_cstring(cursor: &mut Cursor<&[u8]>) -> Result<String> {
    let mut bytes = Vec::new();
    loop {
        let byte = cursor.read_u8()?;
        if byte == 0 {
            break;
        }
        bytes.push(byte);
        if bytes.len() > 4096 {
            bail!("unterminated string in puppet model");
        }
    }
    Ok(String::from_utf8(bytes)?)
}

fn skip(cursor: &mut Cursor<&[u8]>, count: i64) -> Result<()> {
    cursor.seek(SeekFrom::Current(count))?;
    Ok(())
}

/// Parse a puppet: an `MDLV` mesh block, an `MDLS` skeleton, and an optional
/// `MDLA` animation block.
///
/// Two container versions are in the corpus and they differ in exactly one
/// thing that matters — `MDLV0023` carries lit vertices (see `VERTEX_SIZE_LIT`)
/// and declares the format again just before the buffer. Its `MDLS0004`
/// skeleton and `MDLA0006` animation blocks are laid out identically to
/// `MDLS0001`/`MDLA0001`; what looked like differences were two fields this
/// parser had been reading as fixed one-byte skips and which are really
/// strings — a bone's name (`眼球` in one corpus model) and a bone's editor
/// metadata (a JSON blob in `MDLS0004`, empty in `MDLS0001`).
pub fn parse(bytes: &[u8]) -> Result<Puppet> {
    let mut cursor = Cursor::new(bytes);

    let mut magic = [0u8; 8];
    cursor.read_exact(&mut magic)?;
    if &magic[..4] != b"MDLV" {
        bail!("not a puppet model ({})", String::from_utf8_lossy(&magic));
    }
    read_cstring(&mut cursor)?; // model name, empty throughout the corpus
    cursor.read_u32::<LittleEndian>()?;
    cursor.read_u32::<LittleEndian>()?;
    cursor.read_u32::<LittleEndian>()?;
    read_cstring(&mut cursor)?; // material path, resolved via the model JSON instead

    // The vertex format comes next, behind a run of zero bytes whose length is
    // all that separates the container versions: none in `MDLV0013`, four in
    // `MDLV0016`, twenty-eight in `MDLV0021`/`0023`. Only the low half of the
    // word carries the attribute mask: one model writes it as `0x0000000f`
    // where the rest write `0x0180000f`.
    let layout = vertex_layout(magic, &mut cursor)?;
    let vertex_size = layout.stride;

    let vertex_bytes = cursor.read_u32::<LittleEndian>()? as usize;
    if !vertex_bytes.is_multiple_of(vertex_size) || vertex_bytes / vertex_size > MAX_VERTICES {
        bail!("implausible puppet vertex block ({vertex_bytes} bytes)");
    }
    let mut vertices = Vec::with_capacity(vertex_bytes / vertex_size);
    for _ in 0..vertex_bytes / vertex_size {
        let x = cursor.read_f32::<LittleEndian>()?;
        let y = cursor.read_f32::<LittleEndian>()?;
        cursor.read_f32::<LittleEndian>()?; // z, always 0 for these 2D puppets
        skip(&mut cursor, layout.position_pad)?;
        if layout.lit {
            skip(&mut cursor, LIT_VERTEX_PREFIX)?; // normal, tangent, handedness
        }
        // An unskinned vertex rides the first bone rigidly.
        let mut bones = [0i32; 4];
        let mut weights = [1.0, 0.0, 0.0, 0.0];
        if layout.skinned {
            for bone in &mut bones {
                *bone = cursor.read_i32::<LittleEndian>()?;
            }
            for weight in &mut weights {
                *weight = cursor.read_f32::<LittleEndian>()?;
            }
        }
        let u = cursor.read_f32::<LittleEndian>()?;
        let v = cursor.read_f32::<LittleEndian>()?;
        vertices.push(Vertex { x, y, u, v, bones, weights });
    }

    let index_bytes = cursor.read_u32::<LittleEndian>()? as usize;
    if !index_bytes.is_multiple_of(2) {
        bail!("odd puppet index block ({index_bytes} bytes)");
    }
    let mut triangles = Vec::with_capacity(index_bytes / 2);
    for _ in 0..index_bytes / 2 {
        let index = u32::from(cursor.read_u16::<LittleEndian>()?);
        if index as usize >= vertices.len() {
            bail!("puppet triangle index {index} out of range");
        }
        triangles.push(index);
    }

    // `MDLV0023` follows its index block with a per-bone trailer (sixteen bytes
    // each behind a ten-byte header) that `MDLV0013` does not have, so the
    // skeleton is found rather than assumed to come next — in the older
    // container the search matches at offset zero.
    let after_indices = usize::try_from(cursor.position()).unwrap_or(usize::MAX).min(bytes.len());
    let Some(at) = find(&bytes[after_indices..], b"MDLS") else {
        bail!("puppet model has no MDLS skeleton block");
    };
    cursor.seek(SeekFrom::Start((after_indices + at + 8) as u64))?;
    read_cstring(&mut cursor)?; // skeleton name, empty throughout the corpus
    cursor.read_u32::<LittleEndian>()?;
    let bone_count = cursor.read_u32::<LittleEndian>()? as usize;
    if bone_count == 0 || bone_count > MAX_BONES {
        bail!("implausible puppet bone count ({bone_count})");
    }
    let mut bones = Vec::with_capacity(bone_count);
    for _ in 0..bone_count {
        read_cstring(&mut cursor)?; // bone name, empty throughout the library: `Attachment` carries the names
        cursor.read_u32::<LittleEndian>()?;
        let parent = cursor.read_i32::<LittleEndian>()?;
        let matrix_bytes = cursor.read_u32::<LittleEndian>()? as usize;
        if matrix_bytes != BONE_MATRIX_SIZE {
            bail!("unexpected puppet bone matrix size ({matrix_bytes} bytes)");
        }
        let bind = read_matrix(&mut cursor)?;
        read_cstring(&mut cursor)?; // editor metadata: JSON in MDLS0004, empty in MDLS0001
        bones.push(Bone { parent, bind });
    }

    // An `MDLE` block, on 18 of the library's 116 puppets, is the editor's too: a second matrix per bone, which the
    // mesh is *not* bound with. Its vertices sit a median 33 units from `MDLS`'s bones and 639 from `MDLE`'s.
    //
    // `MDLS0004` follows its bones with an editor rig section — handle
    // positions, colours, a per-bone record we have no use for — so the
    // animation block is found by looking for it rather than by assuming it
    // comes next. In `MDLS0001` there is nothing in between and the search
    // matches at offset zero.
    let consumed = usize::try_from(cursor.position()).unwrap_or(usize::MAX).min(bytes.len());
    let animation_at = find(&bytes[consumed..], b"MDLA");
    let rig = &bytes[consumed..animation_at.map_or(bytes.len(), |at| consumed + at)];
    let attachments = match find(rig, b"MDAT") {
        Some(at) => {
            cursor.seek(SeekFrom::Start((consumed + at) as u64))?;
            parse_attachments(&mut cursor, bone_count)?
        }
        None => Vec::new(),
    };
    let animations = match animation_at {
        Some(at) => {
            cursor.seek(SeekFrom::Start((consumed + at) as u64))?;
            parse_animations(&mut cursor, bone_count)?
        }
        None => Vec::new(),
    };

    Ok(Puppet { vertices, triangles, bones, attachments, animations })
}

/// A 4x4 matrix of row vectors as a 2D affine: the first two rows are the images of x and y, the fourth the
/// translation.
fn read_matrix(cursor: &mut Cursor<&[u8]>) -> Result<Affine> {
    let mut matrix = [0f32; 16];
    cursor.read_f32_into::<LittleEndian>(&mut matrix)?;
    Ok(Affine { a: matrix[0], b: matrix[1], c: matrix[4], d: matrix[5], tx: matrix[12], ty: matrix[13] })
}

/// `MDAT0001`: an empty name, the block's end offset, a `u16` count, then per point a `u16` bone, its name
/// and a matrix — the layout lands exactly on the recorded end in all eight models that carry one.
fn parse_attachments(cursor: &mut Cursor<&[u8]>, bone_count: usize) -> Result<Vec<Attachment>> {
    skip(cursor, 8)?; // MDAT0001
    read_cstring(cursor)?;
    cursor.read_u32::<LittleEndian>()?; // end of the block
    let count = cursor.read_u16::<LittleEndian>()?;
    let mut attachments = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let bone = usize::from(cursor.read_u16::<LittleEndian>()?);
        let name = read_cstring(cursor)?;
        let offset = read_matrix(cursor)?;
        if bone < bone_count {
            attachments.push(Attachment { name, bone, offset });
        }
    }
    Ok(attachments)
}

/// How one vertex is laid out, from the container's format word.
struct VertexLayout {
    stride: usize,
    /// Normal, tangent and handedness sit between position and skin.
    lit: bool,
    /// Bone indices and weights are present.
    skinned: bool,
    /// Bytes after the position: one zero word in format 14.
    position_pad: i64,
}

/// Read the vertex format, which sits behind a version-dependent run of words:
/// none in `MDLV0013`, one in `0016`, seven from `0017` on (a flag word and a
/// bounding box), measured across 113 models in a real Workshop library. `MDLV0013` writes the word itself as zero and
/// means a skinned unlit vertex. The low half is the attribute mask (9 unlit,
/// 15 lit) and `0x0180` in the high half adds the skin; unskinned models are
/// in the corpus, and their block sizes divide by 20 and 48 exactly.
fn vertex_layout(magic: [u8; 8], cursor: &mut Cursor<&[u8]>) -> Result<VertexLayout> {
    let version: u32 = std::str::from_utf8(&magic[4..]).ok().and_then(|digits| digits.parse().ok()).unwrap_or(0);
    let prefix_words = match version {
        ..=13 => 0,
        14..=16 => 1,
        _ => 7,
    };
    skip(cursor, 4 * prefix_words)?;
    let format = cursor.read_u32::<LittleEndian>()?;
    if format == 0 && version <= 13 {
        return Ok(VertexLayout { stride: VERTEX_SIZE, lit: false, skinned: true, position_pad: 0 });
    }
    let skinned = format >> 16 & 0x0180 == 0x0180;
    // 14 is 15 with the low bit clear and a zero word after each position: 3490034653's 402108-byte block
    // divides by 84 exactly, and its first vertex reads as position, 0, normal (0 0 1), tangent (1 0 0), skin, uv.
    let (lit, base, position_pad) = match format & 0xffff {
        9 => (false, VERTEX_SIZE - SKIN_SIZE, 0),
        14 => (true, VERTEX_SIZE_LIT - SKIN_SIZE + 4, 4),
        15 => (true, VERTEX_SIZE_LIT - SKIN_SIZE, 0),
        other => bail!("unknown puppet vertex format ({other})"),
    };
    Ok(VertexLayout { stride: base + if skinned { SKIN_SIZE } else { 0 }, lit, skinned, position_pad })
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

/// How a clip record starts: an id, a zero word, its name, and a play mode WE knows.
const MODES: [&[u8]; 3] = [b"loop\0", b"mirror\0", b"single\0"];

/// Whether a clip record starts at `at`.
fn record_at(bytes: &[u8], at: u64) -> bool {
    let Some(rest) = usize::try_from(at).ok().and_then(|at| bytes.get(at + 8..)) else { return false };
    let Some(name_end) = rest.iter().position(|&byte| byte == 0) else { return false };
    std::str::from_utf8(&rest[..name_end]).is_ok() && MODES.iter().any(|mode| rest[name_end + 1..].starts_with(mode))
}

/// The start of the next clip record at or after `from`.
///
/// Between records `MDLA0006` usually leaves 35 bytes, but a clip can carry a block of its own there:
/// 3490034653's blink clip is followed by 101530 bytes before its breathing clip. The record is found by
/// its mode string instead, backing up over the name (which cannot hold a zero byte) and the two words.
fn next_record(bytes: &[u8], from: u64) -> Option<u64> {
    let from = usize::try_from(from).ok()?;
    let window = bytes.get(from..)?;
    let mut candidates: Vec<usize> = MODES
        .iter()
        .filter_map(|mode| window.windows(mode.len()).position(|w| w == *mode))
        .map(|at| from + at)
        .collect();
    candidates.sort_unstable();
    candidates.into_iter().find_map(|mode_at| {
        let name_end = mode_at.checked_sub(1)?;
        let name_start = bytes[from..name_end].iter().rposition(|&byte| byte == 0).map(|at| from + at + 1)?;
        let start = u64::try_from(name_start.checked_sub(8)?).ok()?;
        (name_start >= from + 8 && record_at(bytes, start)).then_some(start)
    })
}

fn parse_animations(cursor: &mut Cursor<&[u8]>, bone_count: usize) -> Result<Vec<Animation>> {
    // The two block versions lay a record out identically and differ only in
    // the run of bytes separating one record from the next: four in
    // `MDLA0001`, thirty-five in `MDLA0006`. Both are measured off the
    // multi-clip models — `jiemao` for the older, `人物`'s three clips for the
    // newer — and a single-clip model cannot distinguish them, since what
    // follows the last record is the end of the file either way.
    let mut magic = [0u8; 8];
    cursor.read_exact(&mut magic)?;
    let trailer: i64 = if &magic == b"MDLA0001" { 4 } else { 35 };
    read_cstring(cursor)?; // block name, empty throughout the corpus
    cursor.read_u32::<LittleEndian>()?;
    let animation_count = cursor.read_u32::<LittleEndian>()? as usize;
    if animation_count > MAX_ANIMATIONS {
        bail!("implausible puppet animation count ({animation_count})");
    }

    let mut animations = Vec::with_capacity(animation_count);
    let mut records = 0;
    for _ in 0..animation_count {
        let id = cursor.read_u32::<LittleEndian>()?;
        cursor.read_u32::<LittleEndian>()?;
        let name = read_cstring(cursor)?;
        let mode = read_cstring(cursor)?;
        let fps = cursor.read_f32::<LittleEndian>()?;
        cursor.read_u32::<LittleEndian>()?; // declared frame count; the tracks carry frame count + 1
        cursor.read_u32::<LittleEndian>()?;
        let track_count = cursor.read_u32::<LittleEndian>()? as usize;
        if track_count != bone_count {
            bail!("puppet animation has {track_count} tracks for {bone_count} bones");
        }

        // tracks[bone][frame]
        let mut tracks: Vec<Vec<Pose>> = Vec::with_capacity(track_count);
        let mut keyed = Vec::with_capacity(track_count);
        for _ in 0..track_count {
            keyed.push(cursor.read_u32::<LittleEndian>()? != 1);
            let track_bytes = cursor.read_u32::<LittleEndian>()? as usize;
            if !track_bytes.is_multiple_of(FRAME_SIZE) || track_bytes / FRAME_SIZE > MAX_FRAMES {
                bail!("implausible puppet track ({track_bytes} bytes)");
            }
            let mut poses = Vec::with_capacity(track_bytes / FRAME_SIZE);
            for _ in 0..track_bytes / FRAME_SIZE {
                let x = cursor.read_f32::<LittleEndian>()?;
                let y = cursor.read_f32::<LittleEndian>()?;
                skip(cursor, 4)?; // translation z
                let tilt_x = cursor.read_f32::<LittleEndian>()?;
                let tilt_y = cursor.read_f32::<LittleEndian>()?;
                let rotation = cursor.read_f32::<LittleEndian>()?; // euler z
                let scale_x = cursor.read_f32::<LittleEndian>()?;
                let scale_y = cursor.read_f32::<LittleEndian>()?;
                skip(cursor, 4)?; // scale z
                poses.push(Pose { x, y, rotation, scale_x, scale_y, tilt_x, tilt_y });
            }
            tracks.push(poses);
        }
        let from = cursor.position();
        skip(cursor, trailer)?;
        records += 1;
        if records < animation_count && !record_at(cursor.get_ref(), cursor.position()) {
            let next = next_record(cursor.get_ref(), from).context("puppet animation record not found")?;
            cursor.seek(SeekFrom::Start(next))?;
        }
        let end = if records < animation_count { cursor.position() } else { u64::try_from(cursor.get_ref().len()).unwrap_or(from) };
        let (alphas, events) = if &magic == b"MDLA0001" {
            (Vec::new(), Vec::new())
        } else {
            clip_extras(cursor.get_ref().get(from as usize..end as usize).unwrap_or_default(), bone_count)
        };

        let frame_count = tracks.iter().map(Vec::len).min().unwrap_or(0);
        if frame_count == 0 {
            continue;
        }
        let frames = (0..frame_count)
            .map(|frame| tracks.iter().map(|track| track[frame]).collect())
            .collect();

        animations.push(Animation {
            id,
            name,
            mode: match mode.as_str() {
                "mirror" => Mode::Mirror,
                "single" => Mode::Single,
                _ => Mode::Loop,
            },
            fps: if fps > 0.0 { fps } else { 30.0 },
            frames,
            keyed,
            alphas,
            events,
        });
    }
    Ok(animations)
}

/// What sits between a clip's tracks and the next record: a zero word, a byte saying whether per-bone opacity
/// follows (a word, a byte length and one float per frame for each bone), then further down the clip's events,
/// each a time in seconds and a JSON `{"frame":15,"name":"eyesClosed"}`.
///
/// Anything unexpected reads as absent: neither is worth losing the clip over.
fn clip_extras(block: &[u8], bone_count: usize) -> (Vec<Vec<f32>>, Vec<ClipEvent>) {
    let alphas = if block.get(4) == Some(&1) { bone_alphas(&block[5..], bone_count).unwrap_or_default() } else { Vec::new() };
    let mut events = Vec::new();
    let mut rest = block;
    while let Some(at) = find(rest, b"{\"") {
        let end = rest[at..].iter().position(|&byte| byte == 0).map_or(rest.len(), |end| at + end);
        events.extend(serde_json::from_slice::<ClipEvent>(&rest[at..end]).ok().filter(|event| !event.name.is_empty()));
        rest = &rest[end..];
    }
    (alphas, events)
}

fn bone_alphas(bytes: &[u8], bone_count: usize) -> Result<Vec<Vec<f32>>> {
    let mut cursor = Cursor::new(bytes);
    let mut alphas = Vec::with_capacity(bone_count);
    for _ in 0..bone_count {
        cursor.read_u32::<LittleEndian>()?;
        let size = cursor.read_u32::<LittleEndian>()? as usize;
        if !size.is_multiple_of(4) || size / 4 > MAX_FRAMES {
            bail!("implausible bone opacity track ({size} bytes)");
        }
        let mut track = vec![0.0; size / 4];
        cursor.read_f32_into::<LittleEndian>(&mut track)?;
        alphas.push(track);
    }
    Ok(alphas)
}

/// A 2D affine map: `(x, y) -> (a·x + c·y + tx, b·x + d·y + ty)`.
#[derive(Debug, Clone, Copy)]
pub struct Affine {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

pub const AFFINE_IDENTITY: Affine = Affine { a: 1.0, b: 0.0, c: 0.0, d: 1.0, tx: 0.0, ty: 0.0 };

/// `translate · rotate · scale`, the order Wallpaper Engine composes a bone's
/// local transform in.
fn affine_trs(pose: Pose) -> Affine {
    let (sin, cos) = pose.rotation.sin_cos();
    let (scale_x, scale_y) = (pose.scale_x * pose.tilt_y.cos(), pose.scale_y * pose.tilt_x.cos());
    Affine {
        a: cos * scale_x,
        b: sin * scale_x,
        c: -sin * scale_y,
        d: cos * scale_y,
        tx: pose.x,
        ty: pose.y,
    }
}

fn affine_mul(m: Affine, n: Affine) -> Affine {
    Affine {
        a: m.a * n.a + m.c * n.b,
        b: m.b * n.a + m.d * n.b,
        c: m.a * n.c + m.c * n.d,
        d: m.b * n.c + m.d * n.d,
        tx: m.a * n.tx + m.c * n.ty + m.tx,
        ty: m.b * n.tx + m.d * n.ty + m.ty,
    }
}

fn affine_inv(m: Affine) -> Affine {
    let determinant = m.a * m.d - m.b * m.c;
    if determinant.abs() < 1e-12 {
        return AFFINE_IDENTITY;
    }
    let inv = 1.0 / determinant;
    Affine {
        a: m.d * inv,
        b: -m.b * inv,
        c: -m.c * inv,
        d: m.a * inv,
        tx: (m.c * m.ty - m.d * m.tx) * inv,
        ty: (m.b * m.tx - m.a * m.ty) * inv,
    }
}

fn affine_apply(m: Affine, x: f32, y: f32) -> (f32, f32) {
    (m.a * x + m.c * y + m.tx, m.b * x + m.d * y + m.ty)
}

/// Each bone's `local` transform carried through its parents (`parent` is always earlier in the list, or `-1`
/// for a root).
fn accumulate(bones: &[Bone], local: impl Fn(usize) -> Affine) -> PerBone<Affine> {
    let mut world: PerBone<Affine> = smallvec::smallvec![AFFINE_IDENTITY; bones.len()];
    for (index, bone) in bones.iter().enumerate() {
        let local = local(index);
        world[index] = if bone.parent >= 0 && (bone.parent as usize) < index {
            affine_mul(world[bone.parent as usize], local)
        } else {
            local
        };
    }
    world
}

/// A clip's last frame. The tracks carry one more than it, closing the loop.
pub fn last_frame(animation: &Animation) -> f32 {
    animation.frames.len().saturating_sub(1) as f32
}

/// The frame `animation` shows `time` seconds in at `rate`, when no script plays it.
pub fn frame_at(animation: &Animation, time: f32, rate: f32) -> f32 {
    let span = last_frame(animation);
    if span <= 0.0 {
        return 0.0;
    }
    let position = time * animation.fps.max(0.01) * rate;
    match animation.mode {
        Mode::Loop => positive_rem(position, span),
        Mode::Mirror => {
            let cycle = positive_rem(position, span * 2.0);
            if cycle <= span { cycle } else { span * 2.0 - cycle }
        }
        Mode::Single => position.clamp(0.0, span),
    }
}

/// Bone `bone`'s pose at `frame`, linearly between the stored ones.
fn sample_pose(animation: &Animation, bone: usize, frame: f32) -> Pose {
    let position = frame.clamp(0.0, last_frame(animation));
    let lower = (position as usize).min(animation.frames.len().saturating_sub(1));
    let upper = (lower + 1).min(animation.frames.len().saturating_sub(1));
    let at = |frame: usize| animation.frames.get(frame).and_then(|poses| poses.get(bone)).copied().unwrap_or(POSE_REST);
    let (start, end, fraction) = (at(lower), at(upper), position - lower as f32);
    let mix = |start: f32, end: f32| start + (end - start) * fraction;
    Pose {
        x: mix(start.x, end.x),
        y: mix(start.y, end.y),
        rotation: mix(start.rotation, end.rotation),
        scale_x: mix(start.scale_x, end.scale_x),
        scale_y: mix(start.scale_y, end.scale_y),
        tilt_x: mix(start.tilt_x, end.tilt_x),
        tilt_y: mix(start.tilt_y, end.tilt_y),
    }
}

fn positive_rem(value: f32, divisor: f32) -> f32 {
    let remainder = value % divisor;
    if remainder >= 0.0 { remainder } else { remainder + divisor }
}

/// The clip with this id, falling back to the first.
pub fn clip(puppet: &Puppet, id: u32) -> Option<&Animation> {
    puppet.animations.iter().find(|animation| animation.id == id).or_else(|| puppet.animations.first())
}

/// A bone's bind matrix as the pose that makes it. Bind matrices carry no shear; a flip comes out as a
/// negative `scale_y`.
fn pose_of(bind: Affine) -> Pose {
    let scale_x = bind.a.hypot(bind.b);
    if scale_x < 1e-6 {
        return Pose { x: bind.tx, y: bind.ty, scale_x: 0.0, scale_y: bind.c.hypot(bind.d), rotation: (-bind.c).atan2(bind.d), ..POSE_REST };
    }
    let scale_y = (bind.a * bind.d - bind.b * bind.c) / scale_x;
    Pose { x: bind.tx, y: bind.ty, rotation: bind.b.atan2(bind.a), scale_x, scale_y, ..POSE_REST }
}

/// `pose` with its tilts folded into its scale, the only thing they do to a flat mesh, so two poses can blend.
fn flat(pose: Pose) -> Pose {
    Pose { scale_x: pose.scale_x * pose.tilt_y.cos(), scale_y: pose.scale_y * pose.tilt_x.cos(), tilt_x: 0.0, tilt_y: 0.0, ..pose }
}

/// Bone `bone`'s pose under every clip playing, in order over its bind pose: a clip pulls the pose towards
/// its own by `blend`, an additive one adds how far it stands from the bind pose, and neither
/// touches a bone the clip does not key.
///
/// From the bind pose, not from its own first frame: 3490034653's hand adds a clip that starts 150 units below the
/// bind, reaches it and holds. In WE the hand rises into its place; from the first frame it overshot by as much.
fn blended_pose(puppet: &Puppet, clips: &[(&Animation, ClipPose)], bone: usize) -> Pose {
    let rest = pose_of(puppet.bones[bone].bind);
    let mut pose = rest;
    for (animation, clip) in clips {
        if !animation.keyed.get(bone).copied().unwrap_or(true) {
            continue;
        }
        let sample = flat(sample_pose(animation, bone, clip.frame));
        if clip.additive {
            let grow = |scale: f32, sample: f32, rest: f32| {
                if rest.abs() > 1e-4 { scale * (1.0 + (sample / rest - 1.0) * clip.blend) } else { scale + (sample - rest) * clip.blend }
            };
            pose.x += (sample.x - rest.x) * clip.blend;
            pose.y += (sample.y - rest.y) * clip.blend;
            pose.rotation += (sample.rotation - rest.rotation) * clip.blend;
            pose.scale_x = grow(pose.scale_x, sample.scale_x, rest.scale_x);
            pose.scale_y = grow(pose.scale_y, sample.scale_y, rest.scale_y);
        } else if clip.blend >= 1.0 {
            pose = sample;
        } else {
            let mix = |from: f32, to: f32| from + (to - from) * clip.blend;
            // The short way round: a bind angle of -179 degrees is a clip's 181.
            let turn = positive_rem(sample.rotation - pose.rotation + std::f32::consts::PI, std::f32::consts::TAU) - std::f32::consts::PI;
            pose = Pose {
                x: mix(pose.x, sample.x),
                y: mix(pose.y, sample.y),
                rotation: pose.rotation + turn * clip.blend,
                scale_x: mix(pose.scale_x, sample.scale_x),
                scale_y: mix(pose.scale_y, sample.scale_y),
                ..POSE_REST
            };
        }
    }
    pose
}

/// The clips of `clips` the model has and that count for something, each with its frames.
fn playing<'p>(puppet: &'p Puppet, clips: &[ClipPose]) -> Vec<(&'p Animation, ClipPose)> {
    clips
        .iter()
        .filter(|pose| pose.blend != 0.0)
        .filter_map(|&pose| Some((clip(puppet, pose.id)?, pose)))
        .filter(|(animation, _)| !animation.frames.is_empty())
        .collect()
}

/// World transform per bone under `clips`.
fn posed_world(puppet: &Puppet, clips: &[ClipPose]) -> PerBone<Affine> {
    let playing = playing(puppet, clips);
    accumulate(&puppet.bones, |bone| if playing.is_empty() { puppet.bones[bone].bind } else { affine_trs(blended_pose(puppet, &playing, bone)) })
}

/// One skin transform per bone: maps a bind-pose vertex into its animated
/// position. Against the skeleton's own bind matrices, not clip frame 0: the two agree except where a piece
/// was moved after binding, and there frame 0 is where WE draws it.
pub fn skin_transforms(puppet: &Puppet, clips: &[ClipPose]) -> Vec<Affine> {
    let bind_world = accumulate(&puppet.bones, |index| puppet.bones[index].bind);
    posed_world(puppet, clips)
        .into_iter()
        .zip(bind_world)
        .map(|(animated, bind)| affine_mul(animated, affine_inv(bind)))
        .collect()
}

/// Each vertex's opacity under `clips`, or `None` when no clip playing carries any: its bones' own, by weight.
///
/// A bone's opacity is its own, not its parents': 3497488774's brow clip writes the fade into 23 of its 28
/// bones one by one.
pub fn vertex_alphas(puppet: &Puppet, clips: &[ClipPose]) -> Option<Vec<f32>> {
    let playing = playing(puppet, clips);
    if playing.iter().all(|(animation, _)| animation.alphas.is_empty()) {
        return None;
    }
    let bones: PerBone<f32> = (0..puppet.bones.len())
        .map(|bone| {
            playing.iter().fold(1.0, |alpha, (animation, clip)| {
                let Some(track) = animation.alphas.get(bone).filter(|track| !track.is_empty()) else { return alpha };
                let position = clip.frame.clamp(0.0, (track.len() - 1) as f32);
                let (lower, upper) = (position as usize, (position as usize + 1).min(track.len() - 1));
                let sample = track[lower] + (track[upper] - track[lower]) * (position - lower as f32);
                let blend = clip.blend.min(1.0);
                if clip.additive { alpha * (1.0 + (sample - 1.0) * blend) } else { alpha + (sample - alpha) * blend }
            })
        })
        .collect();
    let of = |vertex: &Vertex| {
        let (mut alpha, mut total) = (0.0, 0.0);
        for (&bone, &weight) in vertex.bones.iter().zip(&vertex.weights) {
            if let Some(bone) = usize::try_from(bone).ok().and_then(|bone| bones.get(bone)).filter(|_| weight > 1e-4) {
                alpha += bone * weight;
                total += weight;
            }
        }
        if total > 1e-4 { (alpha / total).clamp(0.0, 1.0) } else { 1.0 }
    };
    Some(puppet.vertices.iter().map(of).collect())
}

/// Where the attachment point `name` sits under `clips`, in model units from the layer's origin: its bone,
/// then its own offset.
pub fn attachment(puppet: &Puppet, name: &str, clips: &[ClipPose]) -> Option<Affine> {
    let attachment = puppet.attachments.iter().find(|attachment| attachment.name == name)?;
    Some(affine_mul(*posed_world(puppet, clips).get(attachment.bone)?, attachment.offset))
}

/// Deform every vertex by its weighted bone skins.
pub fn deform(puppet: &Puppet, skins: &[Affine]) -> Vec<(f32, f32)> {
    puppet
        .vertices
        .iter()
        .map(|vertex| {
            let (mut x, mut y, mut total) = (0.0, 0.0, 0.0);
            for slot in 0..4 {
                let weight = vertex.weights[slot];
                if weight <= 1e-4 {
                    continue;
                }
                let bone = vertex.bones[slot];
                if bone < 0 || bone as usize >= skins.len() {
                    continue;
                }
                let (px, py) = affine_apply(skins[bone as usize], vertex.x, vertex.y);
                x += px * weight;
                y += py * weight;
                total += weight;
            }
            if total > 1e-4 { (x / total, y / total) } else { (vertex.x, vertex.y) }
        })
        .collect()
}

/// Least-squares `value ≈ slope·coord + intercept` over paired samples.
fn linear_fit(coords: impl Iterator<Item = (f32, f32)> + Clone) -> (f32, f32) {
    let n = coords.clone().count() as f32;
    if n < 2.0 {
        return (0.0, 0.0);
    }
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (x, y) in coords {
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let denominator = n * sxx - sx * sx;
    if denominator.abs() < 1e-9 {
        return (0.0, sy / n);
    }
    let slope = (n * sxy - sx * sy) / denominator;
    let intercept = (sy - slope * sx) / n;
    (slope, intercept)
}

/// The mesh's own linear map from vertex space to UV space, `(u, v)` as
/// functions of `(x, y)`. Recovering it lets a deformed vertex be placed in
/// the layer's texture rectangle exactly the way a flat layer is, so a puppet
/// lands where the un-warped image would and the animation only perturbs it.
pub fn uv_fit(puppet: &Puppet) -> (f32, f32, f32, f32) {
    let (u_slope, u_intercept) = linear_fit(puppet.vertices.iter().map(|vertex| (vertex.x, vertex.u)));
    let (v_slope, v_intercept) = linear_fit(puppet.vertices.iter().map(|vertex| (vertex.y, vertex.v)));
    (u_slope, u_intercept, v_slope, v_intercept)
}

/// The map from a vertex's model position to its place in the layer's rest
/// rectangle, as fractions of it, `(u, v)` as functions of `(x, y)`.
///
/// Wallpaper Engine draws a puppet vertex at `origin + position · scale`, so the
/// model position over the layer's `size` is the placement, whatever the UVs say.
/// The two agree when the mesh is authored centred on its texture, as every
/// corpus puppet is; `scene_example6`'s girl is not (her mesh spans x 130..594
/// of a 1100-wide layer), and the UV fit drew her 1.19x too narrow and ~370 px
/// left of where WE puts her. With no `size` the UV fit is all there is.
pub fn rect_map(puppet: &Puppet, size: Option<(f32, f32)>) -> (f32, f32, f32, f32) {
    match size {
        Some((width, height)) if width > 0.0 && height > 0.0 => (1.0 / width, 0.5, -1.0 / height, 0.5),
        _ => uv_fit(puppet),
    }
}

/// Rasterize the deformed mesh into an `out_w × out_h` RGBA image, sampling
/// `texture` bilinearly through each triangle's UVs and compositing triangles
/// front-to-back with straight "over" alpha. `place` maps a deformed vertex
/// `(x, y)` to a pixel in the output.
pub fn rasterize(
    puppet: &Puppet,
    positions: &[(f32, f32)],
    alphas: Option<&[f32]>,
    texture: &RgbaImage,
    out_w: u32,
    out_h: u32,
    place: impl Fn(f32, f32) -> (f32, f32),
) -> RgbaImage {
    let mut output = RgbaImage::new(out_w, out_h);
    let (tw, th) = (texture.width(), texture.height());

    for triangle in 0..puppet.triangles.len() / 3 {
        let base = triangle * 3;
        let [i0, i1, i2] = [
            puppet.triangles[base] as usize,
            puppet.triangles[base + 1] as usize,
            puppet.triangles[base + 2] as usize,
        ];
        let (v0, v1, v2) = (puppet.vertices[i0], puppet.vertices[i1], puppet.vertices[i2]);
        let p0 = place(positions[i0].0, positions[i0].1);
        let p1 = place(positions[i1].0, positions[i1].1);
        let p2 = place(positions[i2].0, positions[i2].1);

        let area = (p1.0 - p0.0) * (p2.1 - p0.1) - (p2.0 - p0.0) * (p1.1 - p0.1);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_area = 1.0 / area;
        let alpha = alphas.map(|alphas| [alphas[i0], alphas[i1], alphas[i2]]);

        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as u32;
        let max_x = ((p0.0.max(p1.0).max(p2.0).ceil()) as i64).clamp(0, i64::from(out_w) - 1) as u32;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as u32;
        let max_y = ((p0.1.max(p1.1).max(p2.1).ceil()) as i64).clamp(0, i64::from(out_h) - 1) as u32;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let (sx, sy) = (px as f32 + 0.5, py as f32 + 0.5);
                let w0 = ((p1.0 - sx) * (p2.1 - sy) - (p2.0 - sx) * (p1.1 - sy)) * inv_area;
                let w1 = ((p2.0 - sx) * (p0.1 - sy) - (p0.0 - sx) * (p2.1 - sy)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                    continue;
                }
                let u = w0 * v0.u + w1 * v1.u + w2 * v2.u;
                let v = w0 * v0.v + w1 * v1.v + w2 * v2.v;
                let mut sample = sample_bilinear(texture, tw, th, u, v);
                if let Some([a0, a1, a2]) = alpha {
                    sample[3] *= (w0 * a0 + w1 * a1 + w2 * a2).clamp(0.0, 1.0);
                }
                blend_over(output.get_pixel_mut(px, py), sample);
            }
        }
    }
    output
}

fn sample_bilinear(texture: &RgbaImage, tw: u32, th: u32, u: f32, v: f32) -> [f32; 4] {
    let fx = u * tw as f32 - 0.5;
    let fy = v * th as f32 - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let (tx, ty) = (fx - x0, fy - y0);

    let at = |ix: f32, iy: f32| -> [f32; 4] {
        let cx = (ix as i64).clamp(0, i64::from(tw) - 1) as u32;
        let cy = (iy as i64).clamp(0, i64::from(th) - 1) as u32;
        texture.get_pixel(cx, cy).0.map(f32::from)
    };
    let p00 = at(x0, y0);
    let p10 = at(x0 + 1.0, y0);
    let p01 = at(x0, y0 + 1.0);
    let p11 = at(x0 + 1.0, y0 + 1.0);

    let mut out = [0.0; 4];
    for (channel, slot) in out.iter_mut().enumerate() {
        let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
        let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
        *slot = top * (1.0 - ty) + bottom * ty;
    }
    out
}

/// `src` over `dst`, both straight alpha, as is the result: its colour is not darkened where it stays see-through.
fn blend_over(dst: &mut Rgba<u8>, src: [f32; 4]) {
    let sa = src[3] / 255.0;
    if sa <= 0.0 {
        return;
    }
    let da = f32::from(dst.0[3]) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    let byte = |value: f32| value.round().clamp(0.0, 255.0) as u8;
    for (channel, slot) in dst.0[..3].iter_mut().enumerate() {
        *slot = byte((src[channel] * sa + f32::from(*slot) * da * (1.0 - sa)) / out_a);
    }
    dst.0[3] = byte(out_a * 255.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_translucent_texel_keeps_its_colour() {
        let mut pixel = Rgba([0, 0, 0, 0]);
        blend_over(&mut pixel, [255.0, 200.0, 100.0, 127.5]);
        assert_eq!(pixel, Rgba([255, 200, 100, 128]));
        blend_over(&mut pixel, [0.0, 0.0, 0.0, 255.0]);
        assert_eq!(pixel, Rgba([0, 0, 0, 255]));
    }

    /// A one-frame clip at rest, for a test to give its own frames.
    fn still(id: u32) -> Animation {
        Animation {
            id,
            name: String::new(),
            mode: Mode::Loop,
            fps: 30.0,
            frames: vec![vec![POSE_REST]],
            keyed: Vec::new(),
            alphas: Vec::new(),
            events: Vec::new(),
        }
    }

    fn at_frame(id: u32, frame: f32) -> ClipPose {
        ClipPose { id, frame, blend: 1.0, additive: false }
    }

    /// Two unparented bones a vertex each, at rest, under `animations`.
    fn bone(parent: i32, bind: Affine) -> Bone {
        Bone { parent, bind }
    }

    fn pair(animations: Vec<Animation>) -> Puppet {
        let vertex = |bone: i32| Vertex { x: 0.0, y: 0.0, u: 0.0, v: 0.0, bones: [bone, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0] };
        Puppet {
            vertices: vec![vertex(0), vertex(1)],
            triangles: vec![],
            attachments: vec![],
            bones: vec![bone(-1, AFFINE_IDENTITY), bone(-1, AFFINE_IDENTITY)],
            animations,
        }
    }

    fn at(x: f32) -> Pose {
        Pose { x, ..POSE_REST }
    }

    #[test]
    fn a_clip_leaves_the_bones_it_does_not_key_to_the_clips_beneath() {
        // 3497488774 stacks a body, a head and a leg clip, all at blend 1 and none additive.
        let body = Animation { frames: vec![vec![at(5.0), at(0.0)]], keyed: vec![true, false], ..still(1) };
        let head = Animation { frames: vec![vec![at(0.0), at(7.0)]], keyed: vec![false, true], ..still(2) };
        let puppet = pair(vec![body, head]);
        let placed = deform(&puppet, &skin_transforms(&puppet, &[at_frame(1, 0.0), at_frame(2, 0.0)]));
        assert_eq!(placed, vec![(5.0, 0.0), (7.0, 0.0)]);
    }

    #[test]
    fn an_additive_clip_adds_how_far_it_stands_from_the_bind_pose() {
        let base = Animation { frames: vec![vec![at(10.0), at(0.0)]], ..still(1) };
        // Like 3490034653's hand, it starts away from the bind (0) and ends near it: only the end counts.
        let sway = Animation { frames: vec![vec![at(100.0), at(100.0)], vec![at(4.0), at(0.0)]], ..still(2) };
        let puppet = pair(vec![base, sway]);
        let half = ClipPose { id: 2, frame: 1.0, blend: 0.5, additive: true };
        let placed = deform(&puppet, &skin_transforms(&puppet, &[at_frame(1, 0.0), half]));
        assert_eq!(placed, vec![(12.0, 0.0), (0.0, 0.0)]);
    }

    #[test]
    fn a_partly_blended_clip_pulls_the_pose_part_way() {
        let puppet = pair(vec![Animation { frames: vec![vec![at(8.0), at(0.0)]], ..still(1) }]);
        let placed = deform(&puppet, &skin_transforms(&puppet, &[ClipPose { blend: 0.25, ..at_frame(1, 0.0) }]));
        assert_eq!(placed[0], (2.0, 0.0));
    }

    #[test]
    fn a_single_clip_holds_its_last_frame_and_a_mirror_comes_back() {
        let frames = || vec![vec![POSE_REST]; 5];
        let clip = |mode| Animation { mode, fps: 1.0, frames: frames(), ..still(1) };
        for (mode, expected) in [(Mode::Loop, 1.0), (Mode::Mirror, 3.0), (Mode::Single, 4.0)] {
            assert!((frame_at(&clip(mode), 5.0, 1.0) - expected).abs() < 1e-5, "{mode:?}");
        }
    }

    #[test]
    fn a_clip_can_fade_a_bone() {
        let blink = Animation { frames: vec![vec![POSE_REST; 2]; 2], alphas: vec![vec![1.0, 0.0], vec![1.0, 1.0]], ..still(1) };
        let puppet = pair(vec![blink]);
        assert_eq!(vertex_alphas(&puppet, &[at_frame(1, 0.5)]), Some(vec![0.5, 1.0]));
        assert_eq!(vertex_alphas(&puppet, &[]), None);
    }

    #[test]
    fn a_clips_opacity_and_events_follow_its_tracks() {
        let mut block = vec![0, 0, 0, 0, 1];
        for track in [[1.0f32, 0.0], [1.0, 1.0]] {
            block.extend_from_slice(&[0, 0, 0, 0, 8, 0, 0, 0]);
            block.extend(track.iter().flat_map(|value: &f32| value.to_le_bytes()));
        }
        block.extend_from_slice(&[0; 26]);
        block.extend_from_slice(&1u32.to_le_bytes());
        block.extend_from_slice(&0.46875f32.to_le_bytes());
        block.extend_from_slice(b"{\"frame\":15,\"name\":\"eyesClosed\"}\0");
        let (alphas, events) = clip_extras(&block, 2);
        assert_eq!(alphas, vec![vec![1.0, 0.0], vec![1.0, 1.0]]);
        assert_eq!((events.len(), events[0].name.as_str()), (1, "eyesClosed"));
        assert!((events[0].frame - 15.0).abs() < 1e-6);
        assert!(clip_extras(&[0; 35], 2).0.is_empty(), "the common trailer carries neither");
    }

    #[test]
    fn the_next_clip_record_is_found_past_a_block_of_its_own() {
        let mut bytes = vec![7u8; 40];
        bytes.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 0]);
        let start = bytes.len() as u64;
        bytes.extend_from_slice(&0x08a3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice("呼吸\0loop\0".as_bytes());
        assert!(!record_at(&bytes, 0));
        assert!(record_at(&bytes, start));
        assert_eq!(next_record(&bytes, 0), Some(start));

        // An empty clip name backs up over the zero word just the same.
        let empty = [&[9u8; 12][..], &[3, 0, 0, 0, 0, 0, 0, 0, 0], b"single\0"].concat();
        assert_eq!(next_record(&empty, 0), Some(12));
    }

    /// The container up to and including the format word, for `version` with
    /// `prefix` words ahead of it.
    fn header(version: [u8; 8], prefix: usize, format: u32) -> Vec<u8> {
        let mut bytes = version.to_vec();
        bytes.push(0); // model name
        bytes.extend_from_slice(&[0; 12]);
        bytes.extend_from_slice(b"materials/a.json\0");
        bytes.extend(std::iter::repeat_n(0xAB, 4 * prefix)); // not zeros: 0021+ keep a bounding box here
        bytes.extend_from_slice(&format.to_le_bytes());
        bytes
    }

    fn layout_of(bytes: &[u8]) -> VertexLayout {
        let mut cursor = Cursor::new(bytes);
        let mut magic = [0u8; 8];
        cursor.read_exact(&mut magic).expect("magic");
        read_cstring(&mut cursor).expect("name");
        skip(&mut cursor, 12).expect("header words");
        read_cstring(&mut cursor).expect("material");
        vertex_layout(magic, &mut cursor).expect("a layout")
    }

    #[test]
    fn the_format_word_sits_behind_a_version_dependent_prefix() {
        assert_eq!(layout_of(&header(*b"MDLV0013", 0, 0)).stride, 52, "0013 writes zero and means skinned unlit");
        assert_eq!(layout_of(&header(*b"MDLV0016", 1, 0x0180_0009)).stride, 52);
        assert_eq!(layout_of(&header(*b"MDLV0019", 7, 0x0180_000f)).stride, 80);
        assert_eq!(layout_of(&header(*b"MDLV0023", 7, 0x0180_000f)).stride, 80);
    }

    #[test]
    fn a_format_without_the_skin_bit_has_no_bones_or_weights() {
        let unlit = layout_of(&header(*b"MDLV0016", 1, 0x9));
        assert_eq!((unlit.stride, unlit.skinned), (20, false), "position and uv only");
        let lit = layout_of(&header(*b"MDLV0021", 7, 0xf));
        assert_eq!((lit.stride, lit.lit, lit.skinned), (48, true, false));
    }

    #[test]
    fn affine_inverse_round_trips() {
        let m = affine_mul(
            affine_trs(Pose { x: 12.0, y: -4.0, rotation: 0.7, ..POSE_REST }),
            Affine { a: 1.3, b: 0.0, c: 0.0, d: 0.8, tx: 0.0, ty: 0.0 },
        );
        let round = affine_mul(m, affine_inv(m));
        assert!((round.a - 1.0).abs() < 1e-4 && round.b.abs() < 1e-4);
        assert!((round.d - 1.0).abs() < 1e-4 && round.c.abs() < 1e-4);
        assert!(round.tx.abs() < 1e-3 && round.ty.abs() < 1e-3);
    }

    #[test]
    fn bind_pose_is_identity_skinning() {
        // Two bones, one clip whose first frame is the bind pose: at t=0 every
        // skin transform must be identity.
        let root = Pose { x: 5.0, y: 2.0, rotation: 0.1, ..POSE_REST };
        let child = Pose { x: 3.0, y: 0.0, rotation: -0.2, ..POSE_REST };
        let puppet = Puppet {
            vertices: vec![],
            triangles: vec![],
            attachments: vec![],
            bones: vec![bone(-1, affine_trs(root)), bone(0, affine_trs(child))],
            animations: vec![Animation {
                frames: vec![
                    vec![root, child],
                    vec![
                        Pose { x: 9.0, y: 7.0, rotation: 0.4, scale_x: 0.5, scale_y: 0.2, ..POSE_REST },
                        Pose { x: 1.0, y: 5.0, rotation: 0.3, scale_x: 1.4, scale_y: 0.0, ..POSE_REST },
                    ],
                ],
                ..still(1)
            }],
        };
        for skin in skin_transforms(&puppet, &[at_frame(1, 0.0)]) {
            assert!((skin.a - 1.0).abs() < 1e-4 && (skin.d - 1.0).abs() < 1e-4);
            assert!(skin.b.abs() < 1e-4 && skin.c.abs() < 1e-4);
            assert!(skin.tx.abs() < 1e-3 && skin.ty.abs() < 1e-3);
        }
    }

    #[test]
    fn a_vertex_is_placed_by_its_model_position_not_its_uv() {
        // scene_example6's girl: a mesh off-centre on its texture, so the UV fit and the
        // layer's own frame disagree. WE draws at origin + position; the UVs only sample.
        let vertex = |x: f32, u: f32| Vertex { x, y: 0.0, u, v: 0.5, bones: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] };
        let puppet = Puppet {
            vertices: vec![vertex(130.0, 0.31), vertex(594.0, 0.67)],
            triangles: vec![],
            bones: vec![],
            attachments: vec![],
            animations: vec![],
        };
        let (u_slope, u_intercept, _, v_intercept) = rect_map(&puppet, Some((1100.0, 1350.0)));
        assert!((u_slope * 594.0 + u_intercept - (0.5 + 594.0 / 1100.0)).abs() < 1e-6);
        assert!((v_intercept - 0.5).abs() < 1e-6);
        // No size: the fit is all there is, and it reproduces the UVs.
        let (u_slope, u_intercept, _, _) = rect_map(&puppet, None);
        assert!((u_slope * 594.0 + u_intercept - 0.67).abs() < 1e-4);
    }

    #[test]
    fn a_piece_moved_after_binding_is_drawn_where_frame_zero_puts_it() {
        // 3340796436's girl is cut into pieces bound where they sit in the texture, then moved into place:
        // the bind matrix keeps the texture spot, clip frame 0 the placed one, and WE draws the latter.
        let puppet = Puppet {
            vertices: vec![Vertex { x: 10.0, y: 20.0, u: 0.0, v: 0.0, bones: [0, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0] }],
            triangles: vec![],
            attachments: vec![],
            bones: vec![bone(-1, affine_trs(Pose { x: 100.0, y: 0.0, ..POSE_REST }))],
            animations: vec![Animation { frames: vec![vec![Pose { x: 40.0, y: 5.0, ..POSE_REST }]], ..still(1) }],
        };
        let placed = deform(&puppet, &skin_transforms(&puppet, &[at_frame(1, 0.0)]));
        assert!((placed[0].0 + 50.0).abs() < 1e-3 && (placed[0].1 - 25.0).abs() < 1e-3, "got {:?}", placed[0]);
    }

    #[test]
    fn a_half_turn_about_x_is_a_vertical_flip() {
        let flipped = affine_trs(Pose { x: 2.0, y: 3.0, tilt_x: std::f32::consts::PI, ..POSE_REST });
        let (x, y) = affine_apply(flipped, 1.0, 1.0);
        assert!((x - 3.0).abs() < 1e-5 && (y - 2.0).abs() < 1e-5, "got {x}, {y}");
    }

    #[test]
    fn a_scale_only_clip_still_squashes_the_mesh() {
        // How an eye blinks: translation and rotation hold still and `scale_y`
        // collapses. Dropping the scale channel makes such a clip a no-op.
        let puppet = Puppet {
            vertices: vec![Vertex { x: 0.0, y: 10.0, u: 0.0, v: 0.0, bones: [0, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0] }],
            triangles: vec![],
            attachments: vec![],
            bones: vec![bone(-1, AFFINE_IDENTITY)],
            animations: vec![Animation { frames: vec![vec![POSE_REST], vec![Pose { scale_y: 0.0, ..POSE_REST }]], ..still(1) }],
        };
        let squashed = deform(&puppet, &skin_transforms(&puppet, &[at_frame(1, 0.5)]));
        assert!((squashed[0].1 - 5.0).abs() < 1e-3, "scale_y should halve y, got {}", squashed[0].1);
    }

    #[test]
    fn linear_fit_recovers_a_line() {
        let (slope, intercept) = linear_fit((0..10).map(|i| (i as f32, 3.0 * i as f32 - 7.0)));
        assert!((slope - 3.0).abs() < 1e-3);
        assert!((intercept + 7.0).abs() < 1e-3);
    }
}

