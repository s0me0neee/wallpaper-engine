//! Text layers.
//!
//! A scene object with a `text` field is a text layer: no model, no particle
//! preset, just a string, a font and a point size. `scene_example8` uses two —
//! a clock and the author's watermark — and `scene_example6` five.
//!
//! Two things about the format matter more than the drawing does.
//!
//! **The text is usually a script.** `text` arrives as
//! `{"script": …, "scriptproperties": …, "value": …}`, where the script is the
//! JavaScript that produces the live string and `value` is the design-time
//! preview the editor last saw — sometimes a real-looking string
//! (`"PM O8:24\nApr. 14 2025"`), sometimes a bare placeholder (`"<Date>"`). The
//! script runs once here for a still, and every frame in the live simulator
//! (`scripting`), which redraws the layer when its string changes. A placeholder is not drawn:
//! putting the literal text `<Date>` on the wallpaper is worse than leaving the
//! layer out, and the omission says so.
//!
//! **The font usually is not ours.** Only one font in the whole corpus ships
//! inside a package (`scene_example6`'s `Quicksand-Bold.otf`); the rest name
//! either a Wallpaper Engine asset (`fonts/Alcubierre.otf`) or a system font
//! (`systemfont_consolas`). So the search order is package, then an install if
//! one is pointed at, then the system's own fonts by family — and a text layer
//! whose font resolves nowhere is reported rather than silently substituted.

use super::model::{Object, Vec3};
use super::script;
use crate::pkg::Archive;
use ab_glyph::{Font, FontRef, FontVec, Glyph, GlyphId, PxScale, PxScaleFont, ScaleFont};
use image::{Rgba, RgbaImage};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

/// Which end of each line sits at the layer's origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

pub fn parse_align(name: &str) -> Align {
    match name {
        "left" => Align::Left,
        "right" => Align::Right,
        _ => Align::Center,
    }
}

/// Which end of the block of lines sits at the layer's origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VAlign {
    Top,
    Center,
    Bottom,
}

pub fn parse_valign(name: &str) -> VAlign {
    match name {
        "top" => VAlign::Top,
        "bottom" => VAlign::Bottom,
        _ => VAlign::Center,
    }
}

/// A text layer drawn: the raster, and its top-left in canvas pixels. The raster covers the layer's box and
/// any text running past it, since WE does not clip a string to the box.
pub struct Drawn {
    pub image: RgbaImage,
    pub left: i64,
    pub top: i64,
    /// The same at WE's effect resolution, for any layer with effects (`StaticImage::effect`).
    pub effect: Option<(RgbaImage, (f32, f32))>,
}

/// The em per point, in the layer's own units.
///
/// WE sizes glyphs from `pointsize`, not from the box (a silent 4K capture of 3326873240, plan.md §4.34): the
/// weekday there draws 3.5x wider than its box, and three of the wallpaper's own sliders change only
/// `pointsize`. All three layers measured scale with audio, so in silence each sits at its script's minimum
/// (0.9, 0.8, 0.9). At those scales the em per point is 4.13–4.20 (clock, `spincycle_3d`), 4.15–4.19 (date,
/// Quicksand) and 4.09–4.48 (weekday, Alcubierre), where a line height per point spreads 4.1–4.9. Read at
/// the published scales instead, line height looked like the constant (~3.9).
const EM_PER_POINT: f32 = 300.0 / 72.0;

/// Whether `value` is the editor's placeholder rather than real content.
///
/// Wallpaper Engine writes `<Date>`, `<Time and Date>` and the like when a
/// script has never run. Drawing those literally is worse than drawing nothing.
fn is_placeholder(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.starts_with('<') && trimmed.ends_with('>')
}

/// What this layer's own script says the text is right now, if it has one and
/// it runs.
///
/// `None` means there is nothing to prefer over the stored value — no script,
/// or a script this host cannot drive (several layers carry only event hooks
/// like `mediaPropertiesChange`, which need now-playing media we do not have).
/// Either way the caller falls back to the stored string, which is where this
/// stood before scripts ran at all.
fn live_text(object: &Object, stored: &str) -> Option<String> {
    let script = object.text_script.as_deref()?;
    script::run_text(script, object.text_script_properties.as_ref(), stored).ok()
}

/// Where a text layer lands on the canvas, in canvas pixels.
///
/// The text hangs from the layer's origin by its alignment: left-aligned text starts there, right-aligned text
/// ends there, and top and bottom do the same. Native WE puts 3749558337's day at x 1120.7 and the end of its
/// clock at 1395.7, where their origins compute to 1120 and 1395, with their `padding` of 32 nowhere. It is around the
/// text all the same: the layer's texture is the text plus its padding on every side, and the effects see that.
/// 3497488774's button, filled by an effect, reaches 32 units past its text and 32 below its origin. The published
/// `size` is only what the editor last measured.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    /// The layer's origin.
    pub anchor: (f32, f32),
    /// How many canvas pixels one of the layer's own units covers per axis.
    pub unit: (f32, f32),
    /// Mirrored about the origin (a negative scale).
    pub flip: (bool, bool),
    /// The roll the raster will be drawn at about its own centre, though the layer turns about its origin.
    pub roll: f32,
    /// For a layer drawn by way of a buffer (`model::text_buffered`), layer units per canvas pixel (`StaticImage::texel_scale`).
    pub texel_scale: Option<(f32, f32)>,
}

/// Render one text object at `frame`.
///
/// Returns `Err` with a reason the caller can surface as an omission.
pub fn render(archive: &mut Archive, assets: Option<&Path>, object: &Object, frame: &Frame) -> Result<Drawn, String> {
    let stored = object.text.as_deref().unwrap_or_default();
    let live = live_text(object, stored);
    let text = live.as_deref().unwrap_or(stored);
    // Nothing to say yet, but its own script may have something later: 3509243656 leaves seven such texts empty. In
    // angle brackets it is the editor's stand-in for the script's, or what a script-less layer really says.
    let scripted = object.text_script.is_some();
    let text = if scripted && is_placeholder(text) { "" } else { text };
    if text.trim().is_empty() && !scripted {
        return Err("it has no text".into());
    }
    Ok(draw(&style(archive, assets, object)?, text, frame))
}

/// What drawing a text object's string needs besides the string: resolved once, so a layer whose
/// script changes the string (a clock) redraws without the archive.
pub struct Style {
    font: FontVec,
    /// Which face of its file that is, for a collection.
    index: u32,
    color: Rgba<u8>,
    align: Align,
    valign: VAlign,
    pointsize: f32,
    /// Where lines wrap, in the layer's own units.
    max_width: Option<f32>,
    max_rows: Option<usize>,
    ellipsis: bool,
    /// Room around the text, in the layer's own units.
    padding: (f32, f32),
    /// Added after each letter and each line, in the layer's own units.
    spacing: (f32, f32),
    /// The colour of the letters' edges and how far out they reach, in the layer's own units.
    outline: Option<(Rgba<u8>, f32)>,
    /// What the text's box is filled with.
    background: Option<Rgba<u8>>,
}

pub fn style(archive: &mut Archive, assets: Option<&Path>, object: &Object) -> Result<Style, String> {
    let font_name = object.font.as_deref().unwrap_or_default();
    let (font, index) = load_font(archive, assets, font_name)
        .ok_or_else(|| format!("font {font_name:?} is not in the package and no system font matched"))?;
    let align = parse_align(object.horizontalalign.as_deref().unwrap_or("center"));
    let valign = parse_valign(object.verticalalign.as_deref().unwrap_or("center"));
    Ok(Style {
        font,
        index,
        color: tint(object.color, object.alpha),
        align,
        valign,
        pointsize: object.pointsize,
        max_width: Some(object.maxwidth).filter(|&width| object.limitwidth && width > 0.0),
        max_rows: Some(object.maxrows).filter(|&rows| object.limitrows && rows > 0),
        ellipsis: object.limituseellipsis,
        padding: object.padding.map_or((0.0, 0.0), |padding| (padding.x.max(0.0), padding.y.max(0.0))),
        spacing: object.spacing.map_or((0.0, 0.0), |spacing| (spacing.x, spacing.y)),
        outline: Some((tint(object.outlinecolor.unwrap_or(Vec3::splat(0.0)), object.alpha), object.outlinethickness))
            .filter(|(_, thickness)| object.outline && *thickness > 0.0),
        background: object.opaquebackground.then(|| tint(object.backgroundcolor.unwrap_or(Vec3::splat(0.0)), object.alpha)),
    })
}

impl Style {
    /// Hang the text from these edges from now on. Returns whether that is a change.
    pub fn realign(&mut self, (align, valign): &(String, String)) -> bool {
        let wanted = (parse_align(align), parse_valign(valign));
        let changed = wanted != (self.align, self.valign);
        (self.align, self.valign) = wanted;
        changed
    }
}

/// Whether `text` is something to draw rather than an editor placeholder.
pub fn drawable(text: &str) -> bool {
    !is_placeholder(text)
}

/// `text` as the lines to draw: wrapped at `style`'s width and cut to its rows.
fn layout(style: &Style, scaled: &Faces, text: &str) -> Vec<String> {
    let mut lines: Vec<String> = match style.max_width {
        Some(width) => text.split('\n').flat_map(|line| wrap(scaled, line, width)).collect(),
        None => text.split('\n').map(str::to_string).collect(),
    };
    if let Some(rows) = style.max_rows.filter(|&rows| rows < lines.len()) {
        lines.truncate(rows);
        if let Some(last) = lines.last_mut().filter(|_| style.ellipsis) {
            while style.max_width.is_some_and(|width| scaled.width(&format!("{last}...")) > width) && last.pop().is_some() {}
            last.push_str("...");
        }
    }
    lines
}

/// Break `line` so each piece fits `width`: at spaces, or beside an ideograph or kana, which no space separates.
/// A single word longer than that stays whole.
fn wrap(scaled: &Faces, line: &str, width: f32) -> Vec<String> {
    // CJK radicals onwards, full-width forms included.
    let ideographic = |character: char| character >= '\u{2E80}';
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut word = String::new();
    let mut characters = line.chars().peekable();
    while let Some(character) = characters.next() {
        word.push(character);
        let breaks = characters.peek().is_none_or(|&next| character == ' ' || ideographic(character) || ideographic(next));
        if !breaks {
            continue;
        }
        if !current.is_empty() && scaled.width(format!("{current}{word}").trim_end()) > width {
            lines.push(std::mem::take(&mut current).trim_end().to_string());
        }
        current.push_str(&word);
        word.clear();
    }
    lines.push(current);
    lines
}

/// `text` at `style`'s point size, hung from `frame`'s anchor, on a raster covering both the published box and
/// wherever the glyphs run past it.
pub fn draw(style: &Style, text: &str, frame: &Frame) -> Drawn {
    let scaled = Faces { spacing: style.spacing.0, ..Faces::new(&style.font, style.index, style.pointsize, frame.unit) };

    // Where something `width` across starts for its alignment to put it on the anchor.
    let start_x = |width: f32| {
        frame.anchor.0
            - match style.align {
                Align::Left => 0.0,
                Align::Center => width / 2.0,
                Align::Right => width,
            }
    };
    let lines: Vec<Vec<Placed>> = layout(style, &scaled, text).iter().map(|line| scaled.shape(line)).collect();
    let (ascent, line_height) = scaled.line();
    let pitch = line_height + style.spacing.1;
    #[expect(clippy::cast_precision_loss, reason = "a handful of lines")]
    let count = lines.len() as f32;
    // As recorded from WE with its boxes filled, in Noto Sans, Arial and Garet (plan.md §4.42).
    let top = match style.valign {
        VAlign::Top => 0.0,
        // Centred without the last line's descent: one line's baseline is half the ascent below the origin.
        VAlign::Center => (ascent / 2.0).floor() - ascent - (count - 1.0) * pitch / 2.0,
        VAlign::Bottom => style.spacing.1 - count * pitch - 1.0,
    };
    let (block_top, block) = (frame.anchor.1 + top * frame.unit.1, (count * pitch - style.spacing.1) * frame.unit.1);

    // Every glyph placed in canvas pixels, and the union of the padded text and their ink.
    let mut glyphs = Vec::new();
    let width = |line: &[Placed]| {
        let (start, end) = Faces::span(line);
        (end - start) * frame.unit.0
    };
    let widest = lines.iter().map(|line| width(line)).fold(0.0_f32, f32::max);
    let padding = (style.padding.0 * frame.unit.0, style.padding.1 * frame.unit.1);
    let (mut min_x, mut min_y) = (start_x(widest) - padding.0, block_top - padding.1);
    let (mut max_x, mut max_y) = (min_x + widest + 2.0 * padding.0, min_y + block + 2.0 * padding.1);
    let filled = [min_x, min_y, max_x, max_y];
    // A sharp corner reaches further than the edge is wide.
    let edge = style.outline.map_or(0.0, |(_, thickness)| 2.0 * thickness * frame.unit.0.max(frame.unit.1));
    for (index, line) in lines.iter().enumerate() {
        let start = start_x(width(line)) - Faces::span(line).0 * frame.unit.0;
        #[expect(clippy::cast_precision_loss, reason = "a handful of lines")]
        let baseline = block_top + (ascent + pitch * index as f32) * frame.unit.1;
        for glyph in line {
            let at = ab_glyph::point(start + glyph.x * frame.unit.0, baseline - glyph.up * frame.unit.1);
            let placed = glyph.id.with_scale_and_position(glyph.font.scale(), at);
            if let Some(outline) = glyph.font.outline_glyph(placed.clone()) {
                let bounds = outline.px_bounds();
                min_x = min_x.min(bounds.min.x - edge);
                min_y = min_y.min(bounds.min.y - edge);
                max_x = max_x.max(bounds.max.x + edge);
                max_y = max_y.max(bounds.max.y + edge);
                glyphs.push((glyph.font.font, placed));
            }
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "canvas coordinates, a few thousand pixels")]
    let (left, top, right, bottom) =
        (min_x.floor() as i64, min_y.floor() as i64, max_x.ceil() as i64, max_y.ceil() as i64);
    let width = u32::try_from(right - left).unwrap_or(0).max(1);
    let height = u32::try_from(bottom - top).unwrap_or(0).max(1);
    #[expect(clippy::cast_precision_loss, reason = "canvas coordinates, nowhere near 2^24")]
    let corner = (left as f32, top as f32);
    let sheet = |grown: (f32, f32), size| Sheet { corner, grown, size, filled, unit: (frame.unit.0 * grown.0, frame.unit.1 * grown.1) };
    let mut image = paint(&glyphs, style, &sheet((1.0, 1.0), (width, height)));
    // WE draws the glyphs at the layer's own size, runs its effects over that and shrinks the result: 3450697231's
    // lettering, drawn at 0.2 of it, came out of its warp a blur.
    let mut effect = frame.texel_scale.map(|own| {
        #[expect(clippy::cast_precision_loss, reason = "layer sides of at most a few thousand px")]
        let across = |size: (u32, u32)| (size.0 as f32, size.1 as f32);
        let shown = across((width, height));
        let (size, scale) = super::compose::effect_size(shown, own).unwrap_or(((width, height), own));
        let grown = (across(size).0 / shown.0, across(size).1 / shown.1);
        (paint(&glyphs, style, &sheet(grown, size)), scale)
    });

    // A mirrored layer mirrors about its origin, so text hanging to one side of it lands on the other.
    #[expect(clippy::cast_possible_truncation, reason = "canvas coordinates, a few thousand pixels")]
    let (twice_x, twice_y) = ((2.0 * frame.anchor.0).round() as i64, (2.0 * frame.anchor.1).round() as i64);
    let (mut left, mut top) = (left, top);
    for image in std::iter::once(&mut image).chain(effect.as_mut().map(|(image, _)| image)) {
        if frame.flip.0 {
            image::imageops::flip_horizontal_in_place(image);
        }
        if frame.flip.1 {
            image::imageops::flip_vertical_in_place(image);
        }
    }
    if frame.flip.0 {
        left = twice_x - right;
    }
    if frame.flip.1 {
        top = twice_y - bottom;
    }
    let (dx, dy) = roll_offset(frame, (left, top), (width, height));
    Drawn { image, left: left + dx, top: top + dy, effect }
}

/// A raster to paint text on: `size` pixels from `corner`, each canvas pixel `grown` of them. `filled` is the padded text's own
/// box, and `unit` the raster's pixels to a layer unit.
struct Sheet {
    corner: (f32, f32),
    grown: (f32, f32),
    size: (u32, u32),
    filled: [f32; 4],
    unit: (f32, f32),
}

/// `style`'s background, outlines and `glyphs`, placed in canvas pixels, on `sheet`.
fn paint(glyphs: &[(&FontVec, Glyph)], style: &Style, sheet: &Sheet) -> RgbaImage {
    // Clear, but of the text's colour, so that sampling between a glyph and nothing darkens no edge.
    let Rgba([red, green, blue, _]) = style.color;
    let mut image = RgbaImage::from_pixel(sheet.size.0, sheet.size.1, Rgba([red, green, blue, 0]));
    if let Some(color) = style.background {
        let [left, top, right, bottom] = sheet.filled;
        let covers = |at: u32, from: f32, to: f32, corner: f32, grown: f32| {
            #[expect(clippy::cast_precision_loss, reason = "raster coordinates, nowhere near 2^24")]
            let middle = (at as f32 + 0.5) / grown + corner;
            middle > from.floor() && middle < to.ceil()
        };
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            if covers(x, left, right, sheet.corner.0, sheet.grown.0) && covers(y, top, bottom, sheet.corner.1, sheet.grown.1) {
                *pixel = color;
            }
        }
    }
    for (font, glyph) in glyphs {
        let scale = PxScale { x: glyph.scale.x * sheet.grown.0, y: glyph.scale.y * sheet.grown.1 };
        let at = ab_glyph::point((glyph.position.x - sheet.corner.0) * sheet.grown.0, (glyph.position.y - sheet.corner.1) * sheet.grown.1);
        let Some(outline) = font.outline_glyph(glyph.id.with_scale_and_position(scale, at)) else { continue };
        if let Some((edge, thickness)) = style.outline {
            paint_edged(&mut image, font, outline.glyph(), (style.color, edge), (thickness, sheet.unit));
            continue;
        }
        let bounds = outline.px_bounds();
        #[expect(clippy::cast_possible_truncation, reason = "glyph bounds are whole pixels on the raster")]
        let origin = (bounds.min.x as i64, bounds.min.y as i64);
        outline.draw(|x, y, coverage| {
            let px = i32::try_from(origin.0 + i64::from(x)).unwrap_or(-1);
            let py = i32::try_from(origin.1 + i64::from(y)).unwrap_or(-1);
            blend_pixel(&mut image, px, py, style.color, coverage);
        });
    }
    image
}

/// Paint `glyph` grown by `thickness` layer units, its corners kept sharp as WE's distance fields keep them: in its `edge` colour, but
/// where the glyph itself is. The two are one layer of paint, so a translucent glyph shows no edge through it.
fn paint_edged(image: &mut RgbaImage, font: &FontVec, glyph: &Glyph, (fill, edge): (Rgba<u8>, Rgba<u8>), (thickness, unit): (f32, (f32, f32))) {
    let Some(shape) = font.outline(glyph.id) else { return };
    // In layer units about the glyph's origin, where the edge is as wide every way.
    let scale = (glyph.scale.x / font.height_unscaled() / unit.0, glyph.scale.y / font.height_unscaled() / unit.1);
    let at = |point: ab_glyph::Point| (point.x * scale.0, -point.y * scale.1);
    let mut path = tiny_skia::PathBuilder::new();
    let mut pen = None;
    for curve in &shape.curves {
        let (from, to) = match curve {
            ab_glyph::OutlineCurve::Line(from, to)
            | ab_glyph::OutlineCurve::Quad(from, _, to)
            | ab_glyph::OutlineCurve::Cubic(from, _, _, to) => (at(*from), at(*to)),
        };
        if pen != Some(from) {
            if pen.is_some() {
                path.close();
            }
            path.move_to(from.0, from.1);
        }
        match curve {
            ab_glyph::OutlineCurve::Line(..) => path.line_to(to.0, to.1),
            ab_glyph::OutlineCurve::Quad(_, by, _) => path.quad_to(at(*by).0, at(*by).1, to.0, to.1),
            ab_glyph::OutlineCurve::Cubic(_, by, then, _) => {
                path.cubic_to(at(*by).0, at(*by).1, at(*then).0, at(*then).1, to.0, to.1);
            }
        }
        pen = Some(to);
    }
    path.close();
    let pen = tiny_skia::Stroke { width: 2.0 * thickness, ..tiny_skia::Stroke::default() };
    let Some(path) = path.finish() else { return };
    let Some(around) = path.stroke(&pen, unit.0.max(unit.1)) else { return };
    let (Some(mut inside), Some(mut whole)) = (tiny_skia::Mask::new(image.width(), image.height()), tiny_skia::Mask::new(image.width(), image.height()))
    else {
        return;
    };
    let place = tiny_skia::Transform::from_scale(unit.0, unit.1).post_translate(glyph.position.x, glyph.position.y);
    inside.fill_path(&path, tiny_skia::FillRule::Winding, true, place);
    for path in [&path, &around] {
        whole.fill_path(path, tiny_skia::FillRule::Winding, true, place);
    }
    let width = image.width() as usize;
    for (row, (whole, inside)) in (0..).zip(whole.data().chunks_exact(width).zip(inside.data().chunks_exact(width))) {
        for (column, (&whole, &inside)) in (0..).zip(whole.iter().zip(inside)).filter(|(_, (whole, _))| **whole > 0) {
            let mix = |channel: usize| {
                let (fill, edge, inside) = (u16::from(fill.0[channel]), u16::from(edge.0[channel]), u16::from(inside));
                #[expect(clippy::cast_possible_truncation, reason = "between two bytes")]
                let mixed = ((fill * inside + edge * (255 - inside)) / 255) as u8;
                mixed
            };
            blend_pixel(image, column, row, Rgba([mix(0), mix(1), mix(2), fill.0[3]]), f32::from(whole) / 255.0);
        }
    }
}

/// How far to move a raster, drawn turned about its own centre, for it to have turned about the layer's origin.
fn roll_offset(frame: &Frame, (left, top): (i64, i64), (width, height): (u32, u32)) -> (i64, i64) {
    #[expect(clippy::cast_precision_loss, reason = "canvas coordinates, nowhere near 2^24")]
    let (x, y) = (left as f32 + width as f32 / 2.0 - frame.anchor.0, top as f32 + height as f32 / 2.0 - frame.anchor.1);
    let (sin, cos) = frame.roll.sin_cos();
    // Counter-clockwise on screen, in y-down pixels.
    #[expect(clippy::cast_possible_truncation, reason = "canvas coordinates, a few thousand pixels")]
    let moved = ((x * cos + y * sin - x).round() as i64, (y * cos - x * sin - y).round() as i64);
    moved
}

/// The layer's `color` with the object's alpha. Not times `brightness`, unlike an image layer: WE's
/// `font.frag` writes `g_Color4.rgb` and has no `g_Brightness` at all. 3483456356 sets its date to
/// (0.384, 0.596, 0.753) at brightness 5.5–6.2, which multiplied out clamps to white, and WE draws its glyphs at
/// (97, 152, 194), the colour itself.
fn tint(color: Vec3, alpha: f32) -> Rgba<u8> {
    let channel = |value: f32| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to 0.0..=1.0 before the cast"
        )]
        let scaled = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        scaled
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0.0..=1.0 before the cast"
    )]
    // Down to a whole step, as recorded: 0.7 draws as 178 of 255.
    let alpha = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
    Rgba([channel(color.x), channel(color.y), channel(color.z), alpha])
}

/// The layer's font at its size, and the system's for whatever it has no glyph for: 3490034653's font lacks one of the
/// five characters in its caption and 3497488774's all the Chinese ones, and WE draws every one of them.
struct Faces<'f> {
    main: PxScaleFont<&'f FontVec>,
    shaper: Option<rustybuzz::Face<'f>>,
    /// Layer units per em, which every face is drawn at.
    em: f32,
    /// Canvas pixels per layer unit, by axis.
    unit: (f32, f32),
    /// Layer units added after every glyph.
    spacing: f32,
}

/// A face at its size, and what shapes text in it; without that its glyphs just follow each other.
type Drawer<'f, 's> = (PxScaleFont<&'f FontVec>, Option<&'s rustybuzz::Face<'f>>);

/// One glyph of a line, in layer units along it.
struct Placed<'f> {
    font: PxScaleFont<&'f FontVec>,
    id: GlyphId,
    /// Where it goes: right of the line's first pen position and up from the baseline.
    x: f32,
    up: f32,
    /// How far right of the line's first pen position its ink ends; `None` for a space.
    ink: Option<f32>,
}

impl<'f> Faces<'f> {
    fn new(font: &'f FontVec, index: u32, pointsize: f32, unit: (f32, f32)) -> Self {
        let em = EM_PER_POINT * pointsize.max(0.0);
        let shaper = rustybuzz::Face::from_slice(font.font_data(), index);
        Faces { main: sized(font, em, unit), shaper, em, unit, spacing: 0.0 }
    }

    /// `line`'s glyphs as WE's `HarfBuzz` places them. Kerning comes from the font's `GPOS` table as well as its `kern`
    /// one: 26 of the library's 57 packaged fonts have the first, and without it 3497595750's "T U E S D A Y" ran 4 % wide.
    fn shape(&self, line: &str) -> Vec<Placed<'f>> {
        let mut placed = Vec::with_capacity(line.len());
        let mut pen = 0.0;
        for (run, face) in self.runs(line) {
            match face {
                Some(face) => self.place(run, (sized(face.font, self.em, self.unit), face.shaper.as_ref()), &mut pen, &mut placed),
                None => self.place(run, (self.main, self.shaper.as_ref()), &mut pen, &mut placed),
            }
        }
        placed
    }

    /// `line` cut where the face that draws it changes, with the system's where it is not the layer's own. A space stays
    /// with what is in front of it: 3497595750's after its bracket is the system face's.
    fn runs<'l>(&self, line: &'l str) -> Vec<(&'l str, Option<&'static Fallback>)> {
        let mut runs: Vec<(usize, Option<&'static Fallback>)> = Vec::new();
        for (at, character) in line.char_indices() {
            let joins = character.is_control() || character.is_whitespace() || matches!(character, '\u{200b}'..='\u{200f}' | '\u{fe00}'..='\u{fe0f}');
            let face = match runs.last() {
                Some(&(_, face)) if joins => face,
                _ if joins || self.main.glyph_id(character).0 != 0 => None,
                _ => fallback_font(character),
            };
            if runs.last().is_none_or(|&(_, last)| last.map(std::ptr::from_ref) != face.map(std::ptr::from_ref)) {
                runs.push((at, face));
            }
        }
        let ends = runs.iter().skip(1).map(|run| run.0).chain([line.len()]);
        runs.iter().zip(ends).map(|(&(start, face), end)| (&line[start..end], face)).collect()
    }

    /// Place one run's glyphs from `pen` on. Each moves it by whole units, its fraction dropped; `FreeType` hands widths
    /// out in 64ths, hence the rounding first.
    fn place<'a: 'f>(&self, run: &str, (font, shaper): Drawer<'a, '_>, pen: &mut f32, placed: &mut Vec<Placed<'f>>) {
        let units = |length: f32| length * self.em / font.font.units_per_em().unwrap_or(1000.0);
        let mut place = |id: GlyphId, [advance, right, up]: [f32; 3]| {
            let x = *pen + units(right);
            let ink = font.font.outline(id).map(|outline| x + units(outline.bounds.max.x).ceil());
            placed.push(Placed { font, id, x, up: units(up), ink });
            *pen += ((units(advance) * 64.0).round() / 64.0).floor() + self.spacing;
        };
        let Some(shaper) = shaper else {
            for id in run.chars().map(|character| font.glyph_id(character)) {
                place(id, [font.font.h_advance_unscaled(id), 0.0, 0.0]);
            }
            return;
        };
        let mut buffer = rustybuzz::UnicodeBuffer::new();
        buffer.push_str(run);
        buffer.guess_segment_properties();
        let glyphs = rustybuzz::shape(shaper, &[], buffer);
        for (info, at) in glyphs.glyph_infos().iter().zip(glyphs.glyph_positions()) {
            #[expect(clippy::cast_precision_loss, reason = "font units, a few thousand")]
            let at = [at.x_advance as f32, at.x_offset as f32, at.y_offset as f32];
            place(GlyphId(u16::try_from(info.glyph_id).unwrap_or(0)), at);
        }
    }

    /// How far a line's top is above its baseline and from one line to the next, in the whole units `FreeType` gives WE.
    fn line(&self) -> (f32, f32) {
        let font = self.main.font;
        let units = |length: f32| length * self.em / font.units_per_em().unwrap_or(1000.0);
        (units(font.ascent_unscaled()).ceil(), units(font.height_unscaled() + font.line_gap_unscaled()).round())
    }

    /// Where a line starts and ends as WE measures it: from the pen at its first glyph with any ink to the last one's ink,
    /// or a space's place past that. Spaces in front count for nothing, and nor does the room a last glyph keeps to its
    /// right, which for the full-width bracket that ends 3497595750's weekday is half an em.
    fn span(placed: &[Placed]) -> (f32, f32) {
        let start = placed.iter().find(|glyph| glyph.ink.is_some()).map_or(0.0, |glyph| glyph.x);
        (start, placed.iter().map(|glyph| glyph.ink.unwrap_or(glyph.x)).fold(start, f32::max))
    }

    fn width(&self, line: &str) -> f32 {
        let (start, end) = Self::span(&self.shape(line));
        end - start
    }
}

/// `font` at `em` layer units. `PxScale` is a line height (ascent − descent); the em is a fixed fraction of it in each font.
fn sized(font: &FontVec, em: f32, unit: (f32, f32)) -> PxScaleFont<&FontVec> {
    let line = em * font.units_per_em().map_or(1.0, |units| font.height_unscaled() / units);
    font.as_scaled(PxScale { x: (line * unit.0).max(1.0), y: (line * unit.1).max(1.0) })
}

/// One glyph pixel over whatever is there, both in straight alpha: over nothing or its own colour, which is most often, the colour
/// goes in whole and only the alpha accumulates (glyphs overlap in accented forms and tight kerning). Weighting the
/// colour by its coverage too darkened every edge, and 3689822347's 0.8 text from WE's 233 to 185.
fn blend_pixel(image: &mut RgbaImage, x: i32, y: i32, color: Rgba<u8>, coverage: f32) {
    let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y)) else {
        return;
    };
    if x >= image.width() || y >= image.height() {
        return;
    }
    let source = f32::from(color.0[3]) * coverage.clamp(0.0, 1.0);
    let behind = f32::from(image.get_pixel(x, y).0[3]);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "two alphas combined stay in 0..=255")]
    let alpha = (source + behind * (1.0 - source / 255.0)).round() as u8;
    if alpha == 0 {
        return;
    }
    // A glyph's share of the pixel: all of it, but over a background or an edge of another colour.
    let share = source / (source + behind * (1.0 - source / 255.0));
    let beneath = image.get_pixel(x, y).0;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "between two bytes")]
    let mix = |channel: usize| (f32::from(beneath[channel]) + (f32::from(color.0[channel]) - f32::from(beneath[channel])) * share).round() as u8;
    image.put_pixel(x, y, Rgba([mix(0), mix(1), mix(2), alpha]));
}

// ---------------------------------------------------------------------------
// Font resolution
// ---------------------------------------------------------------------------

fn load_font(archive: &mut Archive, assets: Option<&Path>, name: &str) -> Option<(FontVec, u32)> {
    if name.is_empty() {
        return system_font(&[]);
    }
    if let Some(short) = name.strip_prefix("systemfont_") {
        return system_font(windows_families(short));
    }
    if let Ok(bytes) = archive.read(name)
        && let Ok(font) = FontVec::try_from_vec(bytes)
    {
        return Some((font, 0));
    }
    if let Some(root) = assets
        && let Ok(bytes) = std::fs::read(root.join(name))
        && let Ok(font) = FontVec::try_from_vec(bytes)
    {
        return Some((font, 0));
    }
    // A Wallpaper Engine font we do not have: fall back on a system face of a
    // similar shape rather than dropping the layer entirely.
    system_font(family_hint(name).as_slice())
}

/// The families behind the eight `systemfont_` names, which WE opens by their files' names (`comic.ttf`, `micross.ttf`),
/// each with a free one of the same widths. By their short names none was found, and 3354366708's Calibri was in Arial.
fn windows_families(short: &str) -> &'static [&'static str] {
    match short {
        "arial" => &["Arial", "Liberation Sans"],
        "calibri" => &["Calibri", "Carlito"],
        "cambria" => &["Cambria", "Caladea"],
        "comicsans" => &["Comic Sans MS", "Comic Neue"],
        "consolas" => &["Consolas", "Inconsolata"],
        "sansserif" => &["Microsoft Sans Serif", "Liberation Sans"],
        "segoe" => &["Segoe UI", "Selawik"],
        "verdana" => &["Verdana", "DejaVu Sans"],
        _ => &[],
    }
}

/// The family a bundled font's filename suggests, for the system fallback.
fn family_hint(path: &str) -> Option<&str> {
    let stem = path.rsplit('/').next()?.split('.').next()?;
    (!stem.is_empty()).then_some(stem)
}

fn system_fonts() -> &'static fontdb::Database {
    static DB: OnceLock<fontdb::Database> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        db
    })
}

/// A system face that draws what a layer's own font cannot.
struct Fallback {
    font: &'static FontVec,
    shaper: Option<rustybuzz::Face<'static>>,
}

/// The system face to draw `character` with when a layer's own font cannot: a usual CJK or symbol face if it has it,
/// else the first upright regular one that does. Each face is loaded once and kept for the life of the process.
fn fallback_font(character: char) -> Option<&'static Fallback> {
    const USUAL: [&str; 7] =
        ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Yu Gothic", "Malgun Gothic", "Segoe UI Symbol", "Noto Sans"];
    static CHOSEN: Mutex<Option<HashMap<char, Option<&'static Fallback>>>> = Mutex::new(None);
    static LOADED: Mutex<Option<HashMap<fontdb::ID, &'static Fallback>>> = Mutex::new(None);
    if let Some(&font) = CHOSEN.lock().ok()?.get_or_insert_default().get(&character) {
        return font;
    }
    let db = system_fonts();
    let has = |id: fontdb::ID| {
        db.with_face_data(id, |data, index| {
            FontRef::try_from_slice_and_index(data, index).is_ok_and(|font| font.glyph_id(character).0 != 0)
        }) == Some(true)
    };
    let usual = USUAL.iter().filter_map(|name| {
        db.query(&fontdb::Query { families: &[fontdb::Family::Name(name)], ..fontdb::Query::default() })
    });
    let any = db
        .faces()
        .filter(|face| face.style == fontdb::Style::Normal && face.weight == fontdb::Weight::NORMAL)
        .map(|face| face.id);
    let font = usual.chain(any).find(|&id| has(id)).and_then(|id| {
        let mut loaded = LOADED.lock().ok()?;
        let loaded = loaded.get_or_insert_default();
        if let Some(&font) = loaded.get(&id) {
            return Some(font);
        }
        let font = db.with_face_data(id, |data, index| {
            let font: &'static FontVec = Box::leak(Box::new(FontVec::try_from_vec_and_index(data.to_vec(), index).ok()?));
            Some(Fallback { font, shaper: rustybuzz::Face::from_slice(font.font_data(), index) })
        })??;
        let font: &'static Fallback = Box::leak(Box::new(font));
        loaded.insert(id, font);
        Some(font)
    });
    CHOSEN.lock().ok()?.get_or_insert_default().insert(character, font);
    font
}

/// The face, and which one of its file it is: the first of these families there is, or else any.
fn system_font(names: &[&str]) -> Option<(FontVec, u32)> {
    let db = system_fonts();

    let mut families: Vec<fontdb::Family> = names.iter().map(|&name| fontdb::Family::Name(name)).collect();
    // Monospaced clocks are the common case; then anything at all.
    families.extend([fontdb::Family::SansSerif, fontdb::Family::Monospace, fontdb::Family::Serif]);

    let query = fontdb::Query { families: &families, ..fontdb::Query::default() };
    let id = db.query(&query)?;
    db.with_face_data(id, |data, index| Some((FontVec::try_from_vec_and_index(data.to_vec(), index).ok()?, index)))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholders_are_not_drawn() {
        // The editor writes these when a script has never run; drawing them
        // puts the literal text "<Date>" on the wallpaper.
        assert!(is_placeholder("<Date>"));
        assert!(is_placeholder("<Time and Date>"));
        // A real stored value is drawn, angle brackets and all if it has them.
        assert!(!is_placeholder("PM O8:24\nApr. 14 2025"));
        assert!(!is_placeholder("MADE BY HISTA"));
        assert!(!is_placeholder("12:34"));
    }

    #[cfg(windows)]
    #[test]
    fn each_system_font_is_its_own() {
        let widths = |short: &str| {
            let (font, _) = system_font(windows_families(short)).expect("a system face");
            "WMil".chars().map(|c| font.h_advance_unscaled(font.glyph_id(c)) / font.height_unscaled()).sum::<f32>()
        };
        let mut seen = ["arial", "calibri", "cambria", "comicsans", "consolas", "segoe", "verdana"].map(widths);
        seen.sort_by(f32::total_cmp);
        assert!(seen.windows(2).all(|two| two[1] - two[0] > 1e-4), "{seen:?}");
    }

    #[test]
    fn alignment_parses_with_centre_as_the_default() {
        assert_eq!(parse_align("left"), Align::Left);
        assert_eq!(parse_align("right"), Align::Right);
        assert_eq!(parse_align("center"), Align::Center);
        assert_eq!(parse_align("anything else"), Align::Center);
    }

    #[test]
    fn a_font_filename_suggests_a_family_for_the_fallback() {
        assert_eq!(family_hint("fonts/Alcubierre.otf"), Some("Alcubierre"));
        assert_eq!(family_hint("fonts/workshop/2981960200/Quicksand-Bold.otf"), Some("Quicksand-Bold"));
    }

    fn test_style(align: Align) -> Style {
        let (font, index) = system_font(&[]).expect("a system face");
        Style { font, index, color: Rgba([255; 4]), align, valign: VAlign::Center, pointsize: 32.0, max_width: None, max_rows: None, ellipsis: false, padding: (0.0, 0.0), spacing: (0.0, 0.0), outline: None, background: None }
    }

    fn frame(flip: (bool, bool)) -> Frame {
        Frame { anchor: (1000.0, 500.0), unit: (0.5, 0.5), flip, roll: 0.0, texel_scale: None }
    }

    #[test]
    fn padding_surrounds_the_text_without_moving_it() {
        let ends = |padding| {
            let style = Style { valign: VAlign::Bottom, padding, ..test_style(Align::Left) };
            let drawn = draw(&style, "close", &frame((false, false)));
            let (width, height) = drawn.image.dimensions();
            [drawn.left, drawn.top, drawn.left + i64::from(width), drawn.top + i64::from(height)]
        };
        let (bare, padded) = (ends((0.0, 0.0)), ends((32.0, 20.0)));
        // Half a pixel to a unit, and the text still ends at its origin.
        assert_eq!([bare[0], bare[3]], [1000, 500]);
        assert_eq!([padded[0] - bare[0], padded[1] - bare[1], padded[2] - bare[2], padded[3] - bare[3]], [-16, -10, 16, 10]);
    }

    /// Measured on a recording: every gap is wider by `spacing`, with none after the last letter, and lines lie further apart.
    #[test]
    fn spacing_goes_between_letters_and_lines() {
        let own = Frame { unit: (1.0, 1.0), ..frame((false, false)) };
        let size = |spacing, text: &str| {
            let (width, height) = draw(&Style { spacing, ..test_style(Align::Center) }, text, &own).image.dimensions();
            (i64::from(width), i64::from(height))
        };
        let (bare, wide) = (size((0.0, 0.0), "HOX\nH"), size((10.0, 10.0), "HOX\nH"));
        assert_eq!((wide.0 - bare.0, wide.1 - bare.1), (20, 10));
    }

    /// Measured on a recording: an edge reaches its thickness out from the letter, in its own colour, and a background fills the
    /// padded box.
    #[test]
    fn letters_have_edges_and_a_background() {
        let own = Frame { unit: (2.0, 2.0), ..frame((false, false)) };
        let (white, red, blue) = (Rgba([255; 4]), Rgba([255, 0, 0, 255]), Rgba([0, 0, 255, 255]));
        let runs = |style: &Style| {
            let image = draw(style, "I", &own).image;
            let row = image.height() / 2;
            let of = |wanted: Rgba<u8>| (0..image.width()).filter(|&x| *image.get_pixel(x, row) == wanted).count();
            (of(white), of(red), of(blue), image.width())
        };
        let bare = runs(&test_style(Align::Left));
        let edged = runs(&Style { outline: Some((red, 3.0)), padding: (10.0, 10.0), background: Some(blue), ..test_style(Align::Left) });
        // Six pixels to each side, of which one may be shared at either end of each.
        assert!(edged.0.abs_diff(bare.0) <= 1 && (8..=12).contains(&edged.1), "{bare:?} {edged:?}");
        assert!(edged.2 + 14 >= 40, "twenty pixels of padding to each side, less the edges: {edged:?}");
    }

    #[test]
    fn text_with_effects_is_also_drawn_at_its_own_size() {
        let own = Frame { texel_scale: Some((2.0, 2.0)), ..frame((false, false)) };
        let drawn = draw(&test_style(Align::Left), "close", &own);
        let (large, scale) = drawn.effect.expect("a copy twice the size a side");
        assert_eq!((large.dimensions(), scale), ((drawn.image.width() * 2, drawn.image.height() * 2), (1.0, 1.0)));
        // The same picture, four pixels to one.
        let light = |image: &RgbaImage| image.pixels().map(|pixel| f64::from(pixel.0[3])).sum::<f64>();
        assert!((light(&large) / light(&drawn.image) / 4.0 - 1.0).abs() < 0.03);
        let same = Frame { texel_scale: Some((1.0, 1.0)), ..frame((false, false)) };
        assert!(draw(&test_style(Align::Left), "close", &same).effect.is_some(), "whatever its size");
    }

    #[test]
    fn translucent_glyphs_keep_their_colour() {
        let mut image = RgbaImage::new(1, 1);
        blend_pixel(&mut image, 0, 0, Rgba([200, 100, 50, 204]), 0.5);
        assert_eq!(image.get_pixel(0, 0).0, [200, 100, 50, 102]);
        blend_pixel(&mut image, 0, 0, Rgba([200, 100, 50, 204]), 0.5);
        assert_eq!(image.get_pixel(0, 0).0, [200, 100, 50, 163]);
    }

    #[test]
    fn a_mirrored_layer_mirrors_about_its_origin() {
        let style = test_style(Align::Left);
        let plain = draw(&style, "WEDNESDAY", &frame((false, false)));
        let flipped = draw(&style, "WEDNESDAY", &frame((true, false)));
        let right = |drawn: &Drawn| drawn.left + i64::from(drawn.image.width());
        assert_eq!(plain.left, 1000, "left-aligned text starts at the origin");
        assert_eq!(right(&flipped), 1000, "and mirrored, ends there");
        assert_eq!(flipped.left - 1000, 1000 - right(&plain));
    }

    #[test]
    fn text_hangs_from_its_origin_by_its_alignment() {
        // 3749558337's day and clock sit at the two ends of one panel.
        let ends = |align, valign| {
            let drawn = draw(&Style { valign, ..test_style(align) }, "22:34", &frame((false, false)));
            let (width, height) = drawn.image.dimensions();
            (drawn.left, drawn.left + i64::from(width), drawn.top, drawn.top + i64::from(height))
        };
        let (left, _, top, _) = ends(Align::Left, VAlign::Top);
        assert_eq!((left, top), (1000, 500));
        let (_, right, _, bottom) = ends(Align::Right, VAlign::Bottom);
        assert_eq!((right, bottom), (1000, 500));
    }

    #[test]
    fn rolled_text_turns_about_its_origin() {
        // A quarter turn counter-clockwise takes text that ran right of the origin to run up from it.
        let frame = Frame { roll: std::f32::consts::FRAC_PI_2, ..frame((false, false)) };
        assert_eq!(roll_offset(&frame, (1000, 490), (100, 20)), (-50, -50));
    }

    #[test]
    fn a_glyph_moves_the_pen_by_whole_units() {
        let (font, index) = system_font(&[]).expect("a system face");
        let glyphs = Faces::new(&font, index, 12.0, (0.5, 0.5)).shape("response");
        assert_eq!(glyphs.len(), 8);
        for pair in glyphs.windows(2) {
            let (moved, exact) = (pair[1].x - pair[0].x, pair[0].font.h_advance(pair[0].id) / 0.5);
            assert!(moved.fract().abs() < 1e-4 && (moved - exact).abs() < 2.0, "{moved} for {exact}");
        }
    }

    /// WE's own boxes: "   HH" was as wide as "HH", and "HH   " wider by two spaces and the room the last letter keeps.
    #[test]
    fn a_line_is_measured_from_its_first_ink_to_its_last() {
        let (font, index) = system_font(&[]).expect("a system face");
        let scaled = Faces::new(&font, index, 12.0, (1.0, 1.0));
        assert!((scaled.width("   HH") - scaled.width("HH")).abs() < 1e-3);
        assert!(scaled.width("HH   ") > scaled.width("HH") + 10.0);
        let pens = scaled.shape("HH");
        assert!(scaled.width("HH") < 2.0 * pens[1].x);
    }

    #[test]
    fn a_limited_width_wraps_and_limited_rows_cut() {
        // 3497488774's notice: an 80-unit-tall box holding what was drawn as one line past the panel's edge.
        let mut style = test_style(Align::Left);
        let (font, index) = system_font(&[]).expect("a system face");
        let scaled = Faces::new(&font, index, 12.0, (1.0, 1.0));
        let limited = |max_width| Style { max_width, ..test_style(Align::Left) };
        let width = scaled.width("one two");
        assert_eq!(layout(&limited(Some(width)), &scaled, "one two three\nfour"), ["one two", "three", "four"]);
        assert_eq!(layout(&style, &scaled, "one two three"), ["one two three"]);
        assert_eq!(layout(&limited(Some(1.0)), &scaled, "unbreakable"), ["unbreakable"]);
        // Every ideograph may end a line.
        assert_eq!(layout(&limited(Some(1.0)), &scaled, "\u{91cd}\u{8981}"), ["\u{91cd}", "\u{8981}"]);
        style.max_rows = Some(1);
        style.ellipsis = true;
        assert_eq!(layout(&style, &scaled, "Artist\nTHIS LAYER"), ["Artist..."]);
    }

    #[test]
    fn a_system_face_is_always_available_to_fall_back_on() {
        // Every desktop has *something*; without this the fallback is a cliff.
        assert!(system_font(&[]).is_some());
    }
}
