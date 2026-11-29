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

use super::model::Object;
use super::script;
use crate::pkg::Archive;
use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use image::{Rgba, RgbaImage};
use std::path::Path;
use std::sync::OnceLock;

/// Horizontal placement of each line within the layer's box.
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

/// Vertical placement of the block of lines within the layer's box.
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
}

/// The em per point, in the layer's own units.
///
/// WE sizes glyphs from `pointsize`, not from the box (a silent 4K capture of 3326873240, plan.md §4.34): the
/// weekday there draws 3.5x wider than its box, and three of the wallpaper's own sliders change only
/// `pointsize`. All three layers measured scale with audio, so in silence each sits at its script's minimum
/// (0.9, 0.8, 0.9). At those scales the em per point is 4.13–4.20 (clock, `spincycle_3d`), 4.15–4.19 (date,
/// Quicksand) and 4.09–4.48 (weekday, Alcubierre), where a line height per point spreads 4.1–4.9. Read at
/// the published scales instead, line height looked like the constant (~3.9).
const EM_PER_POINT: f32 = 4.17;

/// Whether `value` is the editor's placeholder rather than real content.
///
/// Wallpaper Engine writes `<Date>`, `<Time and Date>` and the like when a
/// script has never run. Drawing those literally is worse than drawing nothing.
fn is_placeholder(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.is_empty() || (trimmed.starts_with('<') && trimmed.ends_with('>'))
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

/// Where a text layer's box lands on the canvas, in canvas pixels, and how many canvas pixels one of the
/// layer's own units covers per axis. `flip` mirrors the layer about the box's centre (a negative scale).
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub height: f32,
    pub unit: (f32, f32),
    pub flip: (bool, bool),
}

/// Render one text object at `frame`.
///
/// Returns `Err` with a reason the caller can surface as an omission.
pub fn render(archive: &mut Archive, assets: Option<&Path>, object: &Object, frame: &Frame) -> Result<Drawn, String> {
    let stored = object.text.as_deref().unwrap_or_default();
    let live = live_text(object, stored);
    let text = live.as_deref().unwrap_or(stored);
    if is_placeholder(text) {
        return Err(match live {
            Some(_) => "the layer's script produced no text".into(),
            None => "text is a script we could not run, and its stored value is a placeholder".into(),
        });
    }
    Ok(draw(&style(archive, assets, object)?, text, frame))
}

/// What drawing a text object's string needs besides the string: resolved once, so a layer whose
/// script changes the string (a clock) redraws without the archive.
pub struct Style {
    font: FontVec,
    color: Rgba<u8>,
    align: Align,
    valign: VAlign,
    pointsize: f32,
    /// Inset from the box per side, in the layer's own units.
    padding: (f32, f32),
}

pub fn style(archive: &mut Archive, assets: Option<&Path>, object: &Object) -> Result<Style, String> {
    let font_name = object.font.as_deref().unwrap_or_default();
    let font = load_font(archive, assets, font_name)
        .ok_or_else(|| format!("font {font_name:?} is not in the package and no system font matched"))?;
    let align = parse_align(object.horizontalalign.as_deref().unwrap_or("center"));
    let valign = parse_valign(object.verticalalign.as_deref().unwrap_or("center"));
    let padding = object.padding.map_or((0.0, 0.0), |padding| (padding.x.max(0.0), padding.y.max(0.0)));
    Ok(Style { font, color: tint(object), align, valign, pointsize: object.pointsize, padding })
}

/// Whether `text` is something to draw rather than an editor placeholder.
pub fn drawable(text: &str) -> bool {
    !is_placeholder(text)
}

/// `text` at `style`'s point size, aligned in `frame`'s box less its padding, on a raster covering both the
/// box and wherever the glyphs run past it.
pub fn draw(style: &Style, text: &str, frame: &Frame) -> Drawn {
    // `PxScale` is a line height (ascent − descent); the em is a fixed fraction of it in each font.
    let line_per_em = style.font.units_per_em().map_or(1.0, |units| style.font.height_unscaled() / units);
    let per_line = EM_PER_POINT * style.pointsize.max(0.0) * line_per_em;
    let scale = PxScale { x: (per_line * frame.unit.0).max(1.0), y: (per_line * frame.unit.1).max(1.0) };
    let scaled = style.font.as_scaled(scale);
    let line_height = scaled.height() + scaled.line_gap();

    let (inset_x, inset_y) = (style.padding.0 * frame.unit.0, style.padding.1 * frame.unit.1);
    let inner_left = frame.left + inset_x.min(frame.width / 2.0);
    let inner_top = frame.top + inset_y.min(frame.height / 2.0);
    let inner_width = (frame.width - 2.0 * inset_x).max(0.0);
    let inner_height = (frame.height - 2.0 * inset_y).max(0.0);

    let lines: Vec<&str> = text.split('\n').collect();
    #[expect(clippy::cast_precision_loss, reason = "a handful of lines")]
    let block = scaled.height() + line_height * lines.len().saturating_sub(1) as f32;
    let block_top = inner_top
        + match style.valign {
            VAlign::Top => 0.0,
            VAlign::Center => (inner_height - block) / 2.0,
            VAlign::Bottom => inner_height - block,
        };

    // Every glyph placed in canvas pixels, and the union of the box and their ink.
    let mut glyphs = Vec::new();
    let (mut min_x, mut min_y) = (frame.left, frame.top);
    let (mut max_x, mut max_y) = (frame.left + frame.width, frame.top + frame.height);
    for (index, line) in lines.iter().enumerate() {
        let advance = line_advance(&scaled, line);
        let mut pen = inner_left
            + match style.align {
                Align::Left => 0.0,
                Align::Center => (inner_width - advance) / 2.0,
                Align::Right => inner_width - advance,
            };
        #[expect(clippy::cast_precision_loss, reason = "a handful of lines")]
        let baseline = block_top + scaled.ascent() + line_height * index as f32;
        let mut previous = None;
        for character in line.chars() {
            let id = scaled.glyph_id(character);
            if let Some(last) = previous {
                pen += scaled.kern(last, id);
            }
            let glyph = id.with_scale_and_position(scale, ab_glyph::point(pen, baseline));
            if let Some(outline) = scaled.outline_glyph(glyph) {
                let bounds = outline.px_bounds();
                min_x = min_x.min(bounds.min.x);
                min_y = min_y.min(bounds.min.y);
                max_x = max_x.max(bounds.max.x);
                max_y = max_y.max(bounds.max.y);
                glyphs.push(outline);
            }
            pen += scaled.h_advance(id);
            previous = Some(id);
        }
    }

    #[expect(clippy::cast_possible_truncation, reason = "canvas coordinates, a few thousand pixels")]
    let (left, top, right, bottom) =
        (min_x.floor() as i64, min_y.floor() as i64, max_x.ceil() as i64, max_y.ceil() as i64);
    let width = u32::try_from(right - left).unwrap_or(0).max(1);
    let height = u32::try_from(bottom - top).unwrap_or(0).max(1);
    let mut image = RgbaImage::new(width, height);
    for outline in &glyphs {
        let bounds = outline.px_bounds();
        #[expect(clippy::cast_possible_truncation, reason = "glyph bounds are whole pixels on the canvas")]
        let (origin_x, origin_y) = (bounds.min.x as i64 - left, bounds.min.y as i64 - top);
        outline.draw(|x, y, coverage| {
            let px = i32::try_from(origin_x + i64::from(x)).unwrap_or(-1);
            let py = i32::try_from(origin_y + i64::from(y)).unwrap_or(-1);
            blend_pixel(&mut image, px, py, style.color, coverage);
        });
    }

    // A mirrored layer mirrors about its box's centre, so text running past one side lands past the other.
    #[expect(clippy::cast_possible_truncation, reason = "canvas coordinates, a few thousand pixels")]
    let (box_x, box_y) = ((2.0 * frame.left + frame.width).round() as i64, (2.0 * frame.top + frame.height).round() as i64);
    let (mut left, mut top) = (left, top);
    if frame.flip.0 {
        image::imageops::flip_horizontal_in_place(&mut image);
        left = box_x - right;
    }
    if frame.flip.1 {
        image::imageops::flip_vertical_in_place(&mut image);
        top = box_y - bottom;
    }
    Drawn { image, left, top }
}

/// The layer's `color` with the object's alpha. Not times `brightness`, unlike an image layer: WE's
/// `font.frag` writes `g_Color4.rgb` and has no `g_Brightness` at all. 3483456356 sets its date to
/// (0.384, 0.596, 0.753) at brightness 5.5–6.2, which multiplied out clamps to white, and WE draws its glyphs at
/// (97, 152, 194), the colour itself.
fn tint(object: &Object) -> Rgba<u8> {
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
    let alpha = (object.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    Rgba([channel(object.color.x), channel(object.color.y), channel(object.color.z), alpha])
}

fn line_advance<F: Font>(scaled: &impl ScaleFont<F>, line: &str) -> f32 {
    let mut total = 0.0;
    let mut previous = None;
    for character in line.chars() {
        let id = scaled.glyph_id(character);
        if let Some(last) = previous {
            total += scaled.kern(last, id);
        }
        total += scaled.h_advance(id);
        previous = Some(id);
    }
    total
}

fn blend_pixel(image: &mut RgbaImage, x: i32, y: i32, color: Rgba<u8>, coverage: f32) {
    let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y)) else {
        return;
    };
    if x >= image.width() || y >= image.height() {
        return;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "coverage is 0.0..=1.0 and alpha is a u8"
    )]
    let alpha = (f32::from(color.0[3]) * coverage.clamp(0.0, 1.0)).round() as u8;
    if alpha == 0 {
        return;
    }
    let existing = image.get_pixel(x, y).0;
    // Straight-alpha "over"; glyphs in one line rarely overlap, but accented
    // forms and tight kerning do.
    let mix = |src: u8, dst: u8| -> u8 {
        let a = f32::from(alpha) / 255.0;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a convex combination of two u8s"
        )]
        let out = (f32::from(src) * a + f32::from(dst) * (1.0 - a)).round() as u8;
        out
    };
    image.put_pixel(
        x,
        y,
        Rgba([
            mix(color.0[0], existing[0]),
            mix(color.0[1], existing[1]),
            mix(color.0[2], existing[2]),
            alpha.max(existing[3]),
        ]),
    );
}

// ---------------------------------------------------------------------------
// Font resolution
// ---------------------------------------------------------------------------

fn load_font(archive: &mut Archive, assets: Option<&Path>, name: &str) -> Option<FontVec> {
    if name.is_empty() {
        return system_font(None);
    }
    // `systemfont_arial` names a family, not a file.
    if let Some(family) = name.strip_prefix("systemfont_") {
        return system_font(Some(family));
    }
    if let Ok(bytes) = archive.read(name)
        && let Ok(font) = FontVec::try_from_vec(bytes)
    {
        return Some(font);
    }
    if let Some(root) = assets
        && let Ok(bytes) = std::fs::read(root.join(name))
        && let Ok(font) = FontVec::try_from_vec(bytes)
    {
        return Some(font);
    }
    // A Wallpaper Engine font we do not have: fall back on a system face of a
    // similar shape rather than dropping the layer entirely.
    system_font(family_hint(name))
}

/// The family a bundled font's filename suggests, for the system fallback.
fn family_hint(path: &str) -> Option<&str> {
    let stem = path.rsplit('/').next()?.split('.').next()?;
    (!stem.is_empty()).then_some(stem)
}

fn system_font(family: Option<&str>) -> Option<FontVec> {
    static DB: OnceLock<fontdb::Database> = OnceLock::new();
    let db = DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        db
    });

    let mut families: Vec<fontdb::Family> = Vec::new();
    if let Some(name) = family {
        families.push(fontdb::Family::Name(name));
    }
    // Monospaced clocks are the common case; then anything at all.
    families.extend([fontdb::Family::SansSerif, fontdb::Family::Monospace, fontdb::Family::Serif]);

    let query = fontdb::Query { families: &families, ..fontdb::Query::default() };
    let id = db.query(&query)?;
    db.with_face_data(id, |data, _| FontVec::try_from_vec(data.to_vec()).ok())?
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
        assert!(is_placeholder("   "));
        // A real stored value is drawn, angle brackets and all if it has them.
        assert!(!is_placeholder("PM O8:24\nApr. 14 2025"));
        assert!(!is_placeholder("MADE BY HISTA"));
        assert!(!is_placeholder("12:34"));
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
        let font = system_font(None).expect("a system face");
        Style { font, color: Rgba([255; 4]), align, valign: VAlign::Center, pointsize: 32.0, padding: (0.0, 0.0) }
    }

    fn frame(width: f32, height: f32, flip: (bool, bool)) -> Frame {
        Frame { left: 100.0, top: 50.0, width, height, unit: (0.5, 0.5), flip }
    }

    #[test]
    fn glyphs_follow_pointsize_not_the_box() {
        // 3326873240's weekday draws 3.5x wider than its box; the box only aligns it.
        let style = test_style(Align::Center);
        let small = draw(&style, "SATURDAY", &frame(20.0, 10.0, (false, false)));
        let large = draw(&style, "SATURDAY", &frame(2000.0, 1000.0, (false, false)));
        assert!(small.image.width() > 20 && small.image.height() > 10);
        assert!(small.left < 100 && small.top < 50);
        let ink_height = |drawn: &Drawn| {
            let rows: Vec<u32> = (0..drawn.image.height())
                .filter(|&y| (0..drawn.image.width()).any(|x| drawn.image.get_pixel(x, y).0[3] > 0))
                .collect();
            rows.last().zip(rows.first()).map_or(0, |(last, first)| last - first)
        };
        assert_eq!(ink_height(&small), ink_height(&large));
        assert_eq!((large.left, large.top, large.image.width()), (100, 50, 2000));
    }

    #[test]
    fn a_mirrored_layer_mirrors_about_its_box() {
        let style = test_style(Align::Left);
        let plain = draw(&style, "WEDNESDAY", &frame(40.0, 10.0, (false, false)));
        let flipped = draw(&style, "WEDNESDAY", &frame(40.0, 10.0, (true, false)));
        let right = |drawn: &Drawn| drawn.left + i64::from(drawn.image.width());
        // Left-aligned text runs out of the box's right edge; mirrored, out of its left edge by as much.
        assert_eq!(plain.left, 100);
        assert_eq!(right(&flipped), 140);
        assert_eq!(flipped.left - 100, 140 - right(&plain));
    }

    #[test]
    fn a_system_face_is_always_available_to_fall_back_on() {
        // Every desktop has *something*; without this the fallback is a cliff.
        assert!(system_font(None).is_some());
    }
}
