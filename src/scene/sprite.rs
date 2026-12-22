//! Particle sprite textures.
//!
//! A preset's material names a texture like `particle/fog/fog1`. Workshop
//! textures ship inside the package, but the stock ones ship with the Wallpaper
//! Engine *program* and are not ours to redistribute (plan.md §5.2) — so they
//! are read from a real install when one is pointed at, and otherwise stood in
//! for by our own drawings, compiled in from `sprites/`.
//!
//! Those stand-ins are calibrated to *energy* rather than to artwork, because
//! corpus sprites fall into two classes and conflating them is what made every
//! particle a bright disc:
//!
//! | sprite                  | mean alpha | mean RGB |
//! |-------------------------|-----------:|---------:|
//! | `particle/halo`         |      0.152 |    1.000 |
//! | `particle/halo_4`       |      0.040 |    1.000 |
//! | `particle/drop`         |      0.189 |    0.992 |
//! | `particle/fog/fog1`     |      1.000 |    0.052 |
//! | `particle/nature/rain1` |      1.000 |    0.006 |
//! | `particle/misc/wave`    |      1.000 |    0.017 |
//!
//! The first class carries its picture in alpha over white. The second is
//! alpha-opaque and carries it in *RGB*, drawn additively, where black
//! contributes nothing: `nature/rain1` is 99.4% black with a few bright
//! streaks. Standing a tinted radial gradient in for it adds roughly thirty
//! times the light it should, and `scene_example6` draws sixty-four of them at
//! 800–1600 scene units each — which is why the whole canvas hazed over.
//!
//! `tools/make_sprites.py` draws the PNGs and prints what each one measures;
//! the tests below re-measure the checked-in files, so the calibration cannot
//! drift without failing.

use crate::pkg::Archive;
use crate::tex;
use std::path::Path;
use tiny_skia::{Pixmap, PremultipliedColorU8};

/// Our stand-in sprites, by file stem. Small enough (about 48 KB all told) to
/// live in the binary rather than be looked up on disk at run time.
const EMBEDDED: [(&str, &[u8]); 11] = [
    ("halo", include_bytes!("sprites/halo.png")),
    ("halo_2", include_bytes!("sprites/halo_2.png")),
    ("halo_4", include_bytes!("sprites/halo_4.png")),
    ("halo_6", include_bytes!("sprites/halo_6.png")),
    ("drop", include_bytes!("sprites/drop.png")),
    ("smoke", include_bytes!("sprites/smoke.png")),
    ("shafts", include_bytes!("sprites/shafts.png")),
    ("chromaticdot", include_bytes!("sprites/chromaticdot.png")),
    ("fog", include_bytes!("sprites/fog.png")),
    ("wave", include_bytes!("sprites/wave.png")),
    ("rain", include_bytes!("sprites/rain.png")),
];

/// What one preset draws with: a single image, or the cells of a sheet.
///
/// A `.tex` flagged `IsGif` carries a frame table, and for a particle sprite
/// that table is a grid rather than a gif (`tex::sheet`). Drawn whole, a sheet
/// puts all sixteen of `birds_128x120x16`'s wing positions on every bird.
#[derive(Debug)]
pub struct Sprite {
    pub frames: Vec<Pixmap>,
    /// Each frame's `[x, y, width, height]` as fractions of the texture, which a normal map shares.
    pub cells: Vec<[f32; 4]>,
}

fn still(pixmap: Pixmap) -> Sprite {
    Sprite { frames: vec![pixmap], cells: vec![[0.0, 0.0, 1.0, 1.0]] }
}

/// Resolve one texture name to a sprite.
///
/// Package first (workshop sprites live there), then the install if one was
/// given, then our own stand-in. A texture that fails to decode falls through
/// rather than failing the layer.
pub fn resolve(archive: &mut Archive, assets: Option<&Path>, name: &str) -> Sprite {
    if let Some(sprite) = from_package(archive, name) {
        return sprite;
    }
    if let Some(root) = assets
        && let Some(sprite) = from_assets(root, name)
    {
        return sprite;
    }
    still(stand_in(name))
}

fn from_package(archive: &mut Archive, name: &str) -> Option<Sprite> {
    let bytes = archive.read(&format!("materials/{name}.tex")).ok()?;
    from_tex(&bytes)
}

/// Read `<root>/materials/<name>.tex`, or a plain image beside it — so a
/// directory of PNGs stands in for an install just as well.
fn from_assets(root: &Path, name: &str) -> Option<Sprite> {
    if let Ok(bytes) = std::fs::read(root.join("materials").join(name).with_extension("tex"))
        && let Some(sprite) = from_tex(&bytes)
    {
        return Some(sprite);
    }
    let base = root.join("materials").join(name);
    for extension in ["png", "tga", "jpg"] {
        if let Ok(image) = image::open(base.with_extension(extension)) {
            return to_pixmap(&image.to_rgba8()).map(still);
        }
    }
    None
}

fn from_tex(bytes: &[u8]) -> Option<Sprite> {
    let texture = tex::parse_bytes(bytes).ok()?;
    let mipmap = tex::largest_mipmap(&texture).ok()?;
    let mut image = tex::decode_rgba(&texture, mipmap).ok()?;
    // A sprite in RG88 is grey and alpha, as WE's particle shader reads it: `particle/magic/glyph_0` keeps
    // its glyph in G over an all-white R. Decoded as the two colour channels a flow map is, it was opaque,
    // fell through to luminance coverage, and drew every glyph as a hard-edged square (Magic-Hat's vortex).
    if texture.format == tex::Format::Rg88 {
        for pixel in image.pixels_mut() {
            let [grey, alpha, _, _] = pixel.0;
            pixel.0 = [grey, grey, grey, alpha];
        }
    }
    if tex::sheet(&texture).is_none() {
        return to_pixmap(&image).map(still);
    }
    // Cut by each frame's own rect rather than by the grid: `birds_128x120x16`
    // is 1024x241 for two 120-pixel rows, and the slack row is not a cell.
    // The mask test is the *sheet's*, since a single cell can be accidentally
    // opaque in a texture that is not a luminance mask at all.
    let mask = is_coverage_mask(&image);
    #[expect(clippy::cast_precision_loss, reason = "texture sides, far below 2^24")]
    let (width, height) = (image.width() as f32, image.height() as f32);
    let (frames, cells): (Vec<Pixmap>, Vec<[f32; 4]>) = texture
        .frames
        .iter()
        .filter_map(|frame| {
            let cell = cut(&image, frame)?;
            Some((remap(&cell, mask)?, [frame.x / width, frame.y / height, frame.width / width, frame.height / height]))
        })
        .unzip();
    (!frames.is_empty()).then_some(Sprite { frames, cells })
}

/// Give a sprite's clear pixels the colour of what is nearest them. They hold black, and a sprite drawn smaller than it is
/// averages it in: 3483456356's petals wore a grey rim.
pub fn fill_clear(image: &mut image::RgbaImage) {
    let (width, height) = image.dimensions();
    if width.max(height) <= 1 || image.pixels().all(|pixel| pixel[3] > 0) {
        return;
    }
    let mut half = image::RgbaImage::from_fn(width.div_ceil(2), height.div_ceil(2), |x, y| {
        let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(right, down)| image.get_pixel_checked(2 * x + right, 2 * y + down));
        let weight: u32 = four.iter().flatten().map(|pixel| u32::from(pixel[3])).sum();
        let mean = |channel: usize| {
            let sum: u32 = four.iter().flatten().map(|pixel| u32::from(pixel[channel]) * u32::from(pixel[3])).sum();
            u8::try_from(sum / weight.max(1)).unwrap_or(u8::MAX)
        };
        // Its alpha only says how much of a colour there is to spread.
        image::Rgba([mean(0), mean(1), mean(2), u8::try_from(weight.div_ceil(4)).unwrap_or(u8::MAX)])
    });
    fill_clear(&mut half);
    for (x, y, pixel) in image.enumerate_pixels_mut().filter(|(_, _, pixel)| pixel[3] == 0) {
        let [r, g, b, _] = half.get_pixel(x / 2, y / 2).0;
        pixel.0 = [r, g, b, 0];
    }
}

/// How a refracting material bends the frame behind its particles: one image per frame of its sprite, holding the
/// normal's x and y in red and green and the strength it is masked by in blue.
#[derive(Debug)]
pub struct NormalMap {
    pub frames: Vec<image::RgbaImage>,
    /// What `x` and `y` read, doubled, where the normal points straight out.
    pub zero: [f32; 2],
}

impl NormalMap {
    /// The map as one of its sprite's frames sees it.
    pub fn frame(&self, cell: usize) -> Option<(&image::RgbaImage, [f32; 2])> {
        Some((self.frames.get(cell)?, self.zero))
    }
}

/// Read the normal map `name`, cut the way `sprite` is, since WE samples both at one coordinate.
///
/// The channels are `DecompressNormalWithMask`'s: x in alpha, y in green and the mask in red, but x and y in red and
/// green for an `RG88`. A compressed x is centred a little low there, and ours follows.
pub fn normal_map(archive: &mut Archive, name: &str, sprite: &Sprite) -> Option<NormalMap> {
    let texture = tex::parse_bytes(&archive.read(&format!("materials/{name}.tex")).ok()?).ok()?;
    let mut image = tex::decode_rgba(&texture, tex::largest_mipmap(&texture).ok()?).ok()?;
    for pixel in image.pixels_mut() {
        let [r, g, _, a] = pixel.0;
        pixel.0 = if texture.format == tex::Format::Rg88 { [r, g, 255, 255] } else { [a, g, r, 255] };
    }
    let compressed = matches!(texture.format, tex::Format::Dxt1 | tex::Format::Dxt3 | tex::Format::Dxt5);
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "fractions of a texture side, clamped to it"
    )]
    let part = |fraction: f32, side: u32| ((fraction * side as f32).round().max(0.0) as u32).min(side);
    let frames = sprite.cells.iter().map(|&[x, y, width, height]| {
        let (sheet_w, sheet_h) = image.dimensions();
        let (width, height) = (part(width, sheet_w).max(1), part(height, sheet_h).max(1));
        image::imageops::crop_imm(&image, part(x, sheet_w), part(y, sheet_h), width, height).to_image()
    });
    Some(NormalMap { frames: frames.collect(), zero: [if compressed { 0.965 } else { 1.0 }, 1.0] })
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "frame rects are texture pixel coordinates, bounds-checked against the sheet"
)]
fn cut(image: &image::RgbaImage, frame: &tex::Frame) -> Option<image::RgbaImage> {
    let (x, y) = (frame.x.max(0.0) as u32, frame.y.max(0.0) as u32);
    let (width, height) = (frame.width.max(0.0) as u32, frame.height.max(0.0) as u32);
    if width == 0 || height == 0 || x + width > image.width() || y + height > image.height() {
        return None;
    }
    Some(image::imageops::crop_imm(image, x, y, width, height).to_image())
}

fn to_pixmap(image: &image::RgbaImage) -> Option<Pixmap> {
    remap(image, is_coverage_mask(image))
}

fn remap(image: &image::RgbaImage, mask: bool) -> Option<Pixmap> {
    let mut pixmap = Pixmap::new(image.width(), image.height())?;
    for (destination, source) in pixmap.pixels_mut().iter_mut().zip(image.pixels()) {
        let [r, g, b, a] = source.0;
        let (r, g, b, a) = if mask {
            // The shape is the luminance; the colour comes from the particle.
            let coverage = luminance(r, g, b);
            (255, 255, 255, coverage)
        } else {
            (r, g, b, a)
        };
        // Both the archive and our own PNGs store straight alpha; tiny-skia
        // wants it premultiplied.
        *destination = PremultipliedColorU8::from_rgba(mul(r, a), mul(g, a), mul(b, a), a)?;
    }
    Some(pixmap)
}

/// Whether this sprite carries its shape in luminance rather than in alpha.
///
/// Wallpaper Engine stores several particle sprites single-channel — `R8` for
/// `particle/fog/fog1` and `particle/nature/rain1`, `RG88` with an unused
/// second channel for `particle/misc/wave` — and `tex.rs` expands those to
/// opaque grey, which is right for dumping a viewable PNG and wrong for a
/// sprite. Drawn as-is by a `translucent` system, an opaque near-black fog
/// puff *paints* near-black: `scene_example8`'s twenty fog systems were pulling
/// the whole frame down by a fifth, and the same sprites drawn additively added
/// almost no light because their RGB is nearly zero.
///
/// The test is the alpha channel itself. A sprite that is opaque everywhere
/// cannot be using alpha for shape, so its luminance must be the coverage;
/// `halo`, `drop` and `smoke2` all carry real alpha and are left alone.
fn is_coverage_mask(image: &image::RgbaImage) -> bool {
    image.pixels().all(|pixel| pixel.0[3] >= 250)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a weighted mean of three u8s, clamped before the cast"
)]
fn luminance(r: u8, g: u8, b: u8) -> u8 {
    // The same weights `downsample_quarter_bloom.frag` uses.
    let value = 0.2989 * f32::from(r) + 0.5870 * f32::from(g) + 0.1140 * f32::from(b);
    value.clamp(0.0, 255.0).round() as u8
}

#[expect(clippy::cast_possible_truncation, reason = "product of two u8s over 255 fits a u8")]
fn mul(channel: u8, alpha: u8) -> u8 {
    ((u16::from(channel) * u16::from(alpha) + 127) / 255) as u8
}

/// Pick the stand-in for a texture we do not have, from its name.
///
/// The name is all we get, but it is enough: Wallpaper Engine groups its stock
/// sprites in directories (`particle/fog/`, `particle/nature/`) and the leaf
/// names are descriptive, so the family reads straight off the path.
pub fn stand_in(name: &str) -> Pixmap {
    load(family(name))
}

/// Map a Wallpaper Engine texture name onto one of our sprite stems.
fn family(name: &str) -> &'static str {
    let full = name.to_ascii_lowercase();
    let leaf = full.rsplit('/').next().unwrap_or(&full).to_string();

    if full.contains("/fog/") || leaf.starts_with("fog") {
        return "fog";
    }
    if full.contains("/smoke/") || leaf.starts_with("smoke") {
        return "smoke";
    }
    if leaf.contains("shaft") || leaf.contains("beam") || full.contains("/light/") {
        return "shafts";
    }
    if leaf.contains("rain") || leaf.contains("дожд") {
        return "rain";
    }
    if leaf.contains("wave") || leaf.contains("ripple") {
        return "wave";
    }
    if leaf.contains("dot") {
        return "chromaticdot";
    }
    // `капля` is "drop"; one workshop pack names its sprites in Russian.
    if leaf.starts_with("drop") || leaf.contains("капля") {
        return "drop";
    }
    // Everything else is a halo, which is also what the corpus reaches for
    // most often. The suffix picks how tight it is.
    match leaf.as_str() {
        "halo_2" => "halo_2",
        "halo_4" => "halo_4",
        "halo_6" => "halo_6",
        _ => "halo",
    }
}

fn load(stem: &str) -> Pixmap {
    let bytes = EMBEDDED
        .iter()
        .find(|(name, _)| *name == stem)
        .map_or(EMBEDDED[0].1, |(_, bytes)| *bytes);
    decode_embedded(bytes).unwrap_or_else(|| {
        // Only reachable if a checked-in PNG is corrupt, which the tests catch.
        Pixmap::new(1, 1).unwrap_or_else(|| unreachable!("a 1x1 pixmap always allocates"))
    })
}

fn decode_embedded(bytes: &[u8]) -> Option<Pixmap> {
    let image = image::load_from_memory(bytes).ok()?;
    to_pixmap(&image.to_rgba8())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_alpha(pixmap: &Pixmap) -> f32 {
        let total: f64 = pixmap.pixels().iter().map(|p| f64::from(p.alpha())).sum();
        #[expect(clippy::cast_possible_truncation, reason = "a mean of u8 samples")]
        let mean = (total / f64::from(pixmap.width() * pixmap.height()) / 255.0) as f32;
        mean
    }

    /// Clear pixels take the colour beside them, stay clear, and leave the drawn ones alone.
    #[test]
    fn clear_pixels_take_the_nearest_colour() {
        let mut image = image::RgbaImage::new(16, 16);
        image.put_pixel(5, 5, image::Rgba([200, 40, 60, 255]));
        fill_clear(&mut image);
        assert_eq!(image.get_pixel(5, 5).0, [200, 40, 60, 255]);
        assert!(image.enumerate_pixels().all(|(x, y, pixel)| (x, y) == (5, 5) || pixel.0 == [200, 40, 60, 0]));
    }

    #[test]
    fn every_embedded_sprite_decodes() {
        for (name, bytes) in EMBEDDED {
            let pixmap = decode_embedded(bytes)
                .unwrap_or_else(|| panic!("{name}.png failed to decode"));
            assert!(pixmap.width() >= 32, "{name} is suspiciously small");
        }
    }

    #[test]
    fn alpha_shaped_sprites_match_the_measured_energy() {
        // The whole point of the calibration: a halo carries a specific amount
        // of light, and `halo_4` carries a quarter of what `halo` does.
        for (name, want) in [("particle/halo", 0.152), ("particle/halo_4", 0.040)] {
            let got = mean_alpha(&stand_in(name));
            assert!((got - want).abs() < 0.02, "{name}: got {got}, want {want}");
        }
    }

    #[test]
    fn a_luminance_mask_loads_as_coverage_over_white() {
        // `nature/rain1` is stored the way WE stores it: a single-channel mask,
        // 99.4% black, expanded to opaque grey by `tex.rs`. Loaded as a sprite
        // it has to become *coverage* — white where the streak is, transparent
        // elsewhere — or a translucent system paints the sheet's black over
        // the frame instead of drawing a few streaks on it.
        let rain = stand_in("particle/nature/rain1");
        assert!((mean_alpha(&rain) - 0.006).abs() < 0.004, "coverage: {}", mean_alpha(&rain));
        assert!(is_white_under_coverage(&rain), "the colour must come from the particle");
    }

    #[test]
    fn fog_is_a_dim_cloud_rather_than_a_bright_disc() {
        let fog = stand_in("particle/fog/fog1");
        assert!((mean_alpha(&fog) - 0.052).abs() < 0.02, "coverage: {}", mean_alpha(&fog));
        assert!(is_white_under_coverage(&fog));
    }

    /// Pixmaps are premultiplied, so a white sprite's stored RGB *is* its
    /// alpha. Anything else means the colour survived the remap.
    fn is_white_under_coverage(pixmap: &Pixmap) -> bool {
        pixmap.pixels().iter().all(|p| {
            let a = p.alpha();
            p.red().abs_diff(a) <= 1 && p.green().abs_diff(a) <= 1 && p.blue().abs_diff(a) <= 1
        })
    }

    #[test]
    fn an_alpha_shaped_sprite_is_left_alone() {
        // `halo` carries real alpha, so nothing should be remapped: its mean
        // coverage stays at the measured 0.152 rather than becoming its
        // luminance, which for a white sprite would be 1.0.
        let halo = stand_in("particle/halo");
        assert!((mean_alpha(&halo) - 0.152).abs() < 0.02, "got {}", mean_alpha(&halo));
    }

    #[test]
    fn names_route_to_the_family_they_belong_to() {
        assert_eq!(family("particle/fog/fog1"), "fog");
        assert_eq!(family("particle/nature/rain1"), "rain");
        assert_eq!(family("particle/light/light_shafts_0"), "shafts");
        assert_eq!(family("particle/misc/wave"), "wave");
        assert_eq!(family("particle/halo_4"), "halo_4");
        assert_eq!(family("particle/drop_normal"), "drop");
        // `scene_example6` carries a workshop pack that names sprites in
        // Russian: "размытая капля дождя 1" is "blurred raindrop 1".
        assert_eq!(family("workshop/3462439536/particle/размытая капля дождя 1"), "rain");
        // Anything unrecognised is a halo, the corpus's most common sprite.
        assert_eq!(family("workshop/1234/particle/something_odd"), "halo");
    }
}
