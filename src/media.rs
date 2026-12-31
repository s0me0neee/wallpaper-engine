//! What the machine's media player is playing, for the wallpapers that show it: 22 of a 124-scene library have scripts
//! that hear of the song, its cover or its progress, or draw the cover itself (`$mediaThumbnail`).
//!
//! The rules were read off Wallpaper Engine with a player of our own and covers of known colours (plan.md §4.46). It looks
//! once a second and tells the scripts what changed. `Media::news` is that comparison; where the news comes from is
//! the platform's (`listen`), Windows' media sessions so far, or a file (`SIMULATE_MEDIA`).

use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use anyhow::{Context as _, Result};
use image::RgbaImage;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::scene::model::Scene;

/// A cover, and what WE's scripts are told of its colours.
#[derive(Debug, PartialEq)]
pub struct Cover {
    pub image: RgbaImage,
    palette: Palette,
}

impl Cover {
    fn new(image: RgbaImage) -> Self {
        Cover { palette: palette(&image), image }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
struct Song {
    title: String,
    artist: String,
    album: String,
    album_artist: String,
    subtitle: String,
    genres: String,
    /// `music`, `video` or `image`.
    kind: String,
    cover: Option<Arc<Cover>>,
}

/// One look at the player.
#[derive(Debug, Clone, Default, PartialEq)]
struct Playing {
    /// WE's `MediaPlaybackEvent`: 0 stopped, 1 playing, 2 paused.
    state: u8,
    song: Song,
    /// Seconds, whole ones.
    position: u32,
    duration: u32,
}

/// `SIMULATE_MEDIA=<file>`: a song that is always the same, to compare a scene that shows one.
#[derive(Deserialize)]
#[serde(default)]
struct Pinned {
    state: u8,
    title: String,
    artist: String,
    album: String,
    album_artist: String,
    /// A picture, beside the file.
    cover: Option<String>,
    position: u32,
    duration: u32,
}

impl Default for Pinned {
    fn default() -> Self {
        let text = String::new;
        Pinned { state: 1, title: text(), artist: text(), album: text(), album_artist: text(), cover: None, position: 0, duration: 0 }
    }
}

enum Source {
    Live(Receiver<Playing>),
    Fixed(Box<Playing>),
}

/// When WE first says what is playing, in seconds of the scene.
const FIRST_LOOK: f32 = 0.5;

pub struct Media {
    source: Source,
    greeted: bool,
    told: Option<Playing>,
    /// The cover now and the one before it: `$mediaThumbnail` and `$mediaPreviousThumbnail`.
    pub covers: [Option<Arc<Cover>>; 2],
    /// Counts the changes of `covers`.
    pub turn: u32,
}

/// A script's handler and the event it is called with. A colour is an array.
pub type News = (&'static str, Value);

impl Media {
    /// `None` when nothing in the scene asks, or nothing can answer. A frame dumped for comparison hears only of what
    /// `SIMULATE_MEDIA` pins, never of what happens to be playing; `off` there turns this off.
    pub fn open(scene: &Scene) -> Option<Self> {
        let heard = scene.objects.iter().any(|object| {
            object.scripts.iter().any(|script| script.script.contains("function media")) || object.covers().next().is_some()
        });
        heard.then(Media::hear).flatten()
    }

    /// The same for something that is known to ask.
    pub fn hear() -> Option<Self> {
        let source = match std::env::var("SIMULATE_MEDIA") {
            Ok(value) if value == "off" => None,
            Ok(path) => match pinned(Path::new(&path)) {
                Ok(playing) => Some(Source::Fixed(Box::new(playing))),
                Err(error) => {
                    println!("  no song: {error:#}");
                    None
                }
            },
            Err(_) if std::env::var_os("SIMULATE_DUMP").is_some() => None,
            Err(_) => listen().map(Source::Live),
        };
        source.map(|source| Media { source, greeted: false, told: None, covers: [None, None], turn: 0 })
    }

    /// What has changed by `time`, in the order WE tells it.
    pub fn news(&mut self, time: f32) -> Vec<News> {
        let now = match &self.source {
            Source::Live(looks) => looks.try_iter().last(),
            Source::Fixed(playing) => (time >= FIRST_LOOK).then(|| {
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "seconds since the first look")]
                let since = if playing.state == 1 { (time - FIRST_LOOK) as u32 } else { 0 };
                Playing { position: (playing.position + since).min(playing.duration), ..(**playing).clone() }
            }),
        };
        let mut news = Vec::new();
        if !self.greeted {
            self.greeted = true;
            news.push(("mediaStatusChanged", json!({ "enabled": true })));
        }
        if let Some(now) = now {
            self.compare(now, &mut news);
        }
        news
    }

    fn compare(&mut self, now: Playing, news: &mut Vec<News>) {
        let before = self.told.take();
        let differs = |of: fn(&Playing, &Playing) -> bool| before.as_ref().is_none_or(|before| of(before, &now));
        if differs(|a, b| a.state != b.state) {
            news.push(("mediaPlaybackChanged", json!({ "state": now.state })));
        }
        let song = &now.song;
        // The cover of a song may come a moment after its title.
        if differs(|a, b| Song { cover: None, ..a.song.clone() } != Song { cover: None, ..b.song.clone() }) {
            let event = json!({
                "title": song.title, "artist": song.artist, "albumArtist": song.album_artist, "albumTitle": song.album,
                "subTitle": song.subtitle, "genres": song.genres, "contentType": song.kind,
            });
            news.push(("mediaPropertiesChanged", event));
        }
        if differs(|a, b| a.song.cover != b.song.cover) {
            let colours = song.cover.as_ref().map_or_else(Palette::default, |cover| cover.palette.clone());
            let event = json!({
                "hasThumbnail": song.cover.is_some(), "primaryColor": colours.primary, "secondaryColor": colours.secondary,
                "tertiaryColor": colours.tertiary, "textColor": colours.text, "highContrastColor": colours.contrast,
            });
            news.push(("mediaThumbnailChanged", event));
            let last = std::mem::replace(&mut self.covers[0], song.cover.clone());
            self.covers[1] = last;
            self.turn += 1;
        }
        if differs(|a, b| (a.position, a.duration) != (b.position, b.duration)) {
            news.push(("mediaTimelineChanged", json!({ "position": now.position, "duration": now.duration })));
        }
        self.told = Some(now);
    }
}

fn pinned(path: &Path) -> Result<Playing> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let pinned: Pinned = crate::json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    let cover = pinned.cover.map(|name| {
        let path = path.with_file_name(name);
        image::open(&path).with_context(|| format!("opening {}", path.display()))
    });
    let song = Song {
        title: pinned.title,
        artist: pinned.artist,
        album: pinned.album,
        album_artist: pinned.album_artist,
        kind: "music".to_string(),
        cover: cover.transpose()?.map(|image| Arc::new(Cover::new(image.into_rgba8()))),
        ..Song::default()
    };
    Ok(Playing { state: pinned.state, song, position: pinned.position, duration: pinned.duration })
}

/// The colours WE picks out of a cover, 0 to 1. All black without one.
#[derive(Debug, Clone, Default, PartialEq)]
struct Palette {
    primary: [f32; 3],
    secondary: [f32; 3],
    tertiary: [f32; 3],
    text: [f32; 3],
    contrast: [f32; 3],
}

/// A cover's pixels are counted by whole degrees of hue, each by its saturation times its value, so grey counts for nothing.
/// The heaviest is the first colour; the others are weighed again by how far round the wheel they are from those before.
/// A colour has the mean saturation and value of its degree. Every colour of 22 recorded covers comes out within a few
/// steps of 255 of WE's, but one: the third of a rainbow, where all are equal.
fn palette(cover: &RgbaImage) -> Palette {
    /// Hues this near to one already taken are the same colour.
    const SAME: f32 = 10.0;
    /// Text takes one of the other colours only where it stands out this much from the first (between 2.96 and 3.38).
    const LEGIBLE: f32 = 3.0;
    /// Black no longer stands out on the first colour (between 2.44 and 2.58).
    const DARK: f32 = 2.5;

    let mut degrees = [[0.0_f32; 4]; 360];
    for pixel in cover.pixels() {
        let [r, g, b, _] = pixel.0.map(|channel| f32::from(channel) / 255.0);
        let (value, chroma) = (r.max(g).max(b), r.max(g).max(b) - r.min(g).min(b));
        if chroma <= 0.0 {
            continue;
        }
        let sixth = if r >= value {
            ((g - b) / chroma).rem_euclid(6.0)
        } else if g >= value {
            (b - r) / chroma + 2.0
        } else {
            (r - g) / chroma + 4.0
        };
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a hue of 0 to 360")]
        let degree = (sixth * 60.0) as usize % 360;
        for (sum, part) in degrees[degree].iter_mut().zip([chroma, chroma / value, value, 1.0]) {
            *sum += part;
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "a hue of 0 to 360")]
    let apart = |a: usize, b: usize| {
        let turn = a.abs_diff(b).min(360 - a.abs_diff(b)) as f32;
        if turn <= SAME { 0.0 } else { turn }
    };
    let mut taken: Vec<usize> = Vec::new();
    for _ in 0..3 {
        let weight = |degree: usize| taken.iter().fold(degrees[degree][0], |weight, &other| weight * apart(degree, other));
        let heaviest = (0..360).fold(0, |best, degree| if weight(degree) > weight(best) { degree } else { best });
        if weight(heaviest) <= 0.0 {
            break;
        }
        taken.push(heaviest);
    }
    let colour = |place: usize| {
        taken.get(place).map(|&degree| {
            let [_, saturation, value, count] = degrees[degree];
            from_hsv(degree, saturation / count, value / count)
        })
    };
    let (primary, secondary, tertiary) = (colour(0).unwrap_or_default(), colour(1), colour(2));
    let contrast = if stands_out(primary, [0.0; 3]) < DARK { [1.0; 3] } else { [0.0; 3] };
    // Of two colours the second is never used for text, however well it shows.
    let text = secondary.zip(tertiary).map(|(a, b)| if stands_out(b, primary) > stands_out(a, primary) { b } else { a });
    Palette {
        primary,
        secondary: secondary.unwrap_or_default(),
        tertiary: tertiary.unwrap_or_default(),
        text: text.filter(|&text| stands_out(text, primary) >= LEGIBLE).unwrap_or(contrast),
        contrast,
    }
}

fn from_hsv(degree: usize, saturation: f32, value: f32) -> [f32; 3] {
    let chroma = saturation * value;
    #[expect(clippy::cast_precision_loss, reason = "a hue of 0 to 360")]
    let between = chroma * (1.0 - ((degree as f32 / 60.0).rem_euclid(2.0) - 1.0).abs());
    let rgb = match degree / 60 {
        0 => [chroma, between, 0.0],
        1 => [between, chroma, 0.0],
        2 => [0.0, chroma, between],
        3 => [0.0, between, chroma],
        4 => [between, 0.0, chroma],
        _ => [chroma, 0.0, between],
    };
    rgb.map(|channel| ((channel + value - chroma) * 255.0).floor() / 255.0)
}

/// The contrast ratio of two colours as WCAG has it, 1 to 21.
fn stands_out(a: [f32; 3], b: [f32; 3]) -> f32 {
    let light = |colour: [f32; 3]| {
        let [r, g, b] = colour.map(|c| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) });
        0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
    };
    light(a).max(light(b)) / light(a).min(light(b))
}

/// No way to ask yet: MPRIS on Linux, `MediaRemote` on macOS.
#[cfg(not(windows))]
fn listen() -> Option<Receiver<Playing>> {
    None
}

#[cfg(windows)]
use sessions::listen;

/// Windows' media sessions, the ones its volume flyout shows.
#[cfg(windows)]
mod sessions {
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::Duration;

    use windows::Media::Control::{
        GlobalSystemMediaTransportControlsSession as Session, GlobalSystemMediaTransportControlsSessionManager as Manager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status,
    };
    use windows::Media::MediaPlaybackType;
    use windows::Storage::Streams::{DataReader, IRandomAccessStreamReference};
    use windows::core::Result;

    use super::{Cover, Playing, Song};

    /// How often to look, as WE does.
    const EVERY: Duration = Duration::from_secs(1);
    /// Looks after a new title during which its cover is read again: a browser sends the last one's at first.
    const SETTLING: u8 = 5;
    /// Largest cover to read. Players send a few hundred kilobytes.
    const LARGEST: u64 = 32 << 20;

    /// Look at the current session from a thread of its own, since every answer is waited for.
    pub(super) fn listen() -> Option<Receiver<Playing>> {
        let (tell, looks) = channel();
        let watch = move || {
            let Ok(manager) = Manager::RequestAsync().and_then(|wait| wait.join()) else { return };
            let mut last = Last::default();
            loop {
                // A session may close between two questions; the next look finds that out.
                let now = match manager.GetCurrentSession() {
                    Ok(session) => look(&session, &mut last).ok(),
                    // Nothing has been playing: there is nothing to say.
                    Err(_) => last.told.as_ref().map(|told: &Playing| Playing { state: 0, ..told.clone() }),
                };
                if let Some(now) = now.filter(|now| last.told.as_ref() != Some(now)) {
                    last.told = Some(now.clone());
                    if tell.send(now).is_err() {
                        return;
                    }
                }
                std::thread::sleep(EVERY);
            }
        };
        std::thread::Builder::new().name("media".to_string()).spawn(watch).ok().map(|_| looks)
    }

    #[derive(Default)]
    struct Last {
        told: Option<Playing>,
        /// The cover as it was sent, so that the same one is decoded once.
        bytes: Vec<u8>,
        settling: u8,
    }

    fn look(session: &Session, last: &mut Last) -> Result<Playing> {
        let state = match session.GetPlaybackInfo()?.PlaybackStatus()? {
            Status::Playing | Status::Changing => 1,
            Status::Paused => 2,
            _ => 0,
        };
        let about = session.TryGetMediaPropertiesAsync()?.join()?;
        let kind = match about.PlaybackType().and_then(|kind| kind.Value()) {
            Ok(MediaPlaybackType::Music) => "music",
            Ok(MediaPlaybackType::Video) => "video",
            Ok(MediaPlaybackType::Image) => "image",
            _ => "",
        };
        let genres: Vec<String> = about.Genres().map_or_else(|_| Vec::new(), |genres| genres.into_iter().map(|genre| genre.to_string()).collect());
        let mut song = Song {
            title: about.Title()?.to_string(),
            artist: about.Artist()?.to_string(),
            album: about.AlbumTitle()?.to_string(),
            album_artist: about.AlbumArtist()?.to_string(),
            subtitle: about.Subtitle()?.to_string(),
            genres: genres.join(", "),
            kind: kind.to_string(),
            cover: None,
        };
        let known = last.told.as_ref().map(|told| &told.song);
        if known.is_none_or(|known| (&known.title, &known.artist, &known.album) != (&song.title, &song.artist, &song.album)) {
            last.settling = SETTLING;
        }
        song.cover = known.and_then(|known| known.cover.clone());
        if last.settling > 0 {
            last.settling -= 1;
            let bytes = about.Thumbnail().and_then(|thumbnail| read(&thumbnail)).unwrap_or_default();
            if bytes != last.bytes || song.cover.is_none() {
                song.cover = image::load_from_memory(&bytes).ok().map(|image| Arc::new(Cover::new(image.into_rgba8())));
                last.bytes = bytes;
            }
        }
        let timeline = session.GetTimelineProperties()?;
        // In units of 100 ns.
        let seconds = |ticks: i64| u32::try_from(ticks / 10_000_000).unwrap_or(0);
        let start = timeline.StartTime()?.Duration;
        Ok(Playing { state, song, position: seconds(timeline.Position()?.Duration - start), duration: seconds(timeline.EndTime()?.Duration - start) })
    }

    fn read(thumbnail: &IRandomAccessStreamReference) -> Result<Vec<u8>> {
        let stream = thumbnail.OpenReadAsync()?.join()?;
        let size = u32::try_from(stream.Size()?.min(LARGEST)).unwrap_or(0);
        let reader = DataReader::CreateDataReader(&stream)?;
        let loaded = reader.LoadAsync(size)?.join()?;
        let mut bytes = vec![0; loaded as usize];
        reader.ReadBytes(&mut bytes)?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{Cover, Media, News, Playing, Song, Source, palette};
    use image::{Rgba, RgbaImage};
    use std::sync::Arc;

    /// Bands of colour from the top, each so many rows of a hundred.
    fn bands(parts: &[([u8; 3], u32)]) -> RgbaImage {
        let mut rows = parts.iter().flat_map(|&([r, g, b], rows)| std::iter::repeat_n(Rgba([r, g, b, 255]), rows as usize));
        let mut image = RgbaImage::new(1, 100);
        image.pixels_mut().for_each(|pixel| *pixel = rows.next().unwrap());
        image
    }

    /// In steps of 255, first, second, third, text and contrast.
    fn picked(parts: &[([u8; 3], u32)]) -> [[i32; 3]; 5] {
        let found = palette(&bands(parts));
        #[expect(clippy::cast_possible_truncation, reason = "a channel of 0 to 255")]
        [found.primary, found.secondary, found.tertiary, found.text, found.contrast].map(|colour| colour.map(|c| (c * 255.0).round() as i32))
    }

    const NONE: [i32; 3] = [0; 3];
    const WHITE: [i32; 3] = [255; 3];

    /// Every one recorded from WE, whose own differ by a step here and there.
    #[test]
    fn a_covers_colours_are_wes() {
        let (red, green, blue, yellow) = ([200, 40, 40], [40, 160, 60], [40, 60, 200], [230, 200, 60]);
        let (cyan, purple, navy) = ([90, 190, 200], [60, 20, 90], [20, 20, 90]);
        let near = |parts: &[([u8; 3], u32)], recorded: [[i32; 3]; 5]| {
            let ours = picked(parts);
            let off = ours.iter().flatten().zip(recorded.iter().flatten()).map(|(a, b)| (a - b).abs()).max();
            assert!(off <= Some(1), "{ours:?} for {recorded:?}");
        };
        near(&[(red, 50), (green, 30), (blue, 20)], [[200, 39, 39], [40, 160, 60], [40, 61, 199], NONE, NONE]);
        near(&[([255; 3], 98), (blue, 2)], [[39, 61, 199], NONE, NONE, NONE, NONE]);
        near(&[([230, 200, 200], 50), ([120, 20, 20], 50)], [[174, 90, 90], NONE, NONE, NONE, NONE]);
        near(&[([128; 3], 100)], [NONE, NONE, NONE, WHITE, WHITE]);
        // The blue is the smaller, and further from yellow.
        near(&[(yellow, 70), (red, 20), (blue, 10)], [[230, 198, 60], [40, 61, 199], [199, 40, 40], [40, 61, 199], NONE]);
        near(&[(yellow, 70), (red, 20), (green, 10)], [[230, 198, 60], [199, 40, 40], [39, 159, 59], [199, 40, 40], NONE]);
        near(&[(cyan, 70), (red, 20), (purple, 10)], [[89, 190, 200], [199, 40, 40], [59, 19, 90], [59, 19, 90], NONE]);
        near(&[(navy, 85), (red, 10), (yellow, 5)], [[20, 20, 90], [199, 40, 40], [229, 198, 60], [229, 198, 60], WHITE]);
        near(&[(yellow, 60), ([50, 10, 50], 40)], [[230, 198, 60], [50, 9, 50], NONE, NONE, NONE]);
        near(&[([0, 100, 0], 100)], [[0, 100, 0], NONE, NONE, NONE, NONE]);
        near(&[([0, 0, 255], 100)], [[0, 0, 255], NONE, NONE, WHITE, WHITE]);
    }

    fn names(news: &[News]) -> Vec<&str> {
        news.iter().map(|(name, _)| name.trim_start_matches("media").trim_end_matches("Changed")).collect()
    }

    #[test]
    fn scripts_hear_only_of_what_changed() {
        let cover = |colour| Some(Arc::new(Cover::new(bands(&[(colour, 100)]))));
        let first = Playing { state: 1, song: Song { title: "a".to_string(), cover: cover([200, 40, 40]), ..Song::default() }, position: 3, duration: 90 };
        let mut media = Media { source: Source::Fixed(Box::new(first.clone())), greeted: false, told: None, covers: [None, None], turn: 0 };
        assert_eq!(names(&media.news(0.0)), ["Status"], "nothing is said before the first look");
        assert_eq!(names(&media.news(0.6)), ["Playback", "Properties", "Thumbnail", "Timeline"]);
        assert_eq!(names(&media.news(0.7)), [""; 0]);
        assert_eq!(names(&media.news(1.6)), ["Timeline"]);

        let mut news = Vec::new();
        media.compare(Playing { state: 2, ..first.clone() }, &mut news);
        assert_eq!(names(&news), ["Playback", "Timeline"]);
        news.clear();
        media.compare(Playing { state: 2, song: Song { title: "b".to_string(), cover: None, ..Song::default() }, ..first.clone() }, &mut news);
        assert_eq!(names(&news), ["Properties", "Thumbnail"]);
        assert_eq!(news[1].1["hasThumbnail"], false);
        assert_eq!((media.covers[0].is_none(), media.covers[1].clone()), (true, first.song.cover), "the last one is kept");
    }
}
