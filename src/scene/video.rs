//! A video used as a layer's texture.
//!
//! A `.tex` with flag 32 (`TextureFlags_Video` in linux-wallpaperengine) holds
//! an mp4 in place of pixels: its single "mipmap" is the whole file. Scenes use
//! it for a moving background or an overlay, and it plays on a loop against the
//! scene clock. So does a video wallpaper (`scene::film`). libav reads it straight from memory or from disk, and a `scale,format=rgba`
//! filter graph turns each frame into the layer's pixels at the layer's size,
//! so nothing larger than the layer is ever copied off the decoder.
//!
//! `Playback` decodes on a thread of its own, some frames ahead and across the loop: going back to the start takes
//! 11 to 69 ms in the 14 shortest of the library's videos, and the window stood still for as long.

use crate::export::ffmpeg::{self as ff, Source};
use anyhow::{Context, Result, bail};
use ffmpeg::{Packet, filter, format, frame, media::Type};
use ffmpeg_next as ffmpeg;
use image::RgbaImage;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// Closer than this, two timestamps are the same frame.
const TOLERANCE: f64 = 1e-4;

/// Further ahead than this, seek rather than decode every frame in between: a layer left undrawn while
/// hidden comes back this far behind.
const SEEK_AHEAD: f64 = 1.0;

/// How many seconds of frames are kept ready, and how many frames that is at least and at most: a 4K one is 12 MB.
const READY: f64 = 0.15;
const READY_FRAMES: (usize, usize) = (3, 12);

pub struct VideoTexture {
    input: format::context::Input,
    stream: usize,
    decoder: ffmpeg::decoder::Video,
    graph: filter::Graph,
    time_base: ffmpeg::Rational,
    /// The timestamp of its first moment, which is not always 0: 2265394105's first frame is at 0.0625 s.
    start: f64,
    size: (u32, u32),
    /// Seconds per loop: the container's own figure, or learnt at the first end of stream.
    duration: Option<f64>,
    /// The demuxer has run out and the decoder has been told so.
    drained: bool,
}

/// Open a video whose frames come out at `size`.
pub fn open(source: &Source, size: (u32, u32)) -> Result<VideoTexture> {
    let input = source.open(matches!(source, Source::Held(_)).then_some("mp4")).context("opening the video")?;
    let stream = input.streams().best(Type::Video).context("the embedded video has no video stream")?;
    let (index, time_base) = (stream.index(), stream.time_base());
    #[expect(clippy::cast_precision_loss, reason = "a timestamp near the file's start")]
    let start = if stream.start_time() == ffmpeg::ffi::AV_NOPTS_VALUE { 0.0 } else { stream.start_time() as f64 * f64::from(time_base) };
    let decoder = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
        .and_then(|mut context| {
            // libavcodec decodes on one thread unless told otherwise: ~26 ms a 4K frame (3326873240).
            context.set_threading(ffmpeg::threading::Config::kind(ffmpeg::threading::Type::Frame));
            context.decoder().video()
        })
        .context("opening the embedded video's decoder")?;
    // The container's duration is in AV_TIME_BASE units; zero or negative means it did not say.
    #[expect(clippy::cast_precision_loss, reason = "a wallpaper loop's length in microseconds, far below 2^52")]
    let duration = (input.duration() > 0).then(|| input.duration() as f64 / f64::from(ffmpeg::ffi::AV_TIME_BASE));
    let graph = rgba_graph(&decoder, time_base, size)?;
    Ok(VideoTexture {
        input,
        stream: index,
        decoder,
        graph,
        time_base,
        start,
        size,
        duration,
        drained: false,
    })
}

/// The first frame, for a still.
pub fn first_frame(video: &mut VideoTexture) -> Result<Option<RgbaImage>> {
    let Some((_, frame)) = decode_next(video)? else { return Ok(None) };
    to_rgba(video, &frame).map(Some)
}

/// How a 4:2:0 planar frame's YUV becomes RGB, as swscale would convert it.
#[derive(Clone, Copy)]
pub struct Planar {
    /// Full (JPEG) range rather than limited (MPEG).
    pub full_range: bool,
    /// BT.709 rather than BT.601 (`is_bt709`).
    pub bt709: bool,
}

/// The decoded size, and how to convert a frame on the GPU when it is 4:2:0 planar YUV.
pub fn source(video: &VideoTexture) -> ((u32, u32), Option<Planar>) {
    let full_range = match video.decoder.format() {
        format::Pixel::YUVJ420P => Some(true),
        format::Pixel::YUV420P => Some(video.decoder.color_range() == ffmpeg::util::color::Range::JPEG),
        _ => None,
    };
    let bt709 = is_bt709(&video.decoder);
    ((video.decoder.width(), video.decoder.height()), full_range.map(|full_range| Planar { full_range, bt709 }))
}

/// Whether a stream's colours are BT.709's. One that does not say is taken for it past 576 rows, as WE does: recorded with
/// 1280x560 and 1024x576 on one side and 1000x600 on the other. Sixteen of the library's 33 video wallpapers do not say.
fn is_bt709(decoder: &ffmpeg::decoder::Video) -> bool {
    use ffmpeg::util::color::Space;
    match decoder.color_space() {
        Space::BT709 => true,
        Space::Unspecified => decoder.height() > 576,
        _ => false,
    }
}

/// A frame to show.
pub enum Picture {
    /// As it left the decoder, for `render::yuv`.
    Planes(frame::Video),
    Pixels(RgbaImage),
}

/// A video being decoded on a thread of its own, which ends when this is dropped.
pub struct Playback {
    shared: Arc<Shared>,
    /// The moment last asked for, in seconds since where it started or last jumped to, laps and all.
    asked: Option<f64>,
    /// Whether every request waits for its very frame, as a dump's must. Otherwise the last one stands until the next is there.
    exact: bool,
    shown: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    changed: Condvar,
}

#[derive(Default)]
struct Queue {
    /// What is decoded and not yet shown, by the moment it is due.
    frames: VecDeque<(f64, Picture)>,
    /// Where to go on from instead.
    jump: Option<f64>,
    /// How long a lap is, once known.
    lap: Option<f64>,
    failed: Option<anyhow::Error>,
    closed: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, queue: MutexGuard<'a, Queue>) -> MutexGuard<'a, Queue> {
        self.changed.wait(queue).unwrap_or_else(PoisonError::into_inner)
    }
}

impl Playback {
    /// `planes` is whether the frames are wanted as they are. Nothing is decoded before the first request, so that a
    /// layer never shown costs nothing.
    pub fn start(video: VideoTexture, planes: bool, exact: bool) -> Result<Self> {
        let lap = video.duration.filter(|&lap| lap > 0.0);
        let shared = Arc::new(Shared { queue: Mutex::new(Queue { lap, ..Queue::default() }), changed: Condvar::new() });
        let ours = Arc::clone(&shared);
        let work = move || {
            if let Err(error) = decode_ahead(video, planes, &ours) {
                ours.lock().failed = Some(error);
                ours.changed.notify_all();
            }
        };
        std::thread::Builder::new().name("video".to_string()).spawn(work).context("starting the video's thread")?;
        Ok(Playback { shared, asked: None, exact, shown: false })
    }

    /// The frame showing at `time`, or `None` when it is the one already handed out.
    pub fn frame_at(&mut self, time: f64) -> Result<Option<Picture>> {
        let mut queue = self.shared.lock();
        let at = self.asked.and_then(|asked| advance(asked, time, queue.lap)).unwrap_or_else(|| {
            let to = queue.lap.map_or(time, |lap| time.rem_euclid(lap));
            queue.frames.clear();
            queue.jump = Some(to);
            to
        });
        self.asked = Some(at);
        let mut latest = None;
        loop {
            while queue.frames.front().is_some_and(|&(due, _)| due <= at + TOLERANCE) {
                latest = queue.frames.pop_front().map(|(_, picture)| picture);
            }
            self.shared.changed.notify_all();
            if let Some(error) = queue.failed.take() {
                return Err(error);
            }
            // A later frame says that no other is due before it.
            let sure = !queue.frames.is_empty();
            if sure || !self.exact && (self.shown || latest.is_some()) {
                break;
            }
            queue = self.shared.wait(queue);
        }
        self.shown |= latest.is_some();
        Ok(latest)
    }
}

impl Drop for Playback {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.changed.notify_all();
    }
}

/// Where `time` is on from `asked`, or `None` if getting there takes a jump. Going back to the start of the lap is going on.
fn advance(asked: f64, time: f64, lap: Option<f64>) -> Option<f64> {
    let ahead = match lap {
        Some(lap) => (time - asked + TOLERANCE).rem_euclid(lap) - TOLERANCE,
        None => time - asked,
    };
    (-TOLERANCE..=SEEK_AHEAD).contains(&ahead).then(|| asked + ahead.max(0.0))
}

/// Keep `shared` supplied until it is closed.
fn decode_ahead(mut video: VideoTexture, planes: bool, shared: &Shared) -> Result<()> {
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "some frames")]
    let room = ((READY / frame_period(&video)).ceil() as usize).clamp(READY_FRAMES.0, READY_FRAMES.1);
    // When this lap began, what the last jump was to, and the latest frame from before that.
    let (mut began, mut target, mut held) = (0.0, None, None);
    // The last frame of this lap, and how many laps in a row had none.
    let (mut last, mut empty) = (None, 0);
    loop {
        let jump = {
            let mut queue = shared.lock();
            loop {
                if queue.closed {
                    return Ok(());
                }
                if queue.jump.is_some() || target.is_some() && queue.frames.len() < room {
                    break queue.jump.take();
                }
                queue = shared.wait(queue);
            }
        };
        if let Some(to) = jump {
            if target.is_some() || to > SEEK_AHEAD {
                seek(&mut video, to)?;
            }
            (began, target, held, last) = (0.0, Some(to), None, None);
        }
        let lap = video.duration.filter(|&lap| lap > 0.0);
        let next = decode_next(&mut video)?.filter(|&(at, _)| lap.is_none_or(|lap| at < lap - TOLERANCE));
        if let Some((at, frame)) = next {
            last = Some(at);
            let due = began + at;
            // Of those before the moment jumped to, only the last is to be seen.
            let early = target.is_some_and(|target| due <= target + TOLERANCE);
            let before = held.take();
            if early {
                held = Some((due, frame));
                continue;
            }
            for (due, frame) in before.into_iter().chain([(due, frame)]) {
                hand_over(&mut video, planes, shared, due, frame)?;
            }
            continue;
        }
        // Past the last frame, which holds until the loop comes round.
        if let Some((due, frame)) = held.take() {
            hand_over(&mut video, planes, shared, due, frame)?;
        }
        empty = if last.is_some() { 0 } else { empty + 1 };
        if empty > 1 {
            bail!("none of its frames can be decoded");
        }
        let lap = lap.unwrap_or_else(|| last.unwrap_or_default() + frame_period(&video));
        video.duration = Some(lap);
        shared.lock().lap = Some(lap);
        began += lap;
        last = None;
        rewind(&mut video)?;
    }
}

/// Put a frame in the queue, unless a jump has made it one too many.
fn hand_over(video: &mut VideoTexture, planes: bool, shared: &Shared, due: f64, frame: frame::Video) -> Result<()> {
    let picture = if planes { Picture::Planes(frame) } else { Picture::Pixels(to_rgba(video, &frame)?) };
    let mut queue = shared.lock();
    if queue.jump.is_none() {
        queue.frames.push_back((due, picture));
        shared.changed.notify_all();
    }
    Ok(())
}

/// Back to the first frame, for the next pass round the loop.
fn rewind(video: &mut VideoTexture) -> Result<()> {
    video.input.seek(0, ..0).context("rewinding the embedded video")?;
    video.decoder.flush();
    video.drained = false;
    Ok(())
}

/// To the keyframe at or before `time`, from which decoding forward reaches it.
fn seek(video: &mut VideoTexture, time: f64) -> Result<()> {
    #[expect(clippy::cast_possible_truncation, reason = "a loop position in microseconds, far below i64::MAX")]
    let target = ((time + video.start) * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
    video.input.seek(target, ..target).context("seeking the embedded video")?;
    video.decoder.flush();
    video.drained = false;
    Ok(())
}

/// The next decoded frame and its timestamp, or `None` at the end of the stream.
fn decode_next(video: &mut VideoTexture) -> Result<Option<(f64, frame::Video)>> {
    let mut decoded = frame::Video::empty();
    loop {
        if video.decoder.receive_frame(&mut decoded).is_ok() {
            #[expect(clippy::cast_precision_loss, reason = "frame counts at wallpaper lengths, far below 2^52")]
            let pts = decoded.timestamp().or_else(|| decoded.pts()).map_or(0.0, |pts| pts as f64 * f64::from(video.time_base) - video.start);
            return Ok(Some((pts, decoded)));
        }
        if video.drained {
            return Ok(None);
        }
        let mut packet = Packet::empty();
        match packet.read(&mut video.input) {
            Ok(()) if packet.stream() == video.stream => {
                // A damaged packet costs its own moment only.
                let _ = video.decoder.send_packet(&packet);
            }
            Ok(()) => {}
            Err(ffmpeg::Error::Eof) => {
                video.decoder.send_eof().context("flushing the embedded video's decoder")?;
                video.drained = true;
            }
            Err(error) => return Err(error).context("reading the embedded video"),
        }
    }
}

/// One frame's length, from the stream's declared rate or a 30 fps guess.
fn frame_period(video: &VideoTexture) -> f64 {
    video
        .input
        .stream(video.stream)
        .and_then(|stream| ff::rate_to_fps(stream.avg_frame_rate()))
        .map_or(1.0 / 30.0, |fps| 1.0 / fps)
}

fn rgba_graph(decoder: &ffmpeg::decoder::Video, time_base: ffmpeg::Rational, (width, height): (u32, u32)) -> Result<filter::Graph> {
    let args = format!(
        "video_size={}x{}:pix_fmt={}:time_base={time_base}:pixel_aspect=1/1",
        decoder.width(),
        decoder.height(),
        decoder.format().descriptor().map_or("yuv420p", |descriptor| descriptor.name()),
    );
    let matrix = if is_bt709(decoder) { ":in_color_matrix=bt709" } else { "" };
    let mut graph = filter::Graph::new();
    graph
        .add(&filter::find("buffer").context("libavfilter has no `buffer`")?, "in", &args)
        .context("adding the video source")?;
    graph
        .add(&filter::find("buffersink").context("libavfilter has no `buffersink`")?, "out", "")
        .context("adding the video sink")?;
    // Bilinear, for the same reason `compose::scaled_tinted` is not Lanczos.
    graph
        .output("in", 0)
        .and_then(|parser| parser.input("out", 0))
        .and_then(|parser| parser.parse(&format!("scale={width}:{height}:flags=bilinear{matrix},format=rgba")))
        .context("describing the video filter")?;
    graph.validate().context("configuring the video filter")?;
    Ok(graph)
}

fn to_rgba(video: &mut VideoTexture, decoded: &frame::Video) -> Result<RgbaImage> {
    video.graph.get("in").context("the video filter has no source")?.source().add(decoded).context("filtering a video frame")?;
    let mut rgba = frame::Video::empty();
    video.graph.get("out").context("the video filter has no sink")?.sink().frame(&mut rgba).context("the video filter produced no frame")?;

    let (width, height) = video.size;
    if (rgba.width(), rgba.height()) != (width, height) {
        bail!("the video filter produced {}x{}, not {width}x{height}", rgba.width(), rgba.height());
    }
    // libav pads each row to its own alignment, so copy the rows out without it.
    let row = width as usize * 4;
    let stride = rgba.stride(0);
    let plane = rgba.data(0);
    let mut pixels = Vec::with_capacity(row * height as usize);
    for y in 0..height as usize {
        pixels.extend_from_slice(plane.get(y * stride..y * stride + row).context("a short video frame row")?);
    }
    RgbaImage::from_raw(width, height, pixels).context("the video frame did not fill its buffer")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_of_a_lap_follows_its_end() {
        let near = |got: Option<f64>, wanted: f64| assert!(got.is_some_and(|got| (got - wanted).abs() < 1e-9), "{got:?}, not {wanted}");
        near(advance(9.99, 10.01, Some(10.0)), 10.01);
        // A script tells the time within the lap.
        near(advance(9.99, 0.01, Some(10.0)), 10.01);
        near(advance(30.0, 0.0, Some(10.0)), 30.0);
        assert_eq!(advance(4.0, 3.0, Some(10.0)), None);
        assert_eq!(advance(4.0, 6.0, Some(10.0)), None);
        assert_eq!(advance(4.0, 3.0, None), None);
        near(advance(4.0, 4.5, None), 4.5);
    }
}
