//! A scene's own music and ambience: 61 of a library's 110 scenes have some.
//!
//! libav decodes each track a frame at a time, and `Mixer` adds them up for the machine's output, which is
//! Windows' alone so far. The rest works anywhere.

use std::path::Path;

use anyhow::{Context, Result};
use ffmpeg::{Packet, filter, format, frame, media::Type};
use ffmpeg_next as ffmpeg;
use rand::{Rng, RngExt};

use crate::export::ffmpeg::Source;

/// One moment of both sides.
type Sample = [f32; 2];

/// A file being decoded, into stereo at one rate.
struct Reader {
    input: format::context::Input,
    stream: usize,
    decoder: ffmpeg::decoder::Audio,
    graph: filter::Graph,
    drained: bool,
}

impl Reader {
    fn open(source: &Source, rate: u32) -> Result<Self> {
        let input = source.open(None)?;
        let stream = input.streams().best(Type::Audio).context("the file has no sound in it")?;
        let (index, time_base) = (stream.index(), stream.time_base());
        let mut decoder = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
            .and_then(|context| context.decoder().audio())
            .context("opening the sound's decoder")?;
        // Some files do not say which speakers their channels are for.
        if decoder.channel_layout().is_empty() {
            decoder.set_channel_layout(ffmpeg::ChannelLayout::default(i32::from(decoder.channels())));
        }
        let graph = stereo(&decoder, time_base, rate)?;
        Ok(Reader { input, stream: index, decoder, graph, drained: false })
    }

    /// Open a file at `seconds` from its start.
    fn open_at(source: &Source, rate: u32, seconds: f64) -> Result<(Self, Vec<Sample>)> {
        let mut reader = Reader::open(source, rate)?;
        let stream = reader.input.stream(reader.stream).context("the file has no sound in it")?;
        let base = f64::from(stream.time_base());
        #[expect(clippy::cast_precision_loss, reason = "a timestamp near the file's start")]
        let start = if stream.start_time() == ffmpeg::ffi::AV_NOPTS_VALUE { 0.0 } else { stream.start_time() as f64 * base };
        #[expect(clippy::cast_possible_truncation, reason = "a moment of a file in microseconds, far below i64::MAX")]
        let target = ((seconds + start) * f64::from(ffmpeg::ffi::AV_TIME_BASE)) as i64;
        reader.input.seek(target, ..target).context("seeking the sound")?;
        // What comes first is from before that moment, and says by how much.
        while let Some((at, mut samples)) = reader.next_timed()? {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "some samples")]
            let early = ((seconds + start - at).max(0.0) * f64::from(rate)).round() as usize;
            if early < samples.len() {
                samples.drain(..early);
                return Ok((reader, samples));
            }
        }
        Ok((reader, Vec::new()))
    }

    /// The next stretch of sound, or `None` at the end.
    fn next(&mut self) -> Result<Option<Vec<Sample>>> {
        Ok(self.next_timed()?.map(|(_, samples)| samples))
    }

    /// The same with its place in the file, in seconds.
    fn next_timed(&mut self) -> Result<Option<(f64, Vec<Sample>)>> {
        loop {
            let mut ready = frame::Audio::empty();
            let mut out = self.graph.get("out").context("the sound filter has no sink")?;
            if out.sink().frame(&mut ready).is_ok() {
                #[expect(clippy::cast_precision_loss, reason = "a place in a sound file, far below 2^52")]
                let at = ready.pts().map_or(0.0, |pts| pts as f64 * f64::from(out.sink().time_base()));
                let bytes = ready.data(0).get(..ready.samples() * 8).context("a short frame of sound")?;
                let float = |at: &[u8]| at.try_into().map_or(0.0, f32::from_ne_bytes);
                return Ok(Some((at, bytes.as_chunks::<8>().0.iter().map(|pair| [float(&pair[..4]), float(&pair[4..])]).collect())));
            }
            if self.drained {
                return Ok(None);
            }
            let mut decoded = frame::Audio::empty();
            if self.decoder.receive_frame(&mut decoded).is_ok() {
                self.graph.get("in").context("the sound filter has no source")?.source().add(&decoded).context("filtering the sound")?;
                continue;
            }
            let mut packet = Packet::empty();
            match packet.read(&mut self.input) {
                // A damaged packet, as a cover picture's or a tag's in the wrong place, costs its own moment only.
                Ok(()) if packet.stream() == self.stream => drop(self.decoder.send_packet(&packet)),
                Ok(()) => {}
                Err(ffmpeg::Error::Eof) => {
                    self.decoder.send_eof().context("flushing the sound's decoder")?;
                    while self.decoder.receive_frame(&mut decoded).is_ok() {
                        self.graph.get("in").context("the sound filter has no source")?.source().add(&decoded).context("filtering the sound")?;
                    }
                    self.graph.get("in").context("the sound filter has no source")?.source().flush().context("ending the sound")?;
                    self.drained = true;
                }
                Err(error) => return Err(error).context("reading the sound"),
            }
        }
    }
}

fn stereo(decoder: &ffmpeg::decoder::Audio, time_base: ffmpeg::Rational, rate: u32) -> Result<filter::Graph> {
    let args = format!(
        "time_base={time_base}:sample_rate={}:sample_fmt={}:channel_layout=0x{:x}",
        decoder.rate(),
        decoder.format().name(),
        decoder.channel_layout().bits(),
    );
    // Recorded: WE plays one channel on both sides, twice as loud as it would two. libswresample would take 3 dB off it.
    let sides = if decoder.channels() == 1 { "pan=stereo|c0=2*c0|c1=2*c0," } else { "" };
    let mut graph = filter::Graph::new();
    graph.add(&filter::find("abuffer").context("libavfilter has no `abuffer`")?, "in", &args).context("adding the sound's source")?;
    graph.add(&filter::find("abuffersink").context("libavfilter has no `abuffersink`")?, "out", "").context("adding the sound's sink")?;
    graph
        .output("in", 0)
        .and_then(|parser| parser.input("out", 0))
        .and_then(|parser| parser.parse(&format!("{sides}aresample={rate},aformat=sample_fmts=flt:channel_layouts=stereo")))
        .context("describing the sound filter")?;
    graph.validate().context("configuring the sound filter")?;
    Ok(graph)
}

/// A whole file in memory, for `SIMULATE_AUDIO`.
pub struct Sound {
    pub rate: u32,
    samples: Vec<Sample>,
}

impl Sound {
    pub fn read(path: &Path) -> Result<Self> {
        let mut reader = Reader::open(&Source::File(path.to_path_buf()), 48_000)?;
        let mut samples = Vec::new();
        while let Some(more) = reader.next()? {
            samples.extend(more);
        }
        Ok(Sound { rate: 48_000, samples })
    }

    /// The `count` samples up to `time`.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss, reason = "a moment of a sound file")]
    pub fn before(&self, time: f32, count: usize) -> &[Sample] {
        let end = (time.max(0.0) * self.rate as f32) as usize;
        self.samples.get(end.saturating_sub(count)..end.min(self.samples.len())).unwrap_or_default()
    }
}

/// What a sound layer goes through its files by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// In turn, over and over.
    Loop,
    /// Any of them, after a pause of so many seconds, at least and at most.
    Random(f32, f32),
    /// Once.
    Single,
}

/// A sound layer.
pub struct Track {
    pub files: Vec<Source>,
    pub order: Order,
    /// How many seconds a round takes when something else says so: a video's sound starts over with its picture, though the one
    /// be 0.2 s longer than the other (3484308428).
    pub period: Option<f64>,
}

/// What a sound layer should be doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wish {
    /// From 0 to 1, and as loud as its square, as WE's are (recorded).
    pub volume: f32,
    pub state: State,
    /// How often a script has started it from the top.
    pub starts: u32,
    /// Where the picture is that it belongs to, in seconds: a video's sound follows its picture.
    pub at: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    Plays,
    Waits,
    Stopped,
}

struct Playing {
    track: Track,
    /// What is playing; `None` before the next file starts.
    reader: Option<Reader>,
    /// What is decoded and not yet heard, and how far into it we are.
    ready: Vec<Sample>,
    at: usize,
    /// Which file comes next, how many samples of quiet come first, and whether the last one is over.
    next: usize,
    pause: usize,
    over: bool,
    /// How many samples of this round are gone, when `Track::period` counts them.
    round: usize,
    volume: f32,
    starts: u32,
    /// How many samples ago it was last brought to its picture.
    settled: usize,
}

/// How far a video's sound may be from its picture, and how many seconds it is left alone after being brought to it.
const APART: f64 = 0.06;
const SETTLE: f64 = 2.0;

/// Adds the tracks up.
struct Mixer {
    tracks: Vec<Playing>,
    rate: u32,
}

/// The largest step of volume from one sample to the next: from nothing to full in 10 ms, so that no change clicks.
const FADE: f32 = 1.0 / 480.0;

impl Mixer {
    fn new(tracks: Vec<Track>, rate: u32) -> Self {
        let start = |track: Track| {
            let mut playing =
                Playing { track, reader: None, ready: Vec::new(), at: 0, next: 0, pause: 0, over: false, round: 0, volume: 0.0, starts: 0, settled: usize::MAX };
            playing.pick(&mut rand::rng());
            playing
        };
        Mixer { tracks: tracks.into_iter().map(start).collect(), rate }
    }

    /// Another output took over: a file goes on from its start, which is as near as we get.
    #[cfg_attr(not(windows), expect(dead_code, reason = "nothing plays there yet"))]
    fn set_rate(&mut self, rate: u32) {
        self.rate = rate;
        for playing in &mut self.tracks {
            playing.reader = None;
            playing.ready.clear();
            (playing.at, playing.round, playing.settled) = (0, 0, usize::MAX);
        }
    }

    /// Add the next `out.len()` samples of every track to `out`.
    fn mix(&mut self, wishes: &[Wish], out: &mut [Sample]) {
        for (playing, wish) in self.tracks.iter_mut().zip(wishes) {
            if playing.starts != wish.starts || wish.state == State::Stopped {
                playing.starts = wish.starts;
                playing.rewind();
            }
            if let Some(at) = wish.at.filter(|_| wish.state == State::Plays) {
                playing.follow(at, self.rate);
            }
            playing.settled = playing.settled.saturating_add(out.len());
            let to = if wish.state == State::Plays { wish.volume.clamp(0.0, 1.0).powi(2) } else { 0.0 };
            for sample in &mut *out {
                playing.volume += (to - playing.volume).clamp(-FADE, FADE);
                // Paused, it stays where it is once it has faded out.
                if wish.state != State::Plays && playing.volume <= 0.0 {
                    break;
                }
                let Some(own) = playing.sample(self.rate) else { break };
                sample[0] += own[0] * playing.volume;
                sample[1] += own[1] * playing.volume;
            }
        }
    }
}

impl Playing {
    fn rewind(&mut self) {
        self.reader = None;
        self.ready.clear();
        (self.at, self.next, self.pause, self.over, self.round) = (0, 0, 0, false, 0);
        self.pick(&mut rand::rng());
    }

    /// Go to where the picture is, `at` seconds in, if that is another place.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss, reason = "moments of a film in samples")]
    fn follow(&mut self, at: f64, rate: u32) {
        let (Some(period), Some(source)) = (self.track.period, self.track.files.first()) else { return };
        let rate_f = f64::from(rate);
        let at = at.rem_euclid(period);
        let apart = (at - self.round as f64 / rate_f).abs().rem_euclid(period);
        if apart.min(period - apart) < APART || (self.settled as f64) < SETTLE * rate_f {
            return;
        }
        // Past the end of a sound shorter than its picture there is quiet, as `sample` finds out.
        if let Ok((reader, ready)) = Reader::open_at(source, rate, at) {
            (self.reader, self.ready, self.at) = (Some(reader), ready, 0);
            (self.round, self.pause, self.over, self.volume) = ((at * rate_f) as usize, 0, false, 0.0);
        }
        self.settled = 0;
    }

    /// Which file a random layer plays next.
    fn pick(&mut self, rng: &mut impl Rng) {
        if matches!(self.track.order, Order::Random(..)) && !self.track.files.is_empty() {
            self.next = rng.random_range(0..self.track.files.len());
        }
    }

    fn sample(&mut self, rate: u32) -> Option<Sample> {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a film's length in samples")]
        let length = self.track.period.map(|period| ((period * f64::from(rate)) as usize).max(1));
        if let Some(length) = length {
            if self.round >= length {
                self.rewind();
            }
            self.round += 1;
        }
        if self.pause > 0 {
            self.pause -= 1;
            return Some([0.0; 2]);
        }
        // A file that will not play is passed over; when none will, the layer is done.
        let mut failed = 0;
        while self.at >= self.ready.len() {
            if self.over || self.track.files.is_empty() || failed >= self.track.files.len() {
                self.over = true;
                return None;
            }
            let reader = match self.reader.take() {
                Some(reader) => Ok(reader),
                None => Reader::open(&self.track.files[self.next % self.track.files.len()], rate),
            };
            match reader.and_then(|mut reader| Ok((reader.next()?, reader))) {
                Ok((Some(more), reader)) => {
                    (self.ready, self.at) = (more, 0);
                    self.reader = Some(reader);
                }
                ended => {
                    failed += usize::from(ended.is_err());
                    self.turn_over(rate);
                    if let Some(length) = length {
                        self.pause = (length + 1).saturating_sub(self.round);
                    }
                    if self.pause > 0 {
                        self.ready.clear();
                        self.at = 0;
                        return Some([0.0; 2]);
                    }
                }
            }
        }
        self.at += 1;
        self.ready.get(self.at - 1).copied()
    }

    /// A file has ended.
    fn turn_over(&mut self, rate: u32) {
        self.next += 1;
        match self.track.order {
            Order::Loop => {}
            Order::Single => self.over = self.next >= self.track.files.len(),
            Order::Random(least, most) => {
                let mut rng = rand::rng();
                self.pick(&mut rng);
                let seconds = least + (most - least).max(0.0) * rng.random::<f32>();
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss, reason = "a pause of some seconds")]
                let pause = (seconds.clamp(0.0, 3600.0) * rate as f32) as usize;
                self.pause = pause;
            }
        }
    }
}

#[cfg(windows)]
pub use output::Player;

/// The machine's default output.
#[cfg(windows)]
pub mod device {
    use windows::Win32::Media::Audio::{
        AUDCLNT_SHAREMODE, IAudioClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX, eConsole, eRender,
    };
    use windows::Win32::System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree};
    use windows::core::{Interface, Result};

    /// How long a buffer is asked for, in 100 ns units.
    const BUFFER: i64 = 1_000_000;

    pub struct Output {
        enumerator: IMMDeviceEnumerator,
        client: IAudioClient,
        id: String,
        pub rate: u32,
        /// Floats a sample; Windows mixes in nothing else.
        channels: usize,
        format: *mut WAVEFORMATEX,
    }

    impl Output {
        pub fn current() -> Result<Self> {
            unsafe {
                CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
                let enumerator: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
                let device = enumerator.GetDefaultAudioEndpoint(eRender, eConsole)?;
                let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
                let format = client.GetMixFormat()?;
                let WAVEFORMATEX { nSamplesPerSec: rate, nChannels: channels, .. } = *format;
                Ok(Output { id: name(&device)?, enumerator, client, rate, channels: usize::from(channels).max(1), format })
            }
        }

        /// Start the stream and get what it is used through. `first` is called just before, with the buffer's length.
        pub fn start<T: Interface>(&self, mode: AUDCLNT_SHAREMODE, flags: u32, first: impl FnOnce(u32) -> Result<()>) -> Result<T> {
            unsafe {
                self.client.Initialize(mode, flags, BUFFER, 0, self.format, None)?;
                let service = self.client.GetService()?;
                first(self.client.GetBufferSize()?)?;
                self.client.Start()?;
                Ok(service)
            }
        }

        /// How many samples of the buffer have not been played.
        pub fn queued(&self) -> Result<u32> {
            unsafe { self.client.GetCurrentPadding() }
        }

        /// Whether this is still the default output.
        pub fn is_current(&self) -> bool {
            let now = unsafe { self.enumerator.GetDefaultAudioEndpoint(eRender, eConsole) };
            now.and_then(|device| name(&device)).is_ok_and(|id| id == self.id)
        }

        /// # Safety
        /// `data` must hold `frames` samples of this output's format.
        #[expect(clippy::cast_ptr_alignment, reason = "Windows hands out buffers aligned for the samples in them")]
        pub unsafe fn read(&self, data: *const u8, frames: usize) -> Vec<[f32; 2]> {
            let floats = unsafe { std::slice::from_raw_parts(data.cast::<f32>(), frames * self.channels) };
            floats.chunks_exact(self.channels).map(|sample| [sample[0], sample[1.min(self.channels - 1)]]).collect()
        }

        /// # Safety
        /// `data` must have room for `samples` in this output's format.
        #[expect(clippy::cast_ptr_alignment, reason = "Windows hands out buffers aligned for the samples in them")]
        pub unsafe fn write(&self, data: *mut u8, samples: &[[f32; 2]]) {
            let floats = unsafe { std::slice::from_raw_parts_mut(data.cast::<f32>(), samples.len() * self.channels) };
            floats.fill(0.0);
            for (to, &[left, right]) in floats.chunks_exact_mut(self.channels).zip(samples) {
                if let [first, second, ..] = to {
                    (*first, *second) = (left, right);
                } else {
                    to[0] = f32::midpoint(left, right);
                }
            }
        }
    }

    impl Drop for Output {
        fn drop(&mut self) {
            unsafe {
                // It fails only if the stream never started.
                let _ = self.client.Stop();
                CoTaskMemFree(Some(self.format.cast()));
            }
        }
    }

    fn name(device: &IMMDevice) -> Result<String> {
        unsafe {
            let id = device.GetId()?;
            let name = id.to_string();
            CoTaskMemFree(Some(id.0.cast()));
            Ok(name.unwrap_or_default())
        }
    }
}

#[cfg(windows)]
mod output {
    use std::sync::{Arc, Mutex, PoisonError, Weak};
    use std::time::{Duration, Instant};

    use windows::Win32::Media::Audio::{AUDCLNT_SHAREMODE_SHARED, IAudioRenderClient};
    use windows::core::Result;

    use super::{Mixer, Track, Wish, device::Output};

    const EVERY: Duration = Duration::from_millis(10);
    const LOOK: Duration = Duration::from_secs(2);

    /// Plays a scene's sound layers from a thread of its own, for as long as it is kept.
    pub struct Player(Arc<Mutex<Told>>);

    /// What is wished for, and since when.
    type Told = (Vec<Wish>, Instant);

    impl Player {
        pub fn new(tracks: Vec<Track>, wishes: Vec<Wish>) -> Option<Self> {
            let wishes = Arc::new(Mutex::new((wishes, Instant::now())));
            let told = Arc::downgrade(&wishes);
            let play = move || {
                let mut mixer = Mixer::new(tracks, 0);
                while told.strong_count() > 0 {
                    // An output unplugged, or none there: look again.
                    let _ = play(&told, &mut mixer);
                    std::thread::sleep(LOOK / 4);
                }
            };
            std::thread::Builder::new().name("audio out".to_string()).spawn(play).ok().map(|_| Player(wishes))
        }

        pub fn wish(&self, wishes: Vec<Wish>) {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) = (wishes, Instant::now());
        }
    }

    /// Play on what is the default output now, until it is not or the player is gone.
    fn play(told: &Weak<Mutex<Told>>, mixer: &mut Mixer) -> Result<()> {
        let output = Output::current()?;
        if mixer.rate != output.rate {
            mixer.set_rate(output.rate);
        }
        let mut length = 0;
        let render: IAudioRenderClient = output.start(AUDCLNT_SHAREMODE_SHARED, 0, |frames| {
            length = frames;
            Ok(())
        })?;
        let mut looked = Instant::now();
        while let Some(wishes) = told.upgrade() {
            let (mut wishes, since) = wishes.lock().unwrap_or_else(PoisonError::into_inner).clone();
            let queued = output.queued()?;
            // What is written now is heard after what is queued.
            let later = since.elapsed().as_secs_f64() + f64::from(queued) / f64::from(output.rate);
            for at in wishes.iter_mut().filter_map(|wish| wish.at.as_mut()) {
                *at += later;
            }
            let room = length.saturating_sub(queued);
            if room > 0 {
                let mut samples = vec![[0.0; 2]; room as usize];
                mixer.mix(&wishes, &mut samples);
                unsafe {
                    output.write(render.GetBuffer(room)?, &samples);
                    render.ReleaseBuffer(room, 0)?;
                }
            }
            std::thread::sleep(EVERY);
            if looked.elapsed() > LOOK {
                looked = Instant::now();
                if !output.is_current() {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

#[cfg(not(windows))]
pub struct Player;

#[cfg(not(windows))]
impl Player {
    /// Nothing plays it here yet.
    pub fn new(_: Vec<Track>, _: Vec<Wish>) -> Option<Self> {
        None
    }

    #[expect(clippy::unused_self, reason = "there never is one")]
    pub fn wish(&self, _: Vec<Wish>) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mono WAV of `count` samples that play at one value.
    fn wav(value: f32, count: u32, rate: u32) -> Source {
        #[expect(clippy::cast_possible_truncation, reason = "a 16-bit sample")]
        let sample = ((value / 2.0 * 32_767.0) as i16).to_le_bytes();
        let mut file = b"RIFF".to_vec();
        file.extend((36 + count * 2).to_le_bytes());
        file.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        file.extend(rate.to_le_bytes());
        file.extend((rate * 2).to_le_bytes());
        file.extend(b"\x02\0\x10\0data");
        file.extend((count * 2).to_le_bytes());
        file.extend((0..count).flat_map(|_| sample));
        Source::Held(file.into())
    }

    const FULL: Wish = Wish { volume: 1.0, state: State::Plays, starts: 0, at: None };

    fn mix(mixer: &mut Mixer, wish: Wish, count: usize) -> Vec<Sample> {
        let mut out = vec![[0.0; 2]; count];
        mixer.mix(&[wish], &mut out);
        out
    }

    #[test]
    fn files_follow_one_another_and_come_round() {
        let files = vec![wav(0.25, 4800, 48_000), wav(0.5, 4800, 48_000)];
        let mut mixer = Mixer::new(vec![Track { files, order: Order::Loop, period: None }], 48_000);
        let out = mix(&mut mixer, FULL, 14_400);
        let near = |at: usize, value: f32| assert!((out[at][0] - value).abs() < 0.01 && (out[at][1] - out[at][0]).abs() < 1e-6, "{at}: {:?}", out[at]);
        near(2400, 0.25);
        near(7200, 0.5);
        near(12_000, 0.25);
    }

    /// Recorded: at half its volume a layer is a quarter as loud.
    #[test]
    fn loudness_is_the_square_of_the_volume() {
        let mut mixer = Mixer::new(vec![Track { files: vec![wav(0.8, 4800, 48_000)], order: Order::Loop, period: None }], 48_000);
        assert!((mix(&mut mixer, Wish { volume: 0.5, ..FULL }, 2400)[2000][0] - 0.2).abs() < 0.01);
    }

    #[test]
    fn a_films_sound_starts_over_with_its_picture() {
        let around = |period: f64| {
            let files = vec![wav(0.5, 4800, 48_000)];
            let mut mixer = Mixer::new(vec![Track { files, order: Order::Loop, period: Some(period) }], 48_000);
            let out = mix(&mut mixer, FULL, 14_400);
            [4700, 4900, 6100, 7100, 7300].map(|at| out[at][0] > 0.4)
        };
        // 0.1 s of sound in 0.15 s of film, and in 0.05 s.
        assert_eq!(around(0.15), [true, false, false, false, true]);
        assert_eq!(around(0.05), [true; 5]);
    }

    /// A film whose sound is quiet for its first half, asked for from there on.
    #[test]
    fn a_films_sound_goes_where_its_picture_is() {
        let mut file = match wav(0.5, 48_000, 48_000) {
            Source::Held(bytes) => bytes.to_vec(),
            Source::File(_) => Vec::new(),
        };
        file[44..44 + 48_000].fill(0);
        let mut mixer = Mixer::new(vec![Track { files: vec![Source::Held(file.into())], order: Order::Loop, period: Some(1.0) }], 48_000);
        let out = mix(&mut mixer, Wish { at: Some(7.4), ..FULL }, 9600);
        assert!(out[4700][0] == 0.0 && out[4900][0] > 0.4, "{:?} {:?}", out[4700], out[4900]);
        // A little apart is let be.
        assert!(mix(&mut mixer, Wish { at: Some(7.64), ..FULL }, 4800)[0][0] > 0.4);
    }

    #[test]
    fn a_single_sound_ends_and_a_script_starts_it_again() {
        let mut mixer = Mixer::new(vec![Track { files: vec![wav(0.5, 4800, 48_000)], order: Order::Single, period: None }], 48_000);
        assert!(mix(&mut mixer, FULL, 9600)[2400][0] > 0.49);
        assert!(mix(&mut mixer, FULL, 100).iter().all(|sample| sample[0] == 0.0));
        assert!(mix(&mut mixer, Wish { starts: 1, ..FULL }, 2400)[2000][0] > 0.49);
    }

    /// It fades instead of clicking, and goes on where it was.
    #[test]
    fn waiting_holds_the_place() {
        let files = vec![wav(0.25, 4800, 48_000), wav(0.5, 4800, 48_000)];
        let mut mixer = Mixer::new(vec![Track { files, order: Order::Loop, period: None }], 48_000);
        mix(&mut mixer, FULL, 2400);
        let fading = mix(&mut mixer, Wish { state: State::Waits, ..FULL }, 48_000);
        assert!(fading[100][0] > 0.1 && fading[600][0] == 0.0);
        assert!((mix(&mut mixer, FULL, 1200)[1000][0] - 0.25).abs() < 0.01);
    }

    #[test]
    fn a_file_is_brought_to_the_outputs_rate() {
        let mut reader = Reader::open(&wav(0.5, 44_100, 44_100), 48_000).expect("a reader");
        let mut count = 0;
        while let Some(more) = reader.next().expect("sound") {
            count += more.len();
        }
        assert!((47_900..=48_100).contains(&count), "{count}");
    }

    #[test]
    fn what_will_not_play_is_passed_over() {
        let files = vec![Source::Held((*b"no sound at all").into()), wav(0.5, 4800, 48_000)];
        let mut mixer = Mixer::new(vec![Track { files, order: Order::Loop, period: None }], 48_000);
        assert!(mix(&mut mixer, FULL, 2400)[2000][0] > 0.49);
        let mut broken = Mixer::new(vec![Track { files: vec![Source::Held((*b"nor here").into())], order: Order::Loop, period: None }], 48_000);
        assert!(mix(&mut broken, FULL, 10).iter().all(|sample| sample[0] == 0.0));
    }
}
