//! What the machine is playing, as Wallpaper Engine tells it to a wallpaper: 64 bands a side, each from 0 to 1.
//!
//! 73 of a library's 110 scenes ask, in shaders (`g_AudioSpectrum16Left` and its kin), in scripts
//! (`engine.registerAudioBuffers`) or in particles (`audioprocessingmode`). WE does not say how it gets its numbers; these
//! were measured by playing it known tones (plan.md §4.48).

use std::path::Path;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

/// How many bands a side the finest spectrum has; the coarser ones are made of it.
pub const BANDS: usize = 64;
/// The distance between two lines of the spectrum, in Hz: 44,100 / 1920.
const LINE: f32 = 22.968_75;
/// How many lines the bands share out, up to 14.7 kHz.
const LINES: usize = 640;
/// How much sound one spectrum is taken of, in seconds, and faded in no window: 1280 samples of 44,100 a second.
const BLOCK: f32 = 1280.0 / 44_100.0;
/// How loud a line is said to be, by its number: treble is made up for. In between it goes by the logarithm.
const WEIGHTS: [(f32, f32); 16] = [
    (1.0, 1.0),
    (6.0, 1.015),
    (10.0, 1.082),
    (15.0, 1.23),
    (21.0, 1.44),
    (30.0, 1.81),
    (41.0, 2.36),
    (53.0, 2.97),
    (75.0, 4.06),
    (105.0, 5.64),
    (147.0, 7.95),
    (190.0, 9.9),
    (225.0, 11.5),
    (290.0, 14.6),
    (522.0, 23.0),
    (640.0, 26.0),
];
/// A full-scale bass tone, in the numbers below: at WE's own default input volume.
const GAIN: f32 = 2.42;
/// Everything is given as a share of a third of the loudest line lately. That share's bounds, how much of it is given up in a
/// second of less, and how fast it follows something louder.
const QUIETEST: f32 = 0.001;
const LOUDEST: f32 = 1.0;
const RELEASE: f32 = 0.5;
const ATTACK: f32 = 20.0;
/// Below this nothing is playing, and the next sound finds the loudness at its most.
const SILENCE: f32 = 4e-4;
/// How long a band takes to come within a third of where it is going, in seconds.
const EASE: f32 = 0.05;

/// One moment's spectrum.
#[derive(Clone, Debug, PartialEq)]
pub struct Levels {
    /// The left side's bands, and the right one's.
    pub sides: [[f32; BANDS]; 2],
}

impl Default for Levels {
    fn default() -> Self {
        Levels { sides: [[0.0; BANDS]; 2] }
    }
}

impl Levels {
    /// One side in `count` bands, 16, 32 or 64: each is the loudest of those it is made of.
    pub fn bands(&self, side: usize, count: usize) -> Vec<f32> {
        self.sides[side].chunks(BANDS / count.clamp(1, BANDS)).map(|chunk| chunk.iter().copied().fold(0.0, f32::max)).collect()
    }
}

/// The lines each band is the loudest of. One a line at first; from the thirtieth they widen by the fourth power.
fn shares() -> [(usize, usize); BANDS] {
    let mut from = 1;
    std::array::from_fn(|band| {
        let (Ok(nth), Ok(all)) = (u64::try_from(band + 1), u64::try_from(BANDS)) else { return (from, from) };
        let wide = usize::try_from((640 * nth.pow(4)).div_ceil(all.pow(4))).unwrap_or(LINES);
        let to = wide.max(band + 1);
        (std::mem::replace(&mut from, to + 1), to)
    })
}

#[expect(clippy::cast_precision_loss, reason = "a line's number, at most 640")]
fn weight(line: usize) -> f32 {
    let line = line as f32;
    let after = WEIGHTS.iter().position(|&(at, _)| at >= line).unwrap_or(WEIGHTS.len() - 1).max(1);
    let ((from, low), (to, high)) = (WEIGHTS[after - 1], WEIGHTS[after]);
    low + (high - low) * ((line / from).ln() / (to / from).ln()).clamp(0.0, 1.0)
}

/// Turns sound into `Levels`, a frame at a time.
struct Analyser {
    fft: Arc<dyn Fft<f32>>,
    /// How many samples one spectrum is taken of, at the sound's own rate.
    block: usize,
    lines: Vec<Complex32>,
    scratch: Vec<Complex32>,
    shares: [(usize, usize); BANDS],
    weights: Vec<f32>,
    /// A third of the loudest lately; before the first sound it is waiting at its most.
    loudness: f32,
    waiting: bool,
    levels: Levels,
}

impl Analyser {
    #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a sample rate and lengths made of it")]
    fn new(rate: u32) -> Self {
        let rate = rate as f32;
        let fft = FftPlanner::new().plan_fft_forward(((rate / LINE).round() as usize).max(2 * LINES + 2));
        Analyser {
            block: ((rate * BLOCK).round() as usize).clamp(1, fft.len()),
            lines: vec![Complex32::default(); fft.len()],
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
            shares: shares(),
            weights: (0..=LINES).map(|line| if line == 0 { 0.0 } else { weight(line) }).collect(),
            loudness: LOUDEST,
            waiting: true,
            levels: Levels::default(),
        }
    }

    /// `dt` seconds on, with `block` the sound up to now.
    fn hear(&mut self, block: &[[f32; 2]], dt: f32) {
        let less = (self.loudness - RELEASE * dt).max(QUIETEST);
        if block.iter().flatten().all(|sample| sample.abs() < 1e-7) {
            // Not faded: gone.
            self.levels = Levels::default();
            if !self.waiting {
                self.loudness = less;
                self.waiting = less <= QUIETEST;
            }
            return;
        }
        let sides = self.spectrum(block);
        let peak = sides.iter().flatten().copied().fold(0.0, f32::max);
        let ease = 1.0 - (-dt / EASE).exp();
        for (now, to) in self.levels.sides.iter_mut().flatten().zip(sides.iter().flatten()) {
            *now += ((to / self.loudness).min(1.0) - *now) * ease;
        }
        // The first sound after a silence still meets the loudness that the silence left, and shows for a moment.
        let new = if std::mem::take(&mut self.waiting) { LOUDEST } else { self.loudness };
        let third = (peak / 3.0).clamp(QUIETEST, LOUDEST);
        self.loudness = if third > new { new + (third - new) * (ATTACK * dt).min(1.0) } else { third.max(new - RELEASE * dt) };
        if peak < SILENCE && self.loudness <= QUIETEST {
            self.waiting = true;
        }
    }

    /// The bands of `block`, both sides, before they are compared with what came before.
    #[expect(clippy::cast_precision_loss, reason = "a block of some thousand samples")]
    fn spectrum(&mut self, block: &[[f32; 2]]) -> [[f32; BANDS]; 2] {
        // Two real signals go through one transform, and come apart by symmetry.
        self.lines.fill(Complex32::default());
        for (line, &[left, right]) in self.lines.iter_mut().zip(block) {
            *line = Complex32::new(left, right);
        }
        self.fft.process_with_scratch(&mut self.lines, &mut self.scratch);
        let (n, scale) = (self.lines.len(), GAIN * 2.0 / self.block as f32);
        let loud = |line: usize| {
            let (a, b) = (self.lines[line], self.lines[n - line].conj());
            [(a + b).norm() / 2.0, (a - b).norm() / 2.0].map(|size| size * scale * self.weights[line])
        };
        let mut sides = [[0.0_f32; BANDS]; 2];
        for (band, &(from, to)) in self.shares.iter().enumerate() {
            for line in from..=to.min(LINES) {
                for (side, size) in sides.iter_mut().zip(loud(line)) {
                    side[band] = side[band].max(size);
                }
            }
        }
        sides
    }
}

/// Where the sound comes from.
enum Source {
    #[cfg(windows)]
    Machine(loopback::Loopback),
    /// `SIMULATE_AUDIO`: a file, playing from the scene's first moment.
    Pinned(crate::sound::Sound),
}

/// Listens for one scene.
pub struct Ear {
    source: Source,
    analyser: Option<(u32, Analyser)>,
    clock: f32,
    levels: Levels,
}

impl Ear {
    /// What to listen to: `SIMULATE_AUDIO`'s file, nothing if that is `off` or this is a dump, or else the machine.
    pub fn open() -> Option<Self> {
        let source = match std::env::var("SIMULATE_AUDIO") {
            Ok(off) if off == "off" => return None,
            Ok(file) => match crate::sound::Sound::read(Path::new(&file)) {
                Ok(sound) => Source::Pinned(sound),
                Err(error) => {
                    eprintln!("  SIMULATE_AUDIO: {error:#}");
                    return None;
                }
            },
            Err(_) if std::env::var_os("SIMULATE_DUMP").is_some() => return None,
            Err(_) => machine()?,
        };
        Some(Ear { source, analyser: None, clock: 0.0, levels: Levels::default() })
    }

    /// The spectrum at the scene's `time`, or `None` if it is what it last was.
    pub fn listen(&mut self, time: f32) -> Option<&Levels> {
        let dt = time - self.clock;
        if dt <= 0.0 {
            return None;
        }
        // Only a file can be gone back into, for a dump that starts in the middle.
        let steps = if matches!(self.source, Source::Pinned(_)) { (dt * 60.0).ceil().clamp(1.0, 36_000.0) } else { 1.0 };
        for _ in 0..whole(steps) {
            self.clock += dt / steps;
            self.step(dt / steps);
        }
        let now = self.analyser.as_ref().map(|(_, analyser)| &analyser.levels)?;
        if *now == self.levels {
            return None;
        }
        self.levels.clone_from(now);
        Some(&self.levels)
    }

    /// The spectrum as `listen` last found it.
    #[cfg_attr(not(windows), expect(dead_code, reason = "for web wallpapers, which play on Windows"))]
    pub fn levels(&self) -> &Levels {
        &self.levels
    }

    fn step(&mut self, dt: f32) {
        let rate = match &self.source {
            #[cfg(windows)]
            Source::Machine(machine) => machine.rate(),
            Source::Pinned(sound) => sound.rate,
        };
        if self.analyser.as_ref().is_none_or(|(at, _)| *at != rate) {
            self.analyser = Some((rate, Analyser::new(rate)));
        }
        let Some((_, analyser)) = &mut self.analyser else { return };
        match &self.source {
            #[cfg(windows)]
            Source::Machine(machine) => analyser.hear(&machine.last(analyser.block), dt),
            Source::Pinned(sound) => analyser.hear(sound.before(self.clock, analyser.block), dt),
        }
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "clamped to a few thousand by its caller")]
fn whole(steps: f32) -> u32 {
    steps as u32
}

#[cfg(windows)]
#[expect(clippy::unnecessary_wraps, reason = "elsewhere there is none")]
fn machine() -> Option<Source> {
    Some(Source::Machine(loopback::Loopback::open()))
}

#[cfg(not(windows))]
fn machine() -> Option<Source> {
    None
}

/// The default output, listened in on. It is what WE hears, the wallpaper's own music included.
#[cfg(windows)]
mod loopback {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex, PoisonError, Weak};
    use std::time::{Duration, Instant};

    use windows::Win32::Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, IAudioCaptureClient,
    };
    use windows::core::Result;

    use crate::sound::device;

    /// How much is kept: a slow frame still finds its last 29 ms.
    const KEPT: usize = 1 << 14;
    /// Packets come every 10 ms while anything plays, and not at all when nothing does.
    const GONE: Duration = Duration::from_millis(60);
    const EVERY: Duration = Duration::from_millis(5);
    /// How often to see whether the default output has become another one, and to try again without any.
    const LOOK: Duration = Duration::from_secs(2);

    struct Heard {
        rate: u32,
        samples: VecDeque<[f32; 2]>,
        latest: Instant,
    }

    pub(super) struct Loopback(Arc<Mutex<Heard>>);

    impl Loopback {
        pub(super) fn open() -> Self {
            let heard = Arc::new(Mutex::new(Heard { rate: 48_000, samples: VecDeque::new(), latest: Instant::now() }));
            let to = Arc::downgrade(&heard);
            let spawned = std::thread::Builder::new().name("audio in".to_string()).spawn(move || {
                // It ends with its listener. An error is an output unplugged, or none there: look again.
                while to.strong_count() > 0 {
                    let _ = record(&to);
                    std::thread::sleep(LOOK);
                }
            });
            if let Err(error) = spawned {
                eprintln!("  not listening to the machine: {error}");
            }
            Loopback(heard)
        }

        pub(super) fn rate(&self) -> u32 {
            self.0.lock().unwrap_or_else(PoisonError::into_inner).rate
        }

        /// The last `count` samples; none if nothing is playing.
        pub(super) fn last(&self, count: usize) -> Vec<[f32; 2]> {
            let heard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            if heard.latest.elapsed() > GONE {
                return Vec::new();
            }
            heard.samples.iter().skip(heard.samples.len().saturating_sub(count)).copied().collect()
        }
    }

    /// Listen to what is the default output now, until it is not or nobody wants to know.
    fn record(to: &Weak<Mutex<Heard>>) -> Result<()> {
        let output = device::Output::current()?;
        let capture: IAudioCaptureClient = output.start(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, |_| Ok(()))?;
        let mut looked = Instant::now();
        while to.strong_count() > 0 {
            while unsafe { capture.GetNextPacketSize() }? > 0 {
                let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0, 0);
                unsafe { capture.GetBuffer(&raw mut data, &raw mut frames, &raw mut flags, None, None) }?;
                let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0.cast_unsigned() != 0;
                let samples = if silent { vec![[0.0; 2]; frames as usize] } else { unsafe { output.read(data, frames as usize) } };
                unsafe { capture.ReleaseBuffer(frames) }?;
                let Some(heard) = to.upgrade() else { return Ok(()) };
                let mut heard = heard.lock().unwrap_or_else(PoisonError::into_inner);
                heard.rate = output.rate;
                heard.latest = Instant::now();
                heard.samples.extend(samples);
                let over = heard.samples.len().saturating_sub(KEPT);
                heard.samples.drain(..over);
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

/// Whether a shader's uniform is one of the spectra: which side, and in how many bands.
pub fn spectrum_uniform(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("g_AudioSpectrum")?;
    let rest = rest.strip_suffix("[0]").unwrap_or(rest);
    let (count, side) = rest.strip_suffix("Left").map(|count| (count, 0)).or_else(|| Some((rest.strip_suffix("Right")?, 1)))?;
    count.parse().ok().filter(|count| [16, 32, 64].contains(count)).map(|count| (side, count))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    /// `seconds` of one tone on each side, `(Hz, amplitude)`.
    #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a few seconds of samples")]
    fn tones(sides: [(f32, f32); 2], seconds: f32) -> Vec<[f32; 2]> {
        let wave = |(hz, loud): (f32, f32), at: usize| loud * (std::f32::consts::TAU * hz * (at % RATE as usize) as f32 / RATE as f32).sin();
        (0..(seconds * RATE as f32) as usize).map(|at| sides.map(|side| wave(side, at))).collect()
    }

    /// Play it at 60 frames a second.
    fn play(analyser: &mut Analyser, sound: &[[f32; 2]]) {
        for end in (800..=sound.len()).step_by(800) {
            analyser.hear(&sound[end.saturating_sub(analyser.block)..end], 1.0 / 60.0);
        }
    }

    fn loudest(levels: &Levels, side: usize) -> (usize, f32) {
        let bands = levels.sides[side].iter().copied().enumerate();
        bands.fold((0, 0.0), |best, band| if band.1 > best.1 { band } else { best })
    }

    /// Recorded: which of WE's 64 bands a tone comes out in.
    #[test]
    fn a_tone_comes_out_in_wes_band() {
        for (hz, band) in [(61.0, 2), (100.0, 3), (253.0, 10), (516.0, 21), (1048.0, 32), (1575.0, 36), (3546.0, 44), (7217.0, 53), (12_000.0, 60), (14_692.0, 63)] {
            let mut analyser = Analyser::new(RATE);
            play(&mut analyser, &tones([(hz, 0.05), (0.0, 0.0)], 0.2));
            assert_eq!(loudest(&analyser.levels, 0).0, band, "{hz} Hz");
            assert!(loudest(&analyser.levels, 1).1 < 1e-3, "the other side is quiet");
        }
        assert_eq!((shares()[0], shares()[29], shares()[63]), ((1, 1), (30, 31), (602, 640)));
    }

    /// Recorded: beside a 1 kHz tone, one of a tenth of its loudness shows at 0.30, one of a thirtieth at 0.10.
    #[test]
    fn a_band_is_a_share_of_a_third_of_the_loudest() {
        for (share, shown) in [(10.0, 0.302), (30.0, 0.102), (100.0, 0.030)] {
            let mut analyser = Analyser::new(RATE);
            play(&mut analyser, &tones([(1000.0, 0.1 / share), (1000.0, 0.1)], 3.0));
            let (_, left) = loudest(&analyser.levels, 0);
            assert!((left - shown).abs() < shown * 0.03, "{left} for {shown}");
        }
    }

    /// Recorded: what comes after a silence starts out small and takes two seconds to fill the scale, silence shows at once, and
    /// the first sound of all is no different.
    #[test]
    fn quiet_sound_fills_the_scale_in_two_seconds() {
        let mut analyser = Analyser::new(RATE);
        let quiet = tones([(1000.0, 0.001_023), (0.0, 0.0)], 2.5);
        for _ in 0..2 {
            play(&mut analyser, &quiet[..RATE as usize / 2]);
            let early = loudest(&analyser.levels, 0).1;
            assert!((0.005..0.009).contains(&early), "{early}");
            play(&mut analyser, &quiet);
            assert!(loudest(&analyser.levels, 0).1 > 0.98);
            play(&mut analyser, &vec![[0.0; 2]; 4000]);
            assert_eq!(analyser.levels, Levels::default());
            play(&mut analyser, &vec![[0.0; 2]; RATE as usize]);
        }
    }

    #[test]
    fn coarser_bands_are_the_loudest_of_the_finer() {
        let mut levels = Levels::default();
        (levels.sides[1][5], levels.sides[1][6]) = (0.4, 0.7);
        assert_eq!(levels.bands(1, 64)[5..7], [0.4, 0.7]);
        assert_eq!(levels.bands(1, 32)[2..4], [0.4, 0.7]);
        assert_eq!(levels.bands(1, 16)[1..3], [0.7, 0.0]);
        assert_eq!(spectrum_uniform("g_AudioSpectrum32Right[0]"), Some((1, 32)));
        assert_eq!(spectrum_uniform("g_AudioFrequencyMin"), None);
    }
}
