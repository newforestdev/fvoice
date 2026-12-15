use crate::runtime::*;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use sonora::{config::EchoCanceller, AudioProcessing, Config, StreamConfig};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        mpsc::{self, Receiver},
        Arc, Mutex,
    },
};
pub struct Resampler {
    step: f64,
    phase: f64,
    last: f32,
    started: bool,
}
impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        Self {
            step: from as f64 / to as f64,
            phase: 0.,
            last: 0.,
            started: false,
        }
    }
    pub fn push(&mut self, v: f32, mut emit: impl FnMut(f32)) {
        if !self.started {
            self.last = v;
            self.started = true;
            emit(v);
            self.phase = self.step;
            return;
        }
        while self.phase <= 1. {
            emit(self.last + (v - self.last) * self.phase as f32);
            self.phase += self.step
        }
        self.phase -= 1.;
        self.last = v;
    }
}
pub fn read(p: &Path, rate: u32) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(p)?;
    let s = r.spec();
    let a = match s.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        _ => r
            .samples::<i32>()
            .map(|x| x.map(|v| v as f32 / 2f32.powi(s.bits_per_sample as i32 - 1)))
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut res = Resampler::new(s.sample_rate, rate);
    let mut out = vec![];
    for frame in a.chunks_exact(s.channels as usize) {
        res.push(frame.iter().sum::<f32>() / s.channels as f32, |v| {
            out.push(v)
        });
    }
    ensure!(!out.is_empty(), "empty WAV");
    Ok(out)
}
pub fn writer(p: &Path) -> Result<hound::WavWriter<std::io::BufWriter<std::fs::File>>> {
    Ok(hound::WavWriter::create(
        p,
        hound::WavSpec {
            channels: 1,
            sample_rate: 24000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?)
}
#[derive(Default)]
pub struct Playback {
    pub queue: VecDeque<f32>,
    pub played: usize,
    pub underruns: usize,
    starved: bool,
    phase: f64,
}
impl Playback {
    pub fn flush(&mut self) {
        self.queue.clear();
        self.played = 0;
        self.phase = 0.;
        self.starved = false
    }
    fn render(&mut self, step: f64) -> f32 {
        if self.queue.is_empty() {
            if self.played > 0 && !self.starved {
                self.underruns += 1;
                self.starved = true
            }
            return 0.;
        }
        self.starved = false;
        let x = self.queue[0];
        let y = *self.queue.get(1).unwrap_or(&x);
        let out = x + (y - x) * self.phase as f32;
        self.phase += step;
        while self.phase >= 1. {
            if self.queue.pop_front().is_some() {
                self.played += 1
            }
            self.phase -= 1.;
        }
        out
    }
}
pub type Output = Arc<Mutex<Playback>>;
#[derive(Default)]
pub struct CaptureStats {
    pub dropped: AtomicUsize,
    pub high: AtomicUsize,
    queued: AtomicUsize,
    pub render_ns: AtomicUsize,
    pub capture_ns: AtomicUsize,
}
pub struct Live {
    pub stats: Arc<CaptureStats>,
    frames: Receiver<(std::time::Instant, [f32; 1280])>,
    pub output: Output,
    _input: cpal::Stream,
    _speaker: cpal::Stream,
}
fn device(input: bool, name: Option<&str>) -> Result<cpal::Device> {
    let h = cpal::default_host();
    if let Some(name) = name {
        let devices = if input {
            h.input_devices()?.collect::<Vec<_>>()
        } else {
            // CPAL 0.15 probes an input AudioUnit even for output-only
            // devices. Keep those candidates but reject input-only names.
            h.devices()?
                .filter(|d| {
                    !matches!(
                        d.default_output_config(),
                        Err(cpal::DefaultStreamConfigError::StreamTypeNotSupported)
                    )
                })
                .collect()
        };
        return devices
            .into_iter()
            .find(|d| d.name().is_ok_and(|n| n == name))
            .context("device not found");
    }
    if input {
        h.default_input_device()
    } else {
        h.default_output_device()
    }
    .context("no default device")
}
impl Live {
    /// Hand the bounded microphone queue to the inference worker.
    pub fn detach_input(
        &mut self,
    ) -> impl FnMut() -> Option<(std::time::Instant, [f32; 1280])> + Send + 'static {
        let receiver = std::mem::replace(&mut self.frames, mpsc::channel().1);
        let stats = self.stats.clone();
        move || {
            let frame = receiver.recv().ok()?;
            stats.queued.fetch_sub(1, Relaxed);
            Some(frame)
        }
    }
    pub fn receive(
        &self,
        timeout: std::time::Duration,
    ) -> std::result::Result<(std::time::Instant, [f32; 1280]), mpsc::RecvTimeoutError> {
        let frame = self.frames.recv_timeout(timeout)?;
        self.stats.queued.fetch_sub(1, Relaxed);
        Ok(frame)
    }
    pub fn open(
        mic: Option<&str>,
        speaker: Option<&str>,
        aec: bool,
        delay: i32,
        output: Output,
    ) -> Result<Self> {
        let m = device(true, mic)?;
        let s = device(false, speaker)?;
        eprintln!("Input {} / output {}", m.name()?, s.name()?);
        let mc = m.default_input_config()?;
        let sc = match s.default_output_config() {
            Ok(config) => config,
            // The output stream itself uses a render AudioUnit and can
            // negotiate stereo float PCM even when the input probe failed.
            Err(cpal::DefaultStreamConfigError::BackendSpecific { err })
                if err.description == "Invalid property value" =>
            {
                eprintln!("CoreAudio output format probe failed. Trying 48 kHz stereo.");
                cpal::SupportedStreamConfig::new(
                    2,
                    cpal::SampleRate(48000),
                    cpal::SupportedBufferSize::Unknown,
                    cpal::SampleFormat::F32,
                )
            }
            Err(err) => return Err(err.into()),
        };
        ensure!(
            mc.sample_format() == cpal::SampleFormat::F32
                && sc.sample_format() == cpal::SampleFormat::F32,
            "CoreAudio float32 required"
        );
        let mut ap = AudioProcessing::builder()
            .config(Config {
                echo_canceller: aec.then(EchoCanceller::default),
                ..Default::default()
            })
            .capture_config(StreamConfig::new(16000, 1))
            .render_config(StreamConfig::new(16000, 1))
            .build();
        ap.set_stream_delay_ms(delay)?;
        let (render, refs) = mpsc::sync_channel(32);
        let mut down = Resampler::new(sc.sample_rate().0, 16000);
        let step = 24000. / sc.sample_rate().0 as f64;
        let mut block = [0f32; 160];
        let mut j = 0;
        let stats = Arc::new(CaptureStats::default());
        let render_stats = stats.clone();
        let play = output.clone();
        let channels = sc.channels() as usize;
        let err = |e| eprintln!("CoreAudio {e}");
        let speaker = s.build_output_stream(
            &sc.config(),
            move |data: &mut [f32], _| {
                let start = std::time::Instant::now();
                let mut q = play.lock().unwrap();
                for f in data.chunks_mut(channels) {
                    let x = q.render(step);
                    f.fill(x);
                    if aec {
                        down.push(x, |v| {
                            block[j] = v;
                            j += 1;
                            if j == 160 {
                                let _ = render.try_send(block);
                                j = 0
                            }
                        })
                    }
                }
                render_stats
                    .render_ns
                    .fetch_add(start.elapsed().as_nanos() as usize, Relaxed);
            },
            err,
            None,
        )?;
        let mut res = Resampler::new(mc.sample_rate().0, 16000);
        let chans = mc.channels() as usize;
        let (tx, frames) = mpsc::sync_channel(8);
        let capture = stats.clone();
        let mut frame = [0f32; 1280];
        let mut pos = 0;
        // Before playback there is no speaker echo to subtract. Keep AEC
        // running for alignment, but pass the original microphone samples
        // through until render audio arrives, including a short echo tail.
        let mut echo_tail = 0usize;
        let input = m.build_input_stream(
            &mc.config(),
            move |data: &[f32], _| {
                let start = std::time::Instant::now();
                for f in data.chunks_exact(chans) {
                    res.push(f.iter().sum::<f32>() / chans as f32, |x| {
                        frame[pos] = x;
                        pos += 1;
                        if aec && pos % 160 == 0 {
                            let mut tmp = [0.; 160];
                            while let Ok(r) = refs.try_recv() {
                                if r.iter().any(|v| v.abs() > 1e-5) {
                                    echo_tail = 50 + (delay.max(0) as usize / 10);
                                }
                                let _ = ap.process_render_f32(&[&r], &mut [&mut tmp]);
                            }
                            let b = &mut frame[pos - 160..pos];
                            if ap.process_capture_f32(&[b], &mut [&mut tmp]).is_ok()
                                && echo_tail > 0
                            {
                                b.copy_from_slice(&tmp)
                            }
                            echo_tail = echo_tail.saturating_sub(1);
                        }
                        if pos == 1280 {
                            // Never block CoreAudio or grow an unbounded backlog.
                            let depth = capture.queued.fetch_add(1, Relaxed) + 1;
                            if tx.try_send((std::time::Instant::now(), frame)).is_err() {
                                capture.queued.fetch_sub(1, Relaxed);
                                capture.dropped.fetch_add(1, Relaxed);
                            } else {
                                capture.high.fetch_max(depth.min(8), Relaxed);
                            }
                            pos = 0;
                        }
                    });
                }
                capture
                    .capture_ns
                    .fetch_add(start.elapsed().as_nanos() as usize, Relaxed);
            },
            err,
            None,
        )?;
        speaker.play()?;
        input.play()?;
        Ok(Self {
            frames,
            stats,
            output,
            _input: input,
            _speaker: speaker,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resample_continues() {
        let mut r = Resampler::new(48000, 16000);
        let mut v = vec![];
        for i in 0..3840 {
            r.push(i as f32, |x| v.push(x))
        }
        assert_eq!(v.len(), 1280);
        assert_eq!(v[1], 3.)
    }
    #[test]
    fn flush_queued() {
        let mut p = Playback::default();
        for _ in 0..3 {
            p.queue.extend([0.5; 1920]);
            p.render(1.);
            assert_eq!(p.played, 1);
            p.flush();
            assert_eq!(p.render(1.), 0.);
        }
    }
}
