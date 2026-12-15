use crate::runtime::*;
use qwen3_tts_mlx::{
    generate::{build_codec_prefix_voice_design, GenerationState},
    speaker_encoder::compute_speaker_mel,
    speech_tokenizer::DecoderState,
    Synthesizer,
};
use std::time::{Duration, Instant};

// A typical codec step takes 30 ms. Do not start a second one if the
// first already used half the capture interval.
const PAIR_LIMIT: Duration = Duration::from_millis(40);
const PREFILL_SLICE: Duration = Duration::from_millis(48);

struct SpeechSlot {
    stage: &'static str,
    permit: Option<Permit>,
    start: Instant,
    locked: Instant,
}
impl SpeechSlot {
    fn new(stage: &'static str) -> Self {
        let start = Instant::now();
        let permit = Some(acquire(false));
        Self {
            stage,
            permit,
            start,
            locked: Instant::now(),
        }
    }
    fn release(&mut self) {
        let hold = self.locked.elapsed();
        self.permit.take();
        if profiling() {
            eprintln!(
                "tts {} wait_ms={:.3} hold_ms={:.3}",
                self.stage,
                (self.locked - self.start).as_secs_f64() * 1000.,
                hold.as_secs_f64() * 1000.
            );
        }
    }
    fn checkpoint(&mut self, h: &A) -> qwen3_tts_mlx::error::Result<()> {
        if frame_waiting() {
            h.eval()?;
            if self.locked.elapsed() >= PREFILL_SLICE {
                self.release();
                self.start = Instant::now();
                self.permit = Some(acquire(false));
                self.locked = Instant::now();
            }
        }
        Ok(())
    }
}
impl Drop for SpeechSlot {
    fn drop(&mut self) {
        self.release();
    }
}
fn timed<T>(stage: &'static str, work: impl FnOnce() -> Result<T>) -> Result<T> {
    let _slot = SpeechSlot::new(stage);
    work()
}
pub struct Voice {
    model: Synthesizer,
    speaker: A,
    reference: Vec<u32>,
    codec: Option<A>,
    decoder_prefix: DecoderState,
    wave: Option<crate::wave::Wave>,
    chunks: (usize, usize),
}
impl Voice {
    pub fn load(dir: &Path, pcm: &[f32], transcript: &str) -> Result<Self> {
        ensure!(pcm.len() >= 12000, "provide at least 0.5 s reference");
        let start = Instant::now();
        let mut model = Synthesizer::load(dir)?;
        let loaded = Instant::now();
        if profiling() {
            memory_snapshot("tts loaded");
        }
        let mel = compute_speaker_mel(pcm, &Default::default())?;
        let speaker = model
            .speaker_encoder
            .as_mut()
            .context("Base speaker encoder unavailable")?
            .forward(&mel)?;
        speaker.eval()?;
        let (codes, codec, reference) = if transcript.trim().is_empty() {
            (Vec::new(), None, Vec::new())
        } else {
            let codes = model
                .speech_encoder
                .as_mut()
                .context("missing Mimi encoder")?
                .encode(pcm)?;
            ensure!(!codes.is_empty(), "empty reference codec");
            let codec = model.talker.sum_ref_codec_embeddings(&codes)?;
            codec.eval()?;
            let reference = model
                .tokenizer
                .encode(transcript.trim(), false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .to_vec();
            (codes, Some(codec), reference)
        };
        if profiling() {
            memory_snapshot("conditioned");
        }
        model.speech_encoder = None;
        model.speaker_encoder = None;
        if profiling() {
            memory_snapshot("encoders released");
            eprintln!(
                "tts load={:?} conditioning={:?}",
                loaded - start,
                loaded.elapsed()
            );
        }
        // The causal reference prefix is the same for every clause. Each
        // clone shares immutable MLX arrays until its histories advance.
        let mut decoder_prefix = DecoderState::default();
        if !codes.is_empty() {
            model
                .decoder
                .decode_chunk(&codes[codes.len().saturating_sub(8)..], &mut decoder_prefix)?;
        }
        Ok(Self {
            model,
            speaker,
            reference,
            codec,
            wave: if dir == Path::new("models/qwen-base")
                && [2, 4].into_iter().all(|n| {
                    prepared(
                        Path::new(&format!("target/ane/phase{n}.mlmodelc")),
                        &dir.join("speech_tokenizer/model.safetensors"),
                    )
                }) {
                eprintln!("Using Core ML waveform decoder");
                Some(crate::wave::Wave::new(&decoder_prefix.waveform_seed()?)?)
            } else {
                None
            },
            decoder_prefix,
            chunks: (2, 4),
        })
    }
    pub fn stream(
        &mut self,
        text: &str,
        cancelled: impl Fn() -> bool + Sync,
        output: impl FnMut(Vec<f32>) -> Result<()> + Send,
    ) -> Result<()> {
        self.stream_scheduled(text, cancelled, output, || false)
    }
    pub(crate) fn stream_scheduled(
        &mut self,
        text: &str,
        cancelled: impl Fn() -> bool + Sync,
        mut output: impl FnMut(Vec<f32>) -> Result<()> + Send,
        low_audio: impl Fn() -> bool,
    ) -> Result<()> {
        if cancelled() {
            return Ok(());
        }
        let m = &mut self.model;
        let ids = m
            .tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::msg)?;
        let prefix = build_codec_prefix_voice_design(&m.tts_config.talker_config, "english")?;
        let mut cfg = m.gen_config.clone();
        // Reduce sampling drift on cloned speech while retaining variation.
        cfg.temperature = cfg.temperature.min(0.7);
        cfg.max_new_tokens = (ids.len() * 12 + 32).min(512) as _;
        let mut state = {
            let mut slot = SpeechSlot::new("prefill");
            if cancelled() {
                return Ok(());
            }
            GenerationState::clone_icl_scheduled(
                &mut m.talker,
                ids.get_ids(),
                &self.reference,
                self.codec.as_ref(),
                &self.speaker,
                &prefix,
                &cfg,
                &m.tts_config,
                42,
                |h| slot.checkpoint(h),
            )?
        };
        let mut decoder = self.decoder_prefix.clone();
        let mut frames = Vec::with_capacity(self.chunks.1);
        let mut chunk_size = self.chunks.0;
        let wave = self.wave.as_mut().filter(|_| self.chunks == (2, 4));
        let offload = wave.is_some();
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<f32>, usize)>(1);
            let stop = &cancelled;
            let worker = scope.spawn(move || -> Result<()> {
                let mut wave = wave;
                let mut reset = true;
                for (input, n) in rx {
                    if stop() {
                        break;
                    }
                    let start = Instant::now();
                    let pcm = match &mut wave {
                        Some(wave) => wave.render(&input, n, reset)?,
                        None => input,
                    };
                    reset = false;
                    if offload && profiling() {
                        eprintln!("Core ML frames={n} render={:?}", start.elapsed());
                    }
                    if !stop() {
                        output(pcm)?;
                    }
                }
                Ok(())
            });
            let generation = (|| -> Result<()> {
                while !cancelled() {
                    let ready = timed("codec", || {
                        let start = Instant::now();
                        let limit = if low_audio() { 2 } else { 1 };
                        for step in 0..limit.min(chunk_size - frames.len()) {
                            if cancelled()
                                || state.is_finished()
                                || step > 0 && start.elapsed() >= PAIR_LIMIT
                            {
                                break;
                            }
                            if let Some(chunk) = state.next_chunk(&mut m.talker, 1)? {
                                frames.extend(chunk);
                            }
                        }
                        if !cancelled()
                            && !frames.is_empty()
                            && (frames.len() == chunk_size || state.is_finished())
                        {
                            if !offload {
                                return Ok(None);
                            }
                            let h = m
                                .decoder
                                .waveform_input(&frames, &mut decoder)?
                                .transpose_axes(&[0, 2, 1])?
                                .contiguous()?;
                            h.eval()?;
                            Ok(Some(h.as_slice::<f32>().to_vec()))
                        } else {
                            Ok(None)
                        }
                    })?;
                    let ready = if !offload
                        && !cancelled()
                        && !frames.is_empty()
                        && (frames.len() == chunk_size || state.is_finished())
                    {
                        Some(timed("waveform", || {
                            Ok(m.decoder.decode_chunk(&frames, &mut decoder)?)
                        })?)
                    } else {
                        ready
                    };
                    if let Some(input) = ready {
                        if !offload {
                            ensure!(
                                input.len() == frames.len() * m.samples_per_frame,
                                "unexpected decoder output length"
                            );
                        }
                        if tx.send((input, frames.len())).is_err() {
                            break;
                        }
                        chunk_size = self.chunks.1;
                        frames.clear();
                    }
                    if state.is_finished() {
                        break;
                    }
                }
                Ok(())
            })();
            drop(tx);
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("Core ML worker panicked"))??;
            generation
        })?;
        if profiling() {
            eprintln!("tts predictor total={:?}", state.predictor_time);
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires Qwen Base and Metal"]
fn chunk_comparison() -> Result<()> {
    let mut voice = Voice::load(
        Path::new("models/qwen-base"),
        &crate::audio::read(Path::new("validation/voice.wav"), 24000)?,
        include_str!("../validation/voice.txt"),
    )?;
    let mut baseline = Vec::new();
    for chunks in [
        (2, 4),
        (1, 2),
        (1, 4),
        (2, 2),
        (2, 4),
        (1, 4),
        (1, 2),
        (2, 2),
    ] {
        voice.chunks = chunks;
        let start = Instant::now();
        let mut first = None;
        let mut audio = vec![];
        voice.stream(
            "Hello there.",
            || false,
            |samples| {
                first.get_or_insert(start.elapsed());
                audio.extend(samples);
                Ok(())
            },
        )?;
        let rtf = start.elapsed().as_secs_f64() * 24000. / audio.len() as f64;
        eprintln!("{chunks:?} first={:?} rtf={rtf:.3}", first.unwrap());
        if baseline.is_empty() {
            baseline = audio;
        } else {
            assert_eq!(audio.len(), baseline.len());
            let peak = audio
                .iter()
                .zip(&baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(peak < 1e-4, "peak error {peak}");
        }
    }
    Ok(())
}
