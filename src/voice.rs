use crate::runtime::*;
use qwen3_tts_mlx::{
    generate::{build_codec_prefix_voice_design, GenerationState},
    speaker_encoder::compute_speaker_mel,
    speech_tokenizer::DecoderState,
    Synthesizer,
};
pub struct Voice {
    model: Synthesizer,
    speaker: A,
    reference: Vec<u32>,
    codec: Option<A>,
    codes: Vec<[u32; 16]>,
}
impl Voice {
    pub fn load(dir: &Path, pcm: &[f32], transcript: &str) -> Result<Self> {
        ensure!(pcm.len() >= 12000, "provide at least 0.5 s reference");
        let mut model = Synthesizer::load(dir)?;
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
        model.speech_encoder = None;
        model.speaker_encoder = None;
        Ok(Self {
            model,
            speaker,
            reference,
            codec,
            codes,
        })
    }
    pub fn stream(
        &mut self,
        text: &str,
        mut cancelled: impl FnMut() -> bool,
        mut output: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        if cancelled() {
            return Ok(());
        }
        let guard = acquire(false);
        let m = &mut self.model;
        let ids = m
            .tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::msg)?;
        let prefix = build_codec_prefix_voice_design(&m.tts_config.talker_config, "english")?;
        let mut cfg = m.gen_config.clone();
        cfg.max_new_tokens = (ids.len() * 12 + 32).min(512) as _;
        let mut state = GenerationState::clone_icl(
            &mut m.talker,
            ids.get_ids(),
            &self.reference,
            self.codec.as_ref(),
            &self.speaker,
            &prefix,
            &cfg,
            &m.tts_config,
            42,
        )?;
        let mut decoder = DecoderState::default();
        let mut frames = self.codes[self.codes.len().saturating_sub(8)..].to_vec();
        let mut skip = frames.len() * m.samples_per_frame;
        drop(guard);
        let mut fresh = 0;
        let mut chunk_size = 2;
        while !cancelled() {
            let chunk = {
                let _guard = acquire(false);
                state.next_chunk(&mut m.talker, 1)?
            };
            if let Some(chunk) = chunk {
                fresh += chunk.len();
                frames.extend(chunk)
            }
            if fresh >= chunk_size || state.is_finished() && fresh > 0 {
                if cancelled() {
                    break;
                }
                let pcm = {
                    let _guard = acquire(false);
                    m.decoder.decode_chunk(&frames, &mut decoder)?
                };
                ensure!(
                    pcm.len() == frames.len() * m.samples_per_frame,
                    "unexpected decoder output length"
                );
                if !cancelled() {
                    output(pcm[skip..].to_vec())?;
                }
                fresh = 0;
                chunk_size = 4;
                frames.clear();
                skip = 0;
            }
            if state.is_finished() {
                break;
            }
        }
        Ok(())
    }
}
