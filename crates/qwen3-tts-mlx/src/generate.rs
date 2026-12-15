//! Streaming generation for Base voice cloning.
use mlx_rs::{module::Module, ops::indexing::IndexOp, transforms::eval, Array};
use tracing::{info, warn};

use crate::config::{GenerationConfig, Qwen3TtsConfig, TalkerConfig};
use crate::error::Result;
use crate::sampling::{
    build_eos_suppression_mask, build_suppression_mask, sample_logits_with_mask,
    RepetitionPenaltyMask, SamplingKey,
};
use crate::talker::Talker;

// ── Repetition loop detection constants ─────────────────────────────────────
/// Window size (in codec frames) for repetition detection. ~2s at 12Hz.
const REPEAT_WINDOW: usize = 24;
/// If this many frames in the window share the same token0, it's a loop.
const REPEAT_THRESHOLD: usize = 20;

/// Build the codec prefix for VoiceDesign mode (no speaker token).
/// Returns [think, think_bos, lang_id, think_eos]
pub fn build_codec_prefix_voice_design(
    talker_config: &TalkerConfig,
    language: &str,
) -> Result<Vec<u32>> {
    let lang_id = resolve_language_id(talker_config, language)?;
    Ok(vec![
        talker_config.codec_think_id,
        talker_config.codec_think_bos_id,
        lang_id,
        talker_config.codec_think_eos_id,
    ])
}
fn resolve_language_id(talker_config: &TalkerConfig, language: &str) -> Result<u32> {
    talker_config
        .codec_language_id
        .get(language)
        .copied()
        .ok_or_else(|| {
            crate::error::Error::Config(format!(
                "Unknown language '{}'. Available: {:?}",
                language,
                talker_config.codec_language_id.keys().collect::<Vec<_>>()
            ))
        })
}
/// Holds all state needed for step-by-step autoregressive generation.
/// Used by `StreamingSession` to generate audio in chunks.
pub struct GenerationState {
    pub predictor_time: std::time::Duration,
    logits: Array,
    hidden: Array,
    penalty_mask: RepetitionPenaltyMask,
    step: usize,
    max_steps: usize,
    min_new_tokens: usize,
    trailing_len: usize,
    trailing_text_embeds: Array,
    tts_pad_embed: Array,
    suppress_mask: Array,
    combined_mask: Array,
    eos_token: u32,
    pad_id: u32,
    rng_key: Option<SamplingKey>,
    gen_config: GenerationConfig,
    finished: bool,
    /// Recent token0 values for repetition loop detection
    recent_tokens: Vec<u32>,
    mem_guard: mlx_rs_core::memory::MemoryGuard,
}

impl GenerationState {
    /// Perform prefill and create the generation state, ready for step-by-step generation.
    /// Resumable Base voice clone with precomputed speaker and Mimi conditioning.
    pub fn clone_icl(
        talker: &mut Talker,
        target: &[u32],
        reference: &[u32],
        codec_embedding: Option<&Array>,
        speaker: &Array,
        codec_prefix: &[u32],
        gen_config: &GenerationConfig,
        tts_config: &Qwen3TtsConfig,
        seed: u64,
    ) -> Result<Self> {
        Self::clone_icl_scheduled(
            talker, target, reference, codec_embedding, speaker, codec_prefix,
            gen_config, tts_config, seed, |_| Ok(()),
        )
    }

    /// Allow the host to finish pending layers and yield the GPU during prefill.
    pub fn clone_icl_scheduled(
        talker: &mut Talker,
        target: &[u32],
        reference: &[u32],
        codec_embedding: Option<&Array>,
        speaker: &Array,
        codec_prefix: &[u32],
        gen_config: &GenerationConfig,
        tts_config: &Qwen3TtsConfig,
        seed: u64,
        checkpoint: impl FnMut(&Array) -> Result<()>,
    ) -> Result<Self> {
        let eos_token = tts_config.talker_config.codec_eos_token_id;
        let pad_id = tts_config.talker_config.codec_pad_id;
        let rng_key = Some(SamplingKey::new(seed)?);
        talker.reset_caches();
        talker.set_rope_speed_factor(1.0);
        let (input, trailing_text_embeds, trailing_len) = if let Some(codec) = codec_embedding {
            let prefix = talker.build_icl_prefill_embedding(codec_prefix, speaker, tts_config)?;
            let (prompt, text, len) =
                talker.build_icl_prompt(reference, target, codec, tts_config, true)?;
            (
                mlx_rs::ops::concatenate_axis(&[prefix, prompt], 1)?,
                text,
                len,
            )
        } else {
            // Same prefill and trailing text alignment as generate_voice_clone.
            let input = talker.build_voice_clone_prefill_embedding(
                target,
                codec_prefix,
                speaker,
                tts_config,
            )?;
            let mut ids = target.get(1..).unwrap_or_default().to_vec();
            ids.push(tts_config.tts_eos_token_id);
            (
                input,
                talker.build_projected_text_embeddings(&ids)?,
                ids.len(),
            )
        };
        let (logits, hidden) = talker.forward_checked(input, checkpoint)?;
        let logits = logits.index((.., -1.., ..));
        let hidden = hidden.index((.., -1.., ..));
        eval([&logits, &hidden])?;
        let tts_pad_embed = talker.build_text_only_embedding(tts_config.tts_pad_token_id)?;
        // Pre-build masks
        let vocab_size = tts_config.talker_config.vocab_size as usize;
        let suppress_mask = build_suppression_mask(vocab_size, eos_token);
        let eos_suppress_mask = build_eos_suppression_mask(vocab_size, eos_token);
        let combined_mask = suppress_mask.add(&eos_suppress_mask)?;
        let penalty_mask = RepetitionPenaltyMask::new(vocab_size, gen_config.repetition_penalty)?;

        Ok(Self {
            predictor_time: std::time::Duration::ZERO,
            logits,
            hidden,
            penalty_mask,
            step: 0,
            max_steps: gen_config.max_new_tokens as usize,
            min_new_tokens: 2,
            trailing_len,
            trailing_text_embeds,
            tts_pad_embed,
            suppress_mask,
            combined_mask,
            eos_token,
            pad_id,
            rng_key,
            gen_config: gen_config.clone(),
            finished: false,
            recent_tokens: Vec::new(),
            // Active/peak is not memory pressure with persistent duplex weights.
            // Use periodic cleanup and the application's MLX allocator limit.
            mem_guard: mlx_rs_core::memory::MemoryGuard::new(256, 1.0),
        })
    }

    /// Generate the next chunk of frames. Returns None if generation is done.
    pub fn next_chunk(
        &mut self,
        talker: &mut Talker,
        chunk_frames: usize,
    ) -> Result<Option<Vec<[u32; 16]>>> {
        if self.finished {
            return Ok(None);
        }

        let mut frames = Vec::with_capacity(chunk_frames);

        for _ in 0..chunk_frames {
            if self.step >= self.max_steps {
                self.finished = true;
                break;
            }

            // Let the model finish each phrase. Repetition detection and max_steps bound generation.
            let mask = if self.step < self.min_new_tokens {
                &self.combined_mask
            } else {
                &self.suppress_mask
            };

            let token0 = sample_logits_with_mask(
                &self.logits,
                self.gen_config.temperature,
                self.gen_config.top_k,
                self.gen_config.top_p,
                self.gen_config.repetition_penalty,
                &[],
                self.rng_key.as_mut(),
                Some(mask),
                Some(&self.penalty_mask),
            )?;

            if token0 == self.eos_token {
                info!("EOS at step {}", self.step);
                self.finished = true;
                break;
            }

            self.penalty_mask.record_token(token0)?;

            // Repetition loop detection (same logic as run_generation_loop)
            self.recent_tokens.push(token0);
            if self.recent_tokens.len() > REPEAT_WINDOW {
                self.recent_tokens.remove(0);
            }
            if self.recent_tokens.len() == REPEAT_WINDOW && self.step >= self.trailing_len {
                let mut counts = std::collections::HashMap::new();
                for &t in &self.recent_tokens {
                    *counts.entry(t).or_insert(0usize) += 1;
                }
                let max_count = counts.values().copied().max().unwrap_or(0);
                if max_count >= REPEAT_THRESHOLD {
                    warn!(
                        "Repetition loop detected at step {} (token repeated {}/{} times), stopping early",
                        self.step, max_count, REPEAT_WINDOW
                    );
                    self.finished = true;
                    break;
                }
            }

            // Code predictor: codebooks 1-15
            let hidden_slice = self.hidden.index((.., -1.., ..));
            let code0_arr = Array::from_slice(&[token0 as i32], &[1, 1]);
            let code0_embed = talker.codec_embedding.forward(&code0_arr)?;
            let predict = std::time::Instant::now();
            let sub_codes = talker
                .code_predictor
                .generate_codes(&hidden_slice, &code0_embed)?;
            self.predictor_time += predict.elapsed();

            let mut frame = [self.pad_id; 16];
            frame[0] = token0;
            for (g, &code) in sub_codes.iter().enumerate() {
                frame[g + 1] = code;
            }
            frames.push(frame);

            // Build next input
            let text_embed_indexed;
            let text_embed: &Array = if self.step < self.trailing_len {
                let s = self.step as i32;
                text_embed_indexed = self.trailing_text_embeds.index((.., s..s + 1, ..));
                &text_embed_indexed
            } else {
                &self.tts_pad_embed
            };

            let input_embed = talker.build_generation_embedding_with_text(&frame, text_embed)?;
            let result = talker.forward_step(input_embed)?;
            self.logits = result.0;
            self.hidden = result.1;
            // Finish the talker step inside the current codec scheduling slot.
            eval([&self.logits, &self.hidden])?;

            self.step += 1;

            self.mem_guard.step();
        }

        if frames.is_empty() {
            Ok(None)
        } else {
            Ok(Some(frames))
        }
    }

    /// Returns true if generation has finished (EOS or max tokens).
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Total frames generated so far.
    pub fn total_frames(&self) -> usize {
        self.step
    }
}
