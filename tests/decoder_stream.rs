use anyhow::Result;
use qwen3_tts_mlx::{speech_tokenizer::DecoderState, Synthesizer};
use std::path::Path;

#[test]
#[ignore = "requires Metal and models/qwen-base"]
fn streamed_audio_matches_continuous_decode() -> Result<()> {
    let mut m = Synthesizer::load("models/qwen-base")?;
    let samples = speech::audio::read(Path::new("validation/voice.wav"), 24000)?;
    let encoded = m.speech_encoder.as_mut().unwrap().encode(&samples)?;
    // Eight reference frames, two initial frames, then groups of four and a one-frame tail.
    let codes = &encoded[..27];
    let expected = m.decoder.decode(codes)?;
    let mut state = DecoderState::default();
    let mut streamed = Vec::new();
    for chunk in std::iter::once(&codes[..10]).chain(codes[10..].chunks(4)) {
        let pcm = m.decoder.decode_chunk(chunk, &mut state)?;
        assert_eq!(pcm.len(), chunk.len() * 1920);
        streamed.extend(pcm);
    }
    assert_eq!(expected.len(), streamed.len());
    let errors: Vec<_> = expected
        .iter()
        .zip(&streamed)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let rmse = (errors.iter().map(|x| x * x).sum::<f32>() / errors.len() as f32).sqrt();
    let peak = errors.iter().copied().fold(0.0, f32::max);
    eprintln!("RMSE {rmse}, peak error {peak}");
    assert!(rmse < 1e-5 && peak < 1e-4);
    // Voice caches the last eight reference frames and forks the decoder
    // history for each clause. Reusing it must not leak a previous clause.
    let mut prefix = DecoderState::default();
    m.decoder.decode_chunk(&codes[..8], &mut prefix)?;
    for first in [2, 1, 2] {
        let mut state = prefix.clone();
        let mut samples = m.decoder.decode_chunk(&codes[8..8 + first], &mut state)?;
        for chunk in codes[8 + first..].chunks(4) {
            samples.extend(m.decoder.decode_chunk(chunk, &mut state)?);
        }
        let reference = &expected[8 * 1920..];
        assert_eq!(samples.len(), reference.len());
        assert!(samples
            .iter()
            .zip(reference)
            .all(|(a, b)| (a - b).abs() < 1e-4));
    }
    Ok(())
}

#[test]
#[ignore = "requires Metal and models/qwen-base"]
fn waveform_benchmark() -> Result<()> {
    let mut m = Synthesizer::load("models/qwen-base")?;
    let samples = speech::audio::read(Path::new("validation/voice.wav"), 24000)?;
    let encoded = m.speech_encoder.as_mut().unwrap().encode(&samples)?;
    let mut prefix = DecoderState::default();
    m.decoder.decode_chunk(&encoded[..8], &mut prefix)?;
    for size in [2, 4] {
        let mut times = Vec::new();
        let mut baseline = vec![];
        for pass in 0..13 {
            let mut state = prefix.clone();
            let start = std::time::Instant::now();
            let pcm = m.decoder.decode_chunk(&encoded[8..8 + size], &mut state)?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            if pass == 0 {
                baseline = pcm;
            } else {
                times.push(ms);
                assert_eq!(pcm, baseline);
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "{size} frames median {:.2}ms mean {:.2}ms",
            (times[5] + times[6]) / 2.,
            times.iter().sum::<f64>() / 12.
        );
        if let Some(dir) = std::env::var_os("FVOICE_PCM_DIR") {
            std::fs::write(
                Path::new(&dir).join(format!("wave-{size}.pcm")),
                baseline
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}
