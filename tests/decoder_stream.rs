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
    Ok(())
}
