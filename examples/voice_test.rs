use anyhow::{Context, Result};
use speech::voice::Voice;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let wav_path = Path::new("validation/voice.wav");
    let mut reader = hound::WavReader::open(wav_path)?;
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "reference must be mono");
    assert_eq!(spec.sample_rate, 24_000, "reference must be 24 kHz");
    assert_eq!(spec.bits_per_sample, 16, "reference must be i16");
    let pcm: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0))
        .collect::<std::result::Result<_, _>>()?;
    let transcript = std::fs::read_to_string("validation/voice.txt")?;
    let start = Instant::now();
    let mut voice = Voice::load(Path::new("models/qwen-base"), &pcm, &transcript)
        .context("loading qwen-base voice")?;
    println!(
        "loaded {} samples ({:.3}s) in {:.3}s",
        pcm.len(),
        pcm.len() as f64 / 24000.0,
        start.elapsed().as_secs_f64()
    );

    let text = "Hello there. This is a voice synthesis check.";
    let mut outputs = Vec::new();
    for run in 0..2 {
        let t = Instant::now();
        let mut out = Vec::new();
        voice.stream(
            text,
            || false,
            |chunk| {
                out.extend(chunk);
                Ok(())
            },
        )?;
        let elapsed = t.elapsed().as_secs_f64();
        let rms = (out.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>()
            / out.len().max(1) as f64)
            .sqrt();
        let peak = out.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        let finite = out.iter().filter(|x| x.is_finite()).count();
        println!("run {}: {:.3}s, {} samples ({:.3}s audio), rms {:.8}, peak {:.8}, finite {}/{}, hash {:.8}", run + 1, elapsed, out.len(), out.len() as f64 / 24000.0, rms, peak, finite, out.len(), out.iter().take(64).map(|x| *x as f64).sum::<f64>());
        outputs.push(out);
    }
    let equal = outputs[0] == outputs[1];
    println!(
        "deterministic repeat: {} (lengths {} and {})",
        equal,
        outputs[0].len(),
        outputs[1].len()
    );
    let mut cancelled_output = 0usize;
    let t = Instant::now();
    voice.stream(
        text,
        || true,
        |chunk| {
            cancelled_output += chunk.len();
            Ok(())
        },
    )?;
    println!(
        "immediate cancellation: {:.6}s, {} output samples",
        t.elapsed().as_secs_f64(),
        cancelled_output
    );
    Ok(())
}
