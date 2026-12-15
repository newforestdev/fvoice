// Exercise the live session without a microphone. Keep the original capture
// clock even if inference falls behind, so overload is visible in the log.
use speech::{
    audio,
    listener::FRAME,
    runtime::{memory_snapshot, Result},
    session::{Event, Reference, Session, DEFAULT_SYSTEM},
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[test]
#[ignore = "Metal replay with local models"]
fn continuous_replay() -> Result<()> {
    let seconds = std::env::var("FVOICE_REPLAY_SECONDS")
        .unwrap_or_else(|_| "60".into())
        .parse::<u64>()?;
    let duration = Duration::from_secs(seconds);
    let model = std::env::var("FVOICE_MODEL")?;
    let reference = Reference {
        dir: "models/qwen-base".into(),
        wav: "validation/voice.wav".into(),
        transcript: include_str!("../validation/voice.txt").into(),
    };
    unsafe {
        let mut previous = 0;
        mlx_sys::mlx_set_cache_limit(&mut previous, 256 * 1024 * 1024);
    }
    let mut session = Session::open(Path::new(&model), DEFAULT_SYSTEM, Some(reference), false)?;
    let mut cycle = vec![];
    for file in ["validation/question.wav", "validation/interrupt.wav"] {
        cycle.extend(audio::read(Path::new(file), 16000)?);
        cycle.resize((cycle.len().div_ceil(FRAME) + 100) * FRAME, 0.);
    }
    let mut frames = cycle.chunks_exact(FRAME).cycle();
    let start = Instant::now();
    let mut due = start;
    let mut report = start + Duration::from_secs(60);
    let mut queued = 0usize;
    let mut previous = 0;
    let mut processed = 0;
    let mut late = 0;
    let mut replies = 0;
    let mut cancelled = 0;
    let mut samples = 0;
    while start.elapsed() < duration {
        // Simulate consumption at the hardware sample rate. Never credit
        // playback for time spent waiting for a chunk to arrive.
        let now = Instant::now();
        let clock = ((now - start).as_secs_f64() * 24000.) as usize;
        let played = queued.min(clock - previous);
        session.acknowledge(session.reply, played);
        previous = clock;
        queued -= played;
        let events = if now >= due {
            let events = session.process_at(frames.next().unwrap(), due)?;
            due += Duration::from_millis(80);
            processed += 1;
            if Instant::now() > due {
                late += 1;
            }
            events
        } else {
            std::thread::sleep((due - now).min(Duration::from_millis(5)));
            session.poll()?
        };
        for event in events {
            match event {
                Event::Audio(_, pcm) => {
                    if queued == 0 {
                        previous = (start.elapsed().as_secs_f64() * 24000.) as usize;
                    }
                    queued += pcm.len();
                    samples += pcm.len();
                }
                Event::Cancelled { .. } => {
                    queued = 0;
                    cancelled += 1;
                }
                Event::Finished(_) => replies += 1,
                Event::Warning(w) => eprintln!("{w}"),
                _ => {}
            }
        }
        if Instant::now() >= report || start.elapsed() >= duration {
            memory_snapshot(&format!(
                "{}s frames={processed} late={late} completed={replies} cancelled={cancelled} samples={samples}",
                start.elapsed().as_secs()
            ));
            report += Duration::from_secs(60);
        }
    }
    session.close();
    assert!(samples > 0);
    Ok(())
}
