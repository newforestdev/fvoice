use clap::{Parser, ValueEnum};
use speech::{
    audio::{self, Live, Output},
    listener::{Listener, FRAME},
    runtime::*,
    session::*,
    thinker::*,
};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};
#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Mode {
    Chat,
    Encode,
    Tts,
    Wav,
    Live,
    Bench,
}
fn default_model(size: &str) -> PathBuf {
    let name = format!("AmphionLive-1.0-{}-MLX-4bit", size.to_ascii_uppercase());
    let original = Path::new("../AmphionLive/mac/models").join(&name);
    let sibling = Path::new("../fvoice-models").join(&name);
    if original.is_dir() || !sibling.is_dir() {
        original
    } else {
        sibling
    }
}
#[derive(Parser)]
#[command(about = "Offline AmphionLive speech engine on Apple Silicon")]
struct Args {
    #[arg(value_enum)]
    mode: Mode,
    /// Select an installed AmphionLive bundle.
    #[arg(long, default_value = "9b", value_parser = ["9b", "4b"], ignore_case = true)]
    backbone: String,
    /// Load a specific bundle and infer its architecture from the config.
    #[arg(long, conflicts_with = "backbone")]
    model_dir: Option<PathBuf>,
    #[arg(long, default_value = "models/qwen-base")]
    tts_dir: PathBuf,
    #[arg(long)]
    voice_ref: Option<PathBuf>,
    #[arg(long)]
    voice_text: Option<PathBuf>,
    #[arg(long)]
    system_prompt: Option<PathBuf>,
    #[arg(long)]
    input: Option<PathBuf>,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    text: Option<String>,
    #[arg(long)]
    transcript: Option<PathBuf>,
    #[arg(long)]
    mic: Option<String>,
    /// Linear microphone gain after echo cancellation.
    #[arg(long, default_value_t = 1.0)]
    mic_gain: f32,
    #[arg(long)]
    speaker: Option<String>,
    #[arg(long)]
    no_aec: bool,
    #[arg(long, default_value_t = 40)]
    aec_delay_ms: i32,
    #[arg(long)]
    mock_tool: bool,
    #[arg(long, default_value_t = 125)]
    frames: usize,
    #[arg(long, default_value_t = 100)]
    tail_frames: usize,
    #[arg(long)]
    no_tts: bool,
    #[arg(long)]
    trace: Option<PathBuf>,
}
impl Args {
    fn reference(&self) -> Result<Reference> {
        let wav = self.voice_ref.clone().context("supply --voice-ref WAV")?;
        let path = self
            .voice_text
            .clone()
            .unwrap_or_else(|| wav.with_extension("txt"));
        let transcript = match fs::read_to_string(&path) {
            Ok(text) => {
                ensure!(
                    !text.trim().is_empty(),
                    "empty voice transcript {}",
                    path.display()
                );
                eprintln!("Using voice transcript {}", path.display());
                text
            }
            Err(e) if self.voice_text.is_none() && e.kind() == io::ErrorKind::NotFound => {
                eprintln!("No matching transcript. Using speaker-only voice cloning.");
                String::new()
            }
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        Ok(Reference {
            dir: self.tts_dir.clone(),
            wav,
            transcript,
        })
    }
    fn input(&self) -> Result<Vec<f32>> {
        audio::read(self.input.as_deref().context("supply --input WAV")?, 16000)
    }
    fn output(&self) -> &Path {
        self.output.as_deref().unwrap_or(Path::new("speech.wav"))
    }
}
fn memory() {
    let mut peak = 0;
    unsafe {
        mlx_sys::mlx_get_peak_memory(&mut peak);
    }
    eprintln!("peak MLX allocation {:.3} GiB", peak as f64 / 1073741824.)
}
fn report(mut t: Vec<f64>) {
    if t.is_empty() {
        return;
    }
    eprintln!(
        "mean {:.2} ms, max {:.2} ms",
        t.iter().sum::<f64>() / t.len() as f64,
        t.iter().copied().fold(0., f64::max)
    );
    t.sort_by(f64::total_cmp);
    let q = |p: usize| t[(t.len() * p).div_ceil(100) - 1];
    eprintln!(
        "{} frames, ms p50 {:.2} p95 {:.2} p99 {:.2}, missed {} (>80 ms), {:.2} frames/s compute",
        t.len(),
        q(50),
        q(95),
        q(99),
        t.iter().filter(|v| **v > 80.).count(),
        1000. * t.len() as f64 / t.iter().sum::<f64>()
    )
}
fn main() -> Result<()> {
    let a = Args::parse();
    let model_dir = a
        .model_dir
        .clone()
        .unwrap_or_else(|| default_model(&a.backbone));
    let mut prev = 0;
    unsafe {
        mlx_sys::mlx_set_cache_limit(&mut prev, 256 * 1024 * 1024);
    }
    let system = match &a.system_prompt {
        Some(p) => fs::read_to_string(p)?,
        None => DEFAULT_SYSTEM.into(),
    };
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || flag.store(true, Ordering::Release))?;
    match a.mode {
        Mode::Chat => {
            let lm = Thinker::load(&model_dir)?;
            let mut c = Cache::default();
            lm.tokens(&lm.ids(&message("system", &system))?, &mut c)?;
            let lines: Box<dyn Iterator<Item = io::Result<String>>> =
                if let Some(t) = a.text.clone() {
                    Box::new(std::iter::once(Ok(t)))
                } else {
                    Box::new(io::stdin().lines())
                };
            for line in lines {
                let s = line?;
                if s == "/quit" {
                    break;
                }
                let mut z = lm.tokens(
                    &lm.ids(&format!("{}{HEADER}", message("user", &s)))?,
                    &mut c,
                )?;
                let decode = Instant::now();
                let mut ids = vec![];
                let mut shown = 0;
                for _ in 0..512 {
                    let id = best(&z)?;
                    z = lm.tokens(&[id], &mut c)?;
                    if lm.is_eos(id) || stop.load(Ordering::Acquire) {
                        break;
                    }
                    ids.push(id);
                    let t = lm.decode(&ids)?;
                    if !t.ends_with('\u{fffd}') {
                        print!("{}", &t[shown..]);
                        io::stdout().flush()?;
                        shown = t.len()
                    }
                }
                println!();
                eprintln!(
                    "{:.2} text tokens/s",
                    ids.len() as f64 / decode.elapsed().as_secs_f64()
                );
                if stop.load(Ordering::Acquire) {
                    break;
                }
            }
        }
        Mode::Encode => {
            let mut l = Listener::load(&model_dir)?;
            let mut pcm = a.input()?;
            pcm.resize(pcm.len().div_ceil(FRAME) * FRAME + FRAME, 0.);
            let mut out = vec![];
            let mut times = vec![];
            for frame in pcm.chunks_exact(FRAME) {
                let t = Instant::now();
                if let Some(x) = l.step(frame)? {
                    out.push(x)
                }
                times.push(t.elapsed().as_secs_f64() * 1000.);
            }
            let y = ops::concatenate_axis(&out, 1)?;
            y.save_numpy(a.output.as_deref().unwrap_or(Path::new("encoder.npy")))?;
            println!("{:?}", y.shape());
            report(times)
        }
        Mode::Tts => {
            let mut voice = a.reference()?.load()?;
            let text = a.text.as_deref().context("supply --text")?;
            let mut writer = audio::writer(a.output())?;
            let t = Instant::now();
            let mut count = 0;
            voice.stream(
                text,
                || stop.load(Ordering::Acquire),
                |pcm| {
                    if count == 0 {
                        eprintln!("first chunk {:.1} ms", t.elapsed().as_secs_f64() * 1000.)
                    }
                    count += pcm.len();
                    for v in pcm {
                        writer.write_sample((v * 32767.) as i16)?
                    }
                    Ok(())
                },
            )?;
            writer.finalize()?;
            ensure!(count > 0, "model produced no audio");
            eprintln!(
                "{} samples, RTF {:.3}",
                count,
                t.elapsed().as_secs_f64() * 24000. / count as f64
            )
        }
        _ => duplex(&a, &model_dir, &system, stop)?,
    }
    memory();
    Ok(())
}
fn duplex(a: &Args, model_dir: &Path, system: &str, stop: Arc<AtomicBool>) -> Result<()> {
    let live = a.mode == Mode::Live;
    let bench = a.mode == Mode::Bench;
    let tts = !a.no_tts && (!bench || a.voice_ref.is_some());
    let mut input = if live || bench && a.input.is_none() {
        vec![]
    } else {
        a.input()?
    };
    let opening = Instant::now();
    let listener_dir = std::env::var_os("FVOICE_ANE_LISTENER")
        .map(PathBuf::from)
        .or_else(|| {
            let models = PathBuf::from("target/ane24");
            let weights = model_dir.join("encoder/encoder_mlx.safetensors");
            (model_dir == default_model("4b")
                && (0..4).all(|i| prepared(&models.join(format!("stack{i}.mlmodelc")), &weights)))
            .then_some(models)
        });
    if listener_dir.is_some() {
        eprintln!("Using asynchronous Core ML Listener");
    }
    let (mut session, encoder) = Session::open_pipeline(
        model_dir,
        system,
        if tts { Some(a.reference()?) } else { None },
        a.mock_tool,
        listener_dir.as_deref(),
    )?;
    eprintln!("session ready in {:.3}s", opening.elapsed().as_secs_f64());
    let mut trace = a.trace.as_ref().map(fs::File::create).transpose()?;
    if let Some(f) = &mut trace {
        writeln!(f,"frame,rms,yield_probability,frame_ms,queued_samples,active_bytes,cache_bytes,peak_bytes,gpu_wait_ms,gpu_hold_ms,listener_ms,fusion_ms,thinker_ms,yield_ms,text_tokens,queue_age_ms,backlog_ms,mean_2s_ms,mean_10s_ms")?
    }
    let out = Output::default();
    let mut writer = if !live && tts {
        Some(audio::writer(a.output())?)
    } else {
        None
    };
    let mut log = a.transcript.as_ref().map(fs::File::create).transpose()?;
    let (send, lines) = mpsc::sync_channel(16);
    let mut device = if live {
        thread::spawn(move || {
            for s in io::stdin().lines().map_while(Result::ok) {
                if send.send(s).is_err() {
                    break;
                }
            }
        });
        ensure!(
            a.mic_gain.is_finite() && a.mic_gain > 0.,
            "mic gain must be positive"
        );
        Some(Live::open(
            a.mic.as_deref(),
            a.speaker.as_deref(),
            !a.no_aec,
            a.aec_delay_ms,
            out.clone(),
        )?)
    } else {
        None
    };
    let total = if bench {
        a.frames
    } else {
        input.len().div_ceil(FRAME) + a.tail_frames
    };
    let mut times = vec![];
    let mut high = 0;
    let mut idx = 0;
    let mut last = 0;
    let mut control = vec![];
    let clock = Instant::now();
    let encoded = encoder.map(|mut encoder| {
        let mut receive = device.as_mut().map(|d| d.detach_input());
        let gain = a.mic_gain;
        let pcm = std::mem::take(&mut input);
        // Queue the paired second row so the encoder can start the next
        // pair while the Thinker runs. Input capture remains paced.
        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            for i in 0.. {
                let (arrival, frame) = if let Some(next) = receive.as_mut() {
                    let Some((when, x)) = next() else { break };
                    (Some(when), x.map(|v| (v * gain).clamp(-1., 1.)))
                } else {
                    if i >= total && bench || i >= total + 1500 {
                        break;
                    }
                    let deadline = clock + Duration::from_millis(i as u64 * 80);
                    let paced = tts && !bench;
                    if paced {
                        thread::sleep(deadline.saturating_duration_since(Instant::now()));
                    }
                    let mut frame = [0.; FRAME];
                    if let Some(x) = pcm.get(i * FRAME..) {
                        let len = x.len().min(FRAME);
                        frame[..len].copy_from_slice(&x[..len]);
                    }
                    (paced.then_some(deadline), frame)
                };
                let t = Instant::now();
                let result = encoder.step(&frame).map(|row| {
                    (
                        arrival,
                        frame,
                        row,
                        t.elapsed(),
                        encoder.preview().map(<[f32]>::to_vec),
                    )
                });
                let failed = result.is_err();
                if tx.send(result).is_err() || failed {
                    break;
                }
            }
        });
        (rx, handle)
    });
    let mut backlog = Backlog::default();
    let mut started = None;
    let mut deliveries = DeliveryClock::default();
    let mut last_voice = None;
    let mut stalled = 0;
    let mut last_capture = Instant::now();
    let mut peak_rms = 0f32;
    let mut voice_seen = false;
    let mut drops = 0;
    let (mut pairs, mut reused) = (0usize, 0usize);
    while !stop.load(Ordering::Acquire) {
        if !live
            && idx >= total
            && (bench || !session.busy() && control.is_empty() || idx >= total + 1500)
        {
            break;
        }
        let mut frame = [0f32; FRAME];
        // Drain synthesized audio between 80 ms input frames. The output
        // callback need not wait for another Listener + Thinker pass.
        let poll = Duration::from_millis(if session.busy() { 5 } else { 80 });
        let mut arrival = None;
        let mut features = None;
        let captured = if let Some((rx, _)) = &encoded {
            match rx.recv_timeout(poll) {
                Ok(item) => {
                    let (when, x, row, elapsed, next) = item?;
                    arrival = when;
                    frame = x;
                    features = Some((row, elapsed, next));
                    last_capture = Instant::now();
                    if let Some(d) = &device {
                        let lost = d.stats.dropped.load(Ordering::Relaxed);
                        if lost > drops {
                            eprintln!(
                                "capture overload: {lost} microphone frames dropped in total"
                            );
                            drops = lost;
                        }
                    }
                    true
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    ensure!(
                        last_capture.elapsed() < Duration::from_secs(5),
                        "Listener timed out"
                    );
                    false
                }
                Err(_) => anyhow::bail!("Listener worker stopped"),
            }
        } else if let Some(d) = &device {
            match d.receive(poll) {
                Ok((when, x)) => {
                    arrival = Some(when);
                    let lost = d.stats.dropped.load(Ordering::Relaxed);
                    if lost > drops {
                        eprintln!(
                            "capture overload: {} microphone frames dropped (total {lost})",
                            lost - drops
                        );
                        drops = lost;
                    }
                    if idx == 0 {
                        eprintln!("Listening. Speak now, or type context, /cancel or /quit.");
                    }
                    last_capture = Instant::now();
                    frame = x.map(|v| (v * a.mic_gain).clamp(-1., 1.));
                    true
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    ensure!(
                        last_capture.elapsed() < Duration::from_secs(5),
                        "no microphone frames for 5 seconds. Check microphone permission and --mic"
                    );
                    false
                }
                Err(_) => anyhow::bail!("microphone capture stopped"),
            }
        } else {
            let deadline = clock + Duration::from_millis(idx as u64 * 80);
            if tts && !bench {
                arrival = Some(deadline);
            }
            if tts && !bench && Instant::now() < deadline {
                thread::sleep(deadline.saturating_duration_since(Instant::now()).min(poll));
            }
            if let Some(x) = input.get(idx * FRAME..) {
                let len = x.len().min(FRAME);
                frame[..len].copy_from_slice(&x[..len])
            }
            !tts || bench || Instant::now() >= deadline
        };
        while let Ok(line) = lines.try_recv() {
            match line.as_str() {
                "/quit" => stop.store(true, Ordering::Release),
                "/cancel" => session.cancel(),
                _ => session.inject(&line),
            }
        }
        control.retain(|(due, id, text): &(usize, u64, String)| {
            if *due <= idx {
                session.result(*id, text);
                false
            } else {
                true
            }
        });
        {
            let mut p = out.lock().unwrap();
            if !live && captured {
                if let Some(w) = &mut writer {
                    if p.played > 0 && p.queue.is_empty() && session.busy() {
                        stalled += 1
                    }
                    let count = p.queue.len().min(1920);
                    for sample in p.queue.drain(..count) {
                        w.write_sample((sample * 32767.) as i16)?
                    }
                    p.played += count;
                }
            }
            session.acknowledge(session.reply, p.played.saturating_sub(last));
            last = p.played;
        }
        let t = Instant::now();
        let events = if let Some((row, elapsed, next)) = features {
            let events = if let Some(other) = next.filter(|_| live || idx + 1 < total) {
                session.process_with_preview(&frame, arrival.unwrap_or(t), &row, elapsed, &other)?
            } else {
                session.process_encoded(&frame, arrival.unwrap_or(t), &row, elapsed)?
            };
            pairs += session.timing.paired as usize;
            reused += session.timing.reused as usize;
            events
        } else if captured {
            session.process_at(&frame, arrival.unwrap_or(t))?
        } else {
            session.poll()?
        };
        let ms = if !live && (bench || !tts) {
            // Include time waiting for CPU work, including earlier polling timeouts.
            backlog.last.unwrap_or(clock).elapsed().as_secs_f64() * 1000.
        } else {
            t.elapsed().as_secs_f64() * 1000.
        };
        if captured {
            backlog.record(ms, arrival);
            peak_rms = peak_rms.max(session.rms);
            if session.rms >= 0.01 {
                if live && !voice_seen {
                    eprintln!("Microphone activity detected.");
                    voice_seen = true;
                }
                last_voice = Some((idx, t));
            }
            if live && !voice_seen && idx % 125 == 62 {
                if peak_rms < 1e-6 {
                    eprintln!("Microphone is silent. Check permission, mute and --mic.");
                } else {
                    eprintln!("Low microphone level (peak frame RMS {peak_rms:.4}). If speaking, try --mic-gain 3.");
                }
                peak_rms = 0.;
            }
            if times.len() < 100000 {
                times.push(ms)
            }
        }
        for event in events {
            match event {
                Event::Text(id, s) => {
                    if started != Some(id) {
                        eprint!("frame {idx} ");
                        started = Some(id)
                    }
                    print!("{s}");
                    io::stdout().flush()?;
                    if let Some(w) = &mut log {
                        write!(w, "{s}")?
                    }
                }
                Event::Audio(id, pcm) => {
                    if deliveries.received(id, Instant::now(), pcm.len()) {
                        let delay = last_voice
                            .map(|(_, when)| {
                                format!(
                                    "{:.0} ms since last active frame",
                                    when.elapsed().as_secs_f64() * 1000.
                                )
                            })
                            .unwrap_or_else(|| "no detected speech".into());
                        eprintln!(
                            "\nfirst PCM frame {idx}, elapsed {:.3} s, {delay}",
                            clock.elapsed().as_secs_f64()
                        );
                    }
                    let mut p = out.lock().unwrap();
                    p.queue.extend(pcm);
                    high = high.max(p.queue.len());
                }
                Event::Finished(_) => {
                    println!();
                    if let Some(w) = &mut log {
                        writeln!(w)?
                    }
                    out.lock().unwrap().flush();
                    last = 0;
                }
                Event::Cancelled {
                    reply,
                    played,
                    unheard,
                } => {
                    out.lock().unwrap().flush();
                    if let Some(when) = session.timing.yielded.take() {
                        eprintln!("yield to queue flush {:?}", when.elapsed());
                    }
                    last = 0;
                    if let Some(w) = &mut log {
                        writeln!(w, " [interrupted]")?
                    }
                    eprintln!("\nframe {idx} cancelled {reply}, played {played}, discarded {unheard} samples");
                }
                Event::Tool(id, name, args) => {
                    eprintln!("tool {id} {name} {args}");
                    if a.mock_tool && name == "mock" {
                        session.progress(id, "running");
                        control.push((idx + 25, id, format!("mock completed {args}")))
                    } else {
                        session.result(id, "tool unavailable")
                    }
                }
                Event::Warning(w) => eprintln!("{w}"),
            }
        }
        if !captured {
            continue;
        }
        if let Some(f) = &mut trace {
            let (mut active, mut cached, mut peak) = (0, 0, 0);
            unsafe {
                mlx_sys::mlx_get_peak_memory(&mut peak);
                mlx_sys::mlx_get_active_memory(&mut active);
                mlx_sys::mlx_get_cache_memory(&mut cached);
            }
            let stats = &session.timing;
            let millis = |d: Duration| d.as_secs_f64() * 1000.;
            writeln!(
                f,
                "{idx},{},{},{ms:.3},{},{active},{cached},{peak},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.3},{:.3}",
                session.rms,
                session.last_yield,
                out.lock().unwrap().queue.len(),
                millis(stats.wait),
                millis(stats.hold),
                millis(stats.listener),
                millis(stats.fusion),
                millis(stats.thinker),
                millis(stats.yield_head),
                stats.tokens,
                millis(t.saturating_duration_since(arrival.unwrap_or(t))),
                backlog.current,
                backlog.mean(25),
                backlog.mean(125)
            )?;
        }
        idx += 1;
    }
    out.lock().unwrap().flush();
    if let Some(d) = device {
        let stats = d.stats.clone();
        drop(d);
        eprintln!(
            "callback totals including resampling: capture {:.2} ms, render {:.2} ms",
            stats.capture_ns.load(Ordering::Relaxed) as f64 / 1e6,
            stats.render_ns.load(Ordering::Relaxed) as f64 / 1e6
        );
        eprintln!(
            "microphone frames dropped {}, peak queued {}",
            stats.dropped.load(Ordering::Relaxed),
            stats.high.load(Ordering::Relaxed)
        );
    }
    if let Some((rx, handle)) = encoded {
        drop(rx);
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("Listener worker panicked"))?;
    }
    session.close();
    if let Some(w) = writer {
        w.finalize()?
    }
    report(times);
    backlog.report();
    eprintln!("Thinker pairs {pairs}, accepted {reused}");
    if !live && tts {
        eprintln!("empty playback frames during reply {stalled}");
        eprintln!(
            "estimated real-time playback gaps {} ({:.1} ms total)",
            deliveries.gaps,
            deliveries.missing.as_secs_f64() * 1000.
        );
    }
    eprintln!(
        "peak queued {} samples, {} output starvation transitions",
        high,
        out.lock().unwrap().underruns
    );
    Ok(())
}

#[test]
fn select_bundle() {
    let defaults = Args::try_parse_from(["speech", "chat"]).unwrap();
    assert!(default_model(&defaults.backbone).ends_with("AmphionLive-1.0-9B-MLX-4bit"));
    let small = Args::try_parse_from(["speech", "live", "--backbone", "4b"]).unwrap();
    assert!(default_model(&small.backbone).ends_with("AmphionLive-1.0-4B-MLX-4bit"));
    let custom = ["speech", "bench", "--model-dir", "local"];
    assert_eq!(
        Args::try_parse_from(custom).unwrap().model_dir.as_deref(),
        Some(Path::new("local"))
    );
    assert!(Args::try_parse_from(custom.into_iter().chain(["--backbone", "4b"])).is_err());
}

#[derive(Default)]
struct Backlog {
    current: f64,
    peak: f64,
    last: Option<Instant>,
    recent: std::collections::VecDeque<f64>,
    behind: usize,
    longest: usize,
    recovered: usize,
    frames: usize,
}
impl Backlog {
    fn record(&mut self, ms: f64, arrival: Option<Instant>) {
        self.last = Some(Instant::now());
        let age = arrival.map_or(self.current + ms, |t| t.elapsed().as_secs_f64() * 1000.);
        self.current = (age - 80.).max(0.);
        self.peak = self.peak.max(self.current);
        self.frames += 1;
        if self.current == 0. && self.behind > 0 {
            self.recovered += 1;
        }
        self.behind = if self.current > 0. {
            self.behind + 1
        } else {
            0
        };
        self.longest = self.longest.max(self.behind);
        if self.recent.len() == 125 {
            self.recent.pop_front();
        }
        self.recent.push_back(ms);
    }
    fn mean(&self, n: usize) -> f64 {
        self.recent.iter().rev().take(n).sum::<f64>() / self.recent.len().min(n) as f64
    }
    fn report(&self) {
        if self.frames > 0 {
            eprintln!("backlog peak {:.1} ms, final {:.1} ms, net {:.1} ms/s of input, longest late run {} frames, {} recoveries",
                self.peak, self.current, self.current / (self.frames as f64 * 0.08), self.longest, self.recovered);
        }
    }
}
#[test]
fn backlog_recovers_without_banking_idle_time() {
    let mut b = Backlog::default();
    for ms in [20., 110., 45.] {
        b.record(ms, None);
    }
    assert_eq!((b.peak, b.current, b.longest), (30., 0., 1));
    assert_eq!(b.recovered, 1);
    assert_eq!(b.mean(2), 77.5);
}

// File replay drains audio per processed input frame. Also track a 24 kHz
// playback clock starting on first PCM so slow frames cannot hide starvation.
#[derive(Default)]
struct DeliveryClock {
    end: Option<(u64, Instant)>,
    missing: Duration,
    gaps: usize,
}
impl DeliveryClock {
    fn received(&mut self, id: u64, now: Instant, samples: usize) -> bool {
        let previous = self.end.filter(|(reply, _)| *reply == id);
        let mut start = now;
        if let Some((_, end)) = previous {
            if now > end {
                self.gaps += 1;
                self.missing += now - end;
            }
            start = start.max(end);
        }
        self.end = Some((id, start + Duration::from_secs_f64(samples as f64 / 24000.)));
        previous.is_none()
    }
}

#[test]
fn delivery_clock_counts_only_gaps_within_a_reply() {
    let mut clock = DeliveryClock::default();
    let t = Instant::now();
    assert!(clock.received(1, t, 1920));
    assert!(!clock.received(1, t + Duration::from_millis(40), 1920));
    assert!(!clock.received(1, t + Duration::from_millis(200), 3840));
    assert!(clock.received(2, t + Duration::from_secs(2), 1920));
    assert_eq!((clock.gaps, clock.missing), (1, Duration::from_millis(40)));
}
