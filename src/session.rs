use crate::{
    audio,
    fusion::Heads,
    listener::Listener,
    runtime::*,
    thinker::{best, Cache, Thinker},
    voice::Voice,
};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError},
        Arc,
    },
    thread,
    time::Duration,
};
pub const HEADER: &str = "<|im_start|>assistant\n<think></think>";
pub const DEFAULT_SYSTEM: &str = "You are a helpful voice assistant. You talk with the user by voice and answer their questions directly.";
pub fn message(role: &str, text: &str) -> String {
    format!("<|im_start|>{role}\n{text}<|im_end|>")
}
pub fn parse_tool(s: &str) -> Option<(String, Value)> {
    let s = s
        .trim()
        .strip_prefix("<tool_call>")?
        .strip_suffix("</tool_call>")?
        .trim();
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Some((v["name"].as_str()?.into(), v["arguments"].clone()));
    }
    let (name, mut rest) = s
        .strip_prefix("<function=")?
        .strip_suffix("</function>")?
        .split_once('>')?;
    let valid = |name: &str| {
        !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c))
    };
    if !valid(name) {
        return None;
    }
    // The 4B model sometimes repeats the closing tag after a complete delegation.
    // Only skip trailing closers. The parameter parser still checks every argument.
    if name == "delegate" {
        while let Some(body) = rest.trim_end().strip_suffix("</function>") {
            rest = body;
        }
    }
    let mut args = serde_json::Map::new();
    while !rest.trim().is_empty() {
        let (key, body) = rest.trim().strip_prefix("<parameter=")?.split_once('>')?;
        let (val, tail) = body.split_once("</parameter>")?;
        if !valid(key) || args.contains_key(key) {
            return None;
        }
        args.insert(key.into(), val.into());
        rest = tail;
    }
    Some((name.into(), args.into()))
}
/// Submit sentences and colon- or semicolon-delimited phrases to TTS.
/// The final emit flushes any remaining text, even without punctuation.
fn speech_boundary(text: &str) -> usize {
    if text.contains(['<', '>']) {
        return 0;
    }
    for (i, c) in text.char_indices().rev() {
        let end = i + c.len_utf8();
        let tail = &text[end..];
        if "。！？".contains(c) {
            return end;
        }
        if !tail.is_empty() && !tail.starts_with(char::is_whitespace) {
            continue;
        }
        // Wait for whitespace after a colon or semicolon. The next token
        // could continue a time, URL or other inline expression.
        if matches!(c, '!' | '?') || (matches!(c, ':' | ';') && !tail.is_empty()) {
            return end;
        }
        if c == '.' {
            let word = text[..i].split_whitespace().last().unwrap_or("");
            if word.len() <= 1
                || word.contains('.')
                || word.contains("://")
                || matches!(
                    word.to_ascii_lowercase().as_str(),
                    "mr" | "mrs" | "ms" | "dr" | "prof" | "st" | "vs" | "etc"
                )
                || word.ends_with(char::is_numeric)
            {
                continue;
            }
            return end;
        }
    }
    0
}

#[derive(Debug)]
pub enum Event {
    Text(u64, String),
    Audio(u64, Vec<f32>),
    Tool(u64, String, Value),
    Cancelled {
        reply: u64,
        played: usize,
        unheard: usize,
    },
    Finished(u64),
    Warning(String),
}
pub struct Reference {
    pub dir: PathBuf,
    pub wav: PathBuf,
    pub transcript: String,
}
impl Reference {
    pub fn load(&self) -> Result<Voice> {
        Voice::load(&self.dir, &audio::read(&self.wav, 24000)?, &self.transcript)
    }
}
enum Response {
    Audio(Vec<f32>),
    Done,
    Error(String),
}
struct Worker {
    tx: Option<SyncSender<(u64, String)>>,
    rx: Receiver<(u64, Response)>,
    epoch: Arc<AtomicU64>,
    low_audio: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Worker {
    fn new(reference: Reference) -> Result<Self> {
        let (tx, jobs) = mpsc::sync_channel::<(u64, String)>(4);
        let (out, rx) = mpsc::sync_channel(4);
        let (ready, start) = mpsc::channel();
        let epoch = Arc::new(AtomicU64::new(0));
        let current = epoch.clone();
        let low_audio = Arc::new(AtomicBool::new(true));
        let urgent = low_audio.clone();
        let handle = thread::spawn(move || {
            let mut voice = match reference.load() {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return;
                }
            };
            {
                // Compile first-use kernels before accepting microphone input.
                let chunks = AtomicU64::new(0);
                if let Err(e) = voice.stream(
                    "Hello, how can I help?",
                    || chunks.load(Ordering::Acquire) >= 2,
                    |_| {
                        chunks.fetch_add(1, Ordering::Release);
                        Ok(())
                    },
                ) {
                    let _ = ready.send(Err(e));
                    return;
                }
                let _ = ready.send(Ok(()));
                // Acknowledgements may lag when frames are slow. Bound the
                // estimated reserve by the 24 kHz playback clock as well.
                let mut reply = None;
                let reserve = std::sync::Mutex::new(std::time::Instant::now());
                while let Ok((id, text)) = jobs.recv() {
                    let cancelled = || current.load(Ordering::Acquire) != id;
                    if cancelled() {
                        continue;
                    }
                    let send = |mut v| -> Result<()> {
                        while !cancelled() {
                            match out.try_send((id, v)) {
                                Ok(_) => break,
                                Err(TrySendError::Full((_, r))) => {
                                    v = r;
                                    thread::sleep(Duration::from_millis(3))
                                }
                                Err(_) => break,
                            }
                        }
                        Ok(())
                    };
                    if reply != Some(id) {
                        reply = Some(id);
                        *reserve.lock().unwrap() = std::time::Instant::now();
                    }
                    let r = voice.stream_scheduled(
                        &text,
                        cancelled,
                        |pcm| {
                            let duration = Duration::from_secs_f64(pcm.len() as f64 / 24000.);
                            send(Response::Audio(pcm))?;
                            let mut until = reserve.lock().unwrap();
                            *until = (*until).max(std::time::Instant::now()) + duration;
                            Ok(())
                        },
                        || {
                            urgent.load(Ordering::Relaxed)
                                || reserve
                                    .lock()
                                    .unwrap()
                                    .saturating_duration_since(std::time::Instant::now())
                                    <= Duration::from_millis(320)
                        },
                    );
                    let _ = send(match r {
                        Ok(()) => Response::Done,
                        Err(e) => Response::Error(e.to_string()),
                    });
                }
            }
        });
        start.recv()??;
        Ok(Self {
            tx: Some(tx),
            rx,
            epoch,
            low_audio,
            handle: Some(handle),
        })
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.epoch.store(u64::MAX, Ordering::Release);
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
#[derive(Default)]
struct Gate {
    prob: VecDeque<f32>,
    pending: bool,
    speech: usize,
    quiet: usize,
    grace: usize,
}
impl Gate {
    fn update(&mut self, p: f32, loud: bool, speaking: bool, preset: &Value) -> bool {
        if loud {
            self.speech += 1;
            self.quiet = 0
        } else {
            self.quiet += 1;
            if self.quiet > 1 {
                self.speech = 0
            }
        }
        if !speaking {
            self.prob.clear();
            self.pending = false;
            self.grace = 0;
            return false;
        }
        self.prob.push_back(p);
        if self.prob.len() > n(preset, "yield_window") as usize {
            self.prob.pop_front();
        }
        let score = 1. - self.prob.iter().map(|p| 1. - p).product::<f32>();
        let armed = self.pending || score >= preset["yield_threshold"].as_f64().unwrap() as f32;
        let confirmed = self.speech >= n(preset, "min_user_speech_frames") as usize;
        let fires = armed
            && (confirmed
                || self.grace > 0 && score >= preset["yield_threshold"].as_f64().unwrap() as f32);
        if confirmed {
            self.grace = preset["yield_speech_grace_frames"].as_u64().unwrap_or(3) as usize
        } else {
            self.grace = self.grace.saturating_sub(1)
        }
        self.pending = !fires && armed && self.speech > 0;
        fires
    }
}
// Track sudden slowdowns immediately, then decay over subsequent real frames.
fn estimate(previous: Duration, measured: Duration) -> Duration {
    measured.max((previous * 7 + measured) / 8)
}
fn spare(elapsed: Duration, cost: Duration) -> bool {
    !cost.is_zero() && elapsed + cost + cost / 5 < Duration::from_millis(80)
}

#[derive(Default)]
pub struct Timings {
    pub paired: bool,
    pub reused: bool,
    pub wait: Duration,
    pub hold: Duration,
    pub listener: Duration,
    pub fusion: Duration,
    pub thinker: Duration,
    pub yield_head: Duration,
    pub tokens: usize,
    pub yielded: Option<std::time::Instant>,
}
struct Preview {
    row: Vec<f32>,
    cache: Cache,
    output: (A, A),
}

// Four continuous 80 ms frames can be an entire first greeting. Retain
// the existing confirmation for subsequent turns and the quiet-time gate.
fn should_prompt(reply: u64, run: usize) -> bool {
    run >= 5 || (reply == 0 && run >= 4)
}

// Agent calls expose exactly one tool with one free-form argument. Let the
// model choose when to open it and what to ask, and supply the fixed syntax.
const DELEGATE_HEADER: &str = "\n<function=delegate>\n<parameter=task>\n";
const DELEGATE_FOOTER: &str = "\n</function>\n";

enum CallUpdate {
    Direct(String),
    Result(String),
    Stopped(String),
}

pub struct Session {
    delegate_only: bool,
    preview: Option<Preview>,
    pub timing: Timings,
    decode_cost: Duration,
    lm: Thinker,
    cache: Cache,
    heads: Heads,
    listener: Option<Listener>,
    remote: bool,
    phrases: usize,
    worker: Option<Worker>,
    preset: Value,
    pad: u32,
    start: u32,
    end: u32,
    tool_open: u32,
    tool_close: u32,
    prev: u32,
    pub reply: u64,
    open: bool,
    active: bool,
    consume: bool,
    gate: Gate,
    recent: VecDeque<(A, bool, bool)>,
    replay: Vec<A>,
    text: Vec<u32>,
    printed: usize,
    spoken: usize,
    tool: Option<Vec<u32>>,
    call: u64,
    pending: VecDeque<String>,
    jobs: usize,
    generated: usize,
    played: usize,
    events: Vec<Event>,
    direct: bool,
    updates: VecDeque<CallUpdate>,
    last_phrase: Option<String>,
    silent_stop: bool,
    inserts: VecDeque<String>,
    lag: f32,
    quiet: usize,
    run: usize,
    force: bool,
    answered: bool,
    result_wait: Option<usize>,
    pub last_yield: f32,
    pub rms: f32,
}
impl Session {
    pub fn open(
        dir: &Path,
        system: &str,
        reference: Option<Reference>,
        tools: bool,
    ) -> Result<Self> {
        Ok(Self::open_pipeline(dir, system, reference, tools, None)?.0)
    }
    pub fn open_pipeline(
        dir: &Path,
        system: &str,
        reference: Option<Reference>,
        tools: bool,
        models: Option<&Path>,
    ) -> Result<(Self, Option<crate::listener::ane::Encoder>)> {
        Self::load(dir, system, reference, tools, models, false)
    }
    pub fn open_remote(dir: &Path, system: &str, delegate: bool) -> Result<Self> {
        let prompt = if delegate {
            let tool = serde_json::json!({"type":"function","function":{"name":"delegate","description":"Ask the background agent to work on the user’s computer. Use for file operations, commands, coding, searches and fresh information. Include necessary details.","parameters":{"type":"object","properties":{"task":{"type":"string"}},"required":["task"]}}});
            format!(
                "You are provided with the following tools:\n\n<tools>\n{tool}\n</tools>\n{system}"
            )
        } else {
            system.to_owned()
        };
        let mut session = Self::load(dir, &prompt, None, false, None, true)?.0;
        session.delegate_only = delegate;
        Ok(session)
    }
    fn load(
        dir: &Path,
        system: &str,
        reference: Option<Reference>,
        tools: bool,
        models: Option<&Path>,
        remote: bool,
    ) -> Result<(Self, Option<crate::listener::ane::Encoder>)> {
        // Load Core ML before the GPU models so compilation cannot evict warmed pages.
        let opening = std::time::Instant::now();
        let (listener, mut encoder) = match models {
            Some(path) => (None, Some(crate::listener::ane::Encoder::load(dir, path)?)),
            None if remote => (None, None),
            None => (Some(Listener::load(dir)?), None),
        };
        if profiling() {
            eprintln!("listener ready {:?}", opening.elapsed());
        }
        let c = config(dir.join("amphionlive.json"))?;
        let pad = n(&c, "pad_id") as u32;

        let mut s = Self {
            delegate_only: false,
            preview: None,
            timing: Timings::default(),
            decode_cost: Duration::ZERO,
            lm: Thinker::load(dir)?,
            cache: Cache::default(),
            heads: Heads::load(dir)?,
            listener,
            remote,
            phrases: 0,
            worker: None,
            preset: c["decode_preset"].clone(),
            pad,
            start: n(&c, "im_start_id") as _,
            end: n(&c, "im_end_id") as _,
            tool_open: n(&c, "tool_open_id") as _,
            tool_close: n(&c, "tool_close_id") as _,
            prev: pad,
            reply: 0,
            open: false,
            active: false,
            consume: false,
            gate: Gate::default(),
            recent: VecDeque::new(),
            replay: vec![],
            text: vec![],
            printed: 0,
            spoken: 0,
            tool: None,
            call: 0,
            pending: VecDeque::new(),
            jobs: 0,
            generated: 0,
            played: 0,
            events: vec![],
            direct: false,
            updates: VecDeque::new(),
            last_phrase: None,
            silent_stop: false,
            inserts: VecDeque::new(),
            lag: 0.,
            quiet: 0,
            run: 0,
            force: false,
            answered: true,
            result_wait: None,
            last_yield: 0.,
            rms: 0.,
        };
        if tools {
            s.prefill(&message("system","You are provided with the following tools:\n\n<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"mock\",\"description\":\"Run a delayed test request\",\"parameters\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}}}\n</tools>"))?;
        }
        let system = if tools {
            format!("{system}\nUse the available mock tool whenever the user requests a test. Call the tool after briefly acknowledging the request. Do not claim success until the tool returns a result. Read results to the user.")
        } else {
            system.to_owned()
        };
        s.prefill(&message("system", &system))?;
        if profiling() {
            eprintln!("thinker ready after {:?}", opening.elapsed());
        }
        s.worker = reference.map(Worker::new).transpose()?;
        s.warmup(encoder.as_mut())?;
        Ok((s, encoder))
    }

    fn warmup(&self, encoder: Option<&mut crate::listener::ane::Encoder>) -> Result<()> {
        // MLX clones share the weights. Only these local histories and KV
        // positions advance. No synthetic audio enters the live session.
        let start = std::time::Instant::now();
        let mut heads = self.heads.clone();
        let mut cache = self.cache.clone();
        let enc = if self.remote {
            ops::zeros_dtype(&[1, 1, 1024], D::Float32)?
        } else if let Some(encoder) = encoder {
            encoder.warmup()?
        } else {
            self.listener
                .as_ref()
                .context("missing Listener")?
                .clone()
                .step(&[0.; crate::listener::FRAME])?
                .context("Listener did not prime")?
        };
        let text = self.lm.embed(&[self.pad])?.as_dtype(D::Float32)?;
        let u = heads.project(&enc)?;
        let emb = heads.fuse(&text, &u, true)?;
        let (h, logits) = self.lm.forward(&emb, &mut cache)?;
        heads.yield_logit(&h, &enc)?;
        best(&logits)?;
        // First assistant header uses a short multi-token prefill.
        let header = self.lm.embed(&self.lm.ids(HEADER)?)?.as_dtype(D::Float32)?;
        let input = heads.fuse(
            &header,
            &ops::zeros_dtype(header.shape(), D::Float32)?,
            false,
        )?;
        let (_, logits) = self.lm.forward(&input, &mut cache)?;
        best(&logits)?;
        if profiling() {
            eprintln!("session warmup {:?}", start.elapsed());
        }
        Ok(())
    }
    fn text_embedding(&mut self, ids: &[u32]) -> Result<A> {
        let t = self.lm.embed(ids)?.as_dtype(D::Float32)?;
        self.heads
            .fuse(&t, &ops::zeros_dtype(t.shape(), D::Float32)?, false)
    }
    fn words(&mut self, ids: &[u32]) -> Result<A> {
        let emb = self.text_embedding(ids)?;
        Ok(self.lm.forward(&emb, &mut self.cache)?.1)
    }
    fn prefill(&mut self, s: &str) -> Result<()> {
        for ids in self.lm.ids(s)?.chunks(48) {
            // Warm the output projection once before accepting audio.
            if self.cache.pos == 0 {
                self.words(ids)?;
            } else {
                let emb = self.text_embedding(ids)?;
                self.lm.advance(&emb, &mut self.cache)?;
            }
        }
        Ok(())
    }
    pub fn answer_directly(&mut self, question: &str) {
        self.updates.push_back(CallUpdate::Direct(message(
            "user",
            &format!("Answer briefly yourself without tools. If unsure, say so. {question}"),
        )));
    }
    pub fn task_stopped(&mut self, id: u64, task: &str) {
        self.updates.push_back(CallUpdate::Stopped(message(
            "tool",
            &format!("Task {id} ({task}) cancelled by user. No result. Do not announce or retry."),
        )));
    }
    pub fn task_result(&mut self, id: u64, task: &str, text: &str) {
        self.updates.push_back(CallUpdate::Result(message(
            "tool",
            &format!("result done {id} ({task}) {text} Briefly announce only this result. Omit other tasks."),
        )));
    }
    fn select_token(&self, logits: &A, first: bool) -> Result<u32> {
        let token = best(logits)?;
        let allowed = |id| !(self.direct && id == self.tool_open || first && id == self.pad);
        if allowed(token) {
            return Ok(token);
        }
        Ok(logits
            .as_slice::<f32>()
            .iter()
            .enumerate()
            .filter(|(i, _)| allowed(*i as u32))
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32)
    }
    pub fn inject(&mut self, s: &str) {
        self.inserts.push_back(message("user", s))
    }
    pub fn progress(&mut self, id: u64, s: &str) {
        self.inserts
            .push_back(message("tool", &format!("progress {id} {s}")))
    }
    pub fn result(&mut self, id: u64, s: &str) {
        self.inserts
            .push_back(message("tool", &format!("result done {id} {s}")));
        self.result_wait = Some(0)
    }
    pub fn acknowledge(&mut self, id: u64, count: usize) {
        if id == self.reply {
            self.played = (self.played + count).min(self.generated)
        }
    }
    pub fn busy(&self) -> bool {
        !self.updates.is_empty() || self.turn_busy()
    }
    fn turn_busy(&self) -> bool {
        self.active || self.tool.is_some() || !self.inserts.is_empty() || self.result_wait.is_some()
    }
    pub fn cancel(&mut self) {
        self.preview = None;
        self.last_phrase = None;
        if !self.active && self.tool.is_none() {
            return;
        }
        if let Some(w) = &self.worker {
            w.epoch.store(0, Ordering::Release)
        }
        self.events.retain(|e| !matches!(e, Event::Audio(..)));
        self.events.push(Event::Cancelled {
            reply: self.reply,
            played: self.played,
            unheard: self.generated - self.played,
        });
        self.consume = self.open;
        if self.open {
            let mut quiet = 0;
            let mut start = None;
            for (i, (_, speech, _)) in self.recent.iter().enumerate().rev() {
                if *speech {
                    quiet = 0;
                    start = Some(i)
                } else {
                    quiet += 1;
                    if quiet > 3 && start.is_some() {
                        break;
                    }
                }
            }
            if let Some(i) = start {
                self.replay = self
                    .recent
                    .iter()
                    .skip(i)
                    .filter(|r| !r.2)
                    .map(|r| r.0.clone())
                    .rev()
                    .take(25)
                    .collect();
                self.replay.reverse();
            }
        }
        self.active = false;
        self.open = false;
        self.direct = false;
        self.tool = None;
        self.prev = self.pad;
        self.jobs = 0;
        self.pending.clear();
        self.gate = Gate::default();
    }
    fn pump(&mut self) -> Result<()> {
        if let Some(w) = &self.worker {
            while let Some(text) = self.pending.pop_front() {
                match w.tx.as_ref().unwrap().try_send((self.reply, text)) {
                    Ok(()) => self.jobs += 1,
                    Err(TrySendError::Full((_, t))) => {
                        self.pending.push_front(t);
                        break;
                    }
                    Err(_) => anyhow::bail!("speech worker stopped"),
                }
            }
            while self.generated - self.played < 24000 {
                let (id, r) = match w.rx.try_recv() {
                    Ok(x) => x,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(_) => anyhow::bail!("speech worker disconnected"),
                };
                if id != self.reply || !self.active {
                    continue;
                }
                match r {
                    Response::Audio(pcm) => {
                        self.generated += pcm.len();
                        self.events.push(Event::Audio(id, pcm))
                    }
                    Response::Done => self.jobs -= 1,
                    Response::Error(e) => anyhow::bail!("synthesis failed: {e}"),
                }
            }
            // Use the playback acknowledgements, including any samples just delivered.
            w.low_audio.store(
                self.generated.saturating_sub(self.played) <= 3840,
                Ordering::Relaxed,
            );
        }
        if self.active
            && !self.open
            && self.pending.is_empty()
            && self.jobs == 0
            && self.generated == self.played
        {
            self.active = false;
            self.events.push(Event::Finished(self.reply))
        }
        Ok(())
    }
    pub fn poll(&mut self) -> Result<Vec<Event>> {
        self.pump()?;
        Ok(std::mem::take(&mut self.events))
    }
    fn emit(&mut self, done: bool) -> Result<()> {
        let text = self.lm.decode(&self.text)?;
        if text.ends_with('\u{fffd}') {
            return Ok(());
        }
        if let Some(delta) = text.get(self.printed..).filter(|s| !s.is_empty()) {
            self.events.push(Event::Text(self.reply, delta.to_owned()));
            self.printed = text.len()
        }
        if self.remote || self.worker.is_some() {
            let rest = &text[self.spoken..];
            let cut = if done {
                rest.len()
            } else {
                speech_boundary(rest)
            };
            let phrase = rest[..cut].trim();
            if !phrase.is_empty() && !phrase.contains(['<', '>']) {
                if self.last_phrase.as_deref() == Some(phrase)
                    && phrase.split_whitespace().count() >= 4
                {
                    self.spoken += cut;
                    return Ok(());
                }
                if self.last_phrase.is_some() {
                    self.last_phrase = Some(phrase.to_owned());
                }
                ensure!(self.pending.len() < 16, "speech backlog exceeded");
                self.pending.push_back(phrase.to_owned())
            }
            self.spoken += cut;
        }
        Ok(())
    }
    pub fn process_encoded(
        &mut self,
        pcm: &[f32],
        frame_start: std::time::Instant,
        row: &[f32],
        elapsed: Duration,
    ) -> Result<Vec<Event>> {
        ensure!(
            self.listener.is_none() && row.len() == 1024 && pcm.len() == crate::listener::FRAME
        );
        self.process_inner(pcm, None, frame_start, Some((row, elapsed)), None)
    }
    pub fn process_with_preview(
        &mut self,
        pcm: &[f32],
        frame_start: std::time::Instant,
        row: &[f32],
        elapsed: Duration,
        next: &[f32],
    ) -> Result<Vec<Event>> {
        ensure!(
            self.listener.is_none()
                && row.len() == 1024
                && next.len() == 1024
                && pcm.len() == crate::listener::FRAME
        );
        self.process_inner(pcm, None, frame_start, Some((row, elapsed)), Some(next))
    }
    pub fn process(&mut self, pcm: &[f32]) -> Result<Vec<Event>> {
        self.process_at(pcm, std::time::Instant::now())
    }
    /// Include queue age in the optional token budget.
    pub fn process_at(
        &mut self,
        pcm: &[f32],
        frame_start: std::time::Instant,
    ) -> Result<Vec<Event>> {
        self.process_inner(pcm, None, frame_start, None, None)
    }
    pub fn remote_frame(&mut self, row: &[f32], rms: f32) -> Result<Vec<Event>> {
        self.remote_frame_with_preview(row, rms, None)
    }
    pub fn remote_frame_with_preview(
        &mut self,
        row: &[f32],
        rms: f32,
        next: Option<&[f32]>,
    ) -> Result<Vec<Event>> {
        ensure!(
            self.remote
                && next.is_none_or(|r| r.len() == 1024 && r.iter().all(|v| v.is_finite()))
                && row.len() == 1024
                && row.iter().all(|v| v.is_finite())
                && (0.0..=16.0).contains(&rms)
        );
        self.process_inner(
            &[],
            Some(rms),
            std::time::Instant::now(),
            Some((row, Duration::ZERO)),
            next,
        )
    }
    pub fn take_phrase(&mut self) -> Option<(u64, usize, String)> {
        if !self.remote {
            return None;
        }
        let text = self.pending.pop_front()?;
        self.phrases += 1;
        self.jobs += 1;
        Some((self.reply, self.phrases, text))
    }
    pub fn phrase_played(&mut self, reply: u64, phrase: usize) -> Result<()> {
        if self.remote && self.active && self.reply == reply {
            ensure!(
                self.jobs > 0 && phrase == self.phrases - self.jobs + 1,
                "unexpected playback confirmation"
            );
            self.jobs -= 1;
        }
        Ok(())
    }
    fn process_inner(
        &mut self,
        pcm: &[f32],
        rms: Option<f32>,
        frame_start: std::time::Instant,
        encoded: Option<(&[f32], Duration)>,
        next: Option<&[f32]>,
    ) -> Result<Vec<Event>> {
        self.timing = Timings::default();
        self.pump()?;
        let waiting = std::time::Instant::now();
        let _guard = acquire(true);
        let locked = std::time::Instant::now();
        self.timing.wait = locked - waiting;
        // No first-row side effect is speculated. Every queued control
        // operation invalidates reuse before it can change the cache.
        let eligible = encoded.is_some()
            && !self.open
            && self.tool.is_none()
            && !self.consume
            && self.replay.is_empty()
            && self.updates.is_empty()
            && self.inserts.is_empty()
            && self.result_wait.is_none()
            && self.prev == self.pad;
        let cached = self.preview.take().filter(|p| {
            eligible
                && p.cache.pos == self.cache.pos + 1
                && encoded.is_some_and(|(row, _)| p.row == row)
        });
        let next = next.filter(|_| eligible && self.lm.can_pair(&self.cache));
        let enc = if let Some((row, elapsed)) = encoded {
            self.timing.listener = elapsed;
            Some(A::from_slice(row, &[1, 1, 1024]))
        } else {
            let enc = self
                .listener
                .as_mut()
                .context("Listener is detached")?
                .step(pcm)?;
            self.timing.listener = locked.elapsed();
            enc
        };
        let result = match enc {
            Some(enc) => self.process_locked(
                rms.unwrap_or_else(|| (pcm.iter().map(|x| x * x).sum::<f32>() / 1280.).sqrt()),
                frame_start,
                enc,
                next,
                cached,
            ),
            None => self.poll(),
        };
        self.timing.hold = locked.elapsed();
        result
    }
    fn process_locked(
        &mut self,
        rms: f32,
        frame_start: std::time::Instant,
        enc: A,
        next: Option<&[f32]>,
        cached: Option<Preview>,
    ) -> Result<Vec<Event>> {
        use std::time::Instant;
        let voice = self.lag >= 0.01;
        let loud = self.lag >= 0.02;
        self.rms = rms;
        self.lag = self.rms;
        if voice {
            self.silent_stop = false;
            self.last_phrase = None;
            self.answered = false;
            self.quiet = 0;
            if !self.active {
                self.run += 1;
                self.force |= should_prompt(self.reply, self.run)
            }
        } else {
            self.quiet += 1;
            self.run = 0
        }
        if !self.turn_busy() && !self.consume && self.replay.is_empty() && self.quiet >= 3 {
            if let Some(update) = self.updates.pop_front() {
                self.direct = matches!(update, CallUpdate::Direct(_));
                self.last_phrase.get_or_insert_with(String::new);
                self.silent_stop = matches!(update, CallUpdate::Stopped(_)) && self.answered;
                if !matches!(update, CallUpdate::Stopped(_)) {
                    self.result_wait = Some(0);
                }
                match update {
                    CallUpdate::Direct(s) | CallUpdate::Result(s) | CallUpdate::Stopped(s) => {
                        self.prefill(&s)?
                    }
                }
            }
        }
        while !self.direct {
            let Some(s) = self.inserts.pop_front() else {
                break;
            };
            self.prefill(&s)?
        }
        let fusion = Instant::now();
        let consumed = std::mem::take(&mut self.consume);
        let closed = !consumed && (self.prev == self.pad || (!self.open && self.prev != self.end));
        let text = if consumed {
            self.heads.control()?
        } else {
            self.lm.embed(&[self.prev])?.as_dtype(D::Float32)?
        };
        let u = self.heads.project(&enc)?;
        // Tool syntax is decoded through the zero-user channel. Keep observing
        // real audio for the yield head and replay while the envelope is open.
        let emb = if self.tool.is_some() {
            self.heads
                .fuse(&text, &ops::zeros_dtype(text.shape(), D::Float32)?, false)?
        } else {
            self.heads.fuse(&text, &u, closed)?
        };
        if self.active {
            self.recent.push_back((u, loud, closed));
            if self.recent.len() > 64 {
                self.recent.pop_front();
            }
        }
        if profiling() {
            emb.eval()?;
        }
        self.timing.fusion = fusion.elapsed();
        let decode = Instant::now();
        let mut speculative = None;
        let (h, logits) = if let Some(p) = cached {
            self.cache = p.cache;
            self.timing.reused = true;
            p.output
        } else if let Some(row) = next {
            // Use the same sequential fusion window as ordinary inference.
            // The real yield and fusion histories advance once per real frame.
            let mut heads = self.heads.clone();
            let projected = heads.project(&A::from_slice(row, &[1, 1, 1024]))?;
            let other = heads.fuse(&text, &projected, true)?;
            let [first, second] = self
                .lm
                .forward_pair(&cat(&emb, &other, 1)?, &mut self.cache)?;
            speculative = Some(Preview {
                row: row.to_vec(),
                cache: self.cache.retain_first(),
                output: second,
            });
            self.timing.paired = true;
            first
        } else {
            self.lm.forward(&emb, &mut self.cache)?
        };
        self.timing.thinker = decode.elapsed();
        if !self.timing.paired && !self.timing.reused {
            self.decode_cost = estimate(self.decode_cost, self.timing.thinker);
        }
        if consumed && !self.replay.is_empty() {
            let r = ops::concatenate_axis(&self.replay, 1)?;
            self.replay.clear();
            let f = self.heads.fuse(&r, &r, true)?;
            self.lm.advance(&f, &mut self.cache)?;
        }
        let yield_start = Instant::now();
        self.last_yield = 1. / (1. + (-self.heads.yield_logit(&h, &enc)?).exp());
        self.timing.yield_head = yield_start.elapsed();
        if self.gate.update(
            self.last_yield,
            loud,
            self.active && !self.text.is_empty(),
            &self.preset,
        ) {
            self.timing.yielded = Some(Instant::now());
            self.cancel();
            return self.poll();
        }
        let mut tok = self.select_token(&logits, false)?;
        let b = &self.preset["bias_window"];
        // Offer the model its trained start bias sooner after sustained speech.
        // The model must still choose im_start. Yield settings are unchanged.
        let start_window = b[0].as_u64().unwrap();
        let start_window = if self.force {
            start_window.min(4)
        } else {
            start_window
        };
        if !self.open
            && !self.answered
            && tok == self.pad
            && (start_window..=b[1].as_u64().unwrap()).contains(&(self.quiet as u64))
        {
            let values = logits.as_slice::<f32>();
            if values[self.start as usize]
                > values[self.pad as usize] + self.preset["start_pad_bias"].as_f64().unwrap() as f32
            {
                tok = self.start
            }
        }
        if let Some(t) = self.result_wait.as_mut() {
            if voice || self.active {
                *t = 0
            } else {
                *t += 1
            }
        }
        if tok == self.pad
            && !self.active
            && (self.force && self.quiet >= 20 || self.result_wait.is_some_and(|t| t >= 19))
        {
            tok = self.start
        }
        if consumed || (self.silent_stop && self.result_wait.is_none()) {
            tok = self.pad
        }
        if tok == self.pad {
            self.preview = speculative;
        }
        if let Some(mut ids) = self.tool.take() {
            ids.push(tok);
            if self.delegate_only && tok < self.pad && self.lm.decode(&[tok])?.contains('>') {
                let body = self.lm.decode(&ids)?;
                if body.trim_end().ends_with("</parameter>") {
                    // The final argument token hasn't entered the cache yet.
                    let mut tail = vec![tok];
                    tail.extend(self.lm.ids(DELEGATE_FOOTER)?);
                    ids.extend_from_slice(&tail[1..]);
                    ids.push(self.tool_close);
                    let emb = self.text_embedding(&tail)?;
                    self.lm.advance(&emb, &mut self.cache)?;
                    tok = self.tool_close;
                }
            }
            if tok == self.tool_close
                || tok == self.end
                || tok == self.pad
                || tok == self.start
                || tok == self.tool_open
                || ids.len() >= 512
            {
                let raw = self
                    .lm
                    .tokenizer
                    .decode(&ids, false)
                    .map_err(anyhow::Error::msg)?;
                if let Some((name, args)) = parse_tool(&raw) {
                    self.call += 1;
                    self.events.push(Event::Tool(self.call, name, args))
                } else {
                    if self.delegate_only {
                        // Keep speech and task contents out of the service log.
                        eprintln!(
                            "Delegate rejected: tokens={} parameter_closed={} tool_closed={}",
                            ids.len(),
                            raw.contains("</parameter>"),
                            tok == self.tool_close
                        );
                    }
                    self.events
                        .push(Event::Warning("invalid tool call discarded".into()))
                }
                if tok == self.tool_close {
                    let emb = self.text_embedding(&[tok])?;
                    self.lm.advance(&emb, &mut self.cache)?;
                }
                tok = self.end;
            } else {
                self.tool = Some(ids);
            }
        } else {
            if tok == self.start && !self.open {
                if self.active {
                    self.cancel()
                }
                self.reply += 1;
                self.active = true;
                self.open = true;
                self.text.clear();
                self.recent.clear();
                self.printed = 0;
                self.spoken = 0;
                self.phrases = 0;
                self.generated = 0;
                self.played = 0;
                self.run = 0;
                self.force = false;
                self.answered = true;
                if self.inserts.is_empty() {
                    self.result_wait = None;
                }
                if let Some(w) = &self.worker {
                    w.epoch.store(self.reply, Ordering::Release)
                }
                let ids = self.lm.ids(HEADER)?;
                let l = self.words(&ids)?;
                tok = self.select_token(&l, true)?;
            }
            // Spend spare time on at most one extra text-only slot before
            // the first clause. Always process real audio and yield first.
            for step in 0..=1 {
                if tok == self.tool_open {
                    self.emit(true)?;
                    let mut ids = vec![tok];
                    if self.delegate_only {
                        ids.extend(self.lm.ids(DELEGATE_HEADER)?);
                        // The next real frame consumes the last header token.
                        let (last, prefix) = ids.split_last().unwrap();
                        let emb = self.text_embedding(prefix)?;
                        self.lm.advance(&emb, &mut self.cache)?;
                        tok = *last;
                    }
                    self.tool = Some(ids);
                    break;
                }
                if !self.open || tok >= self.pad {
                    break;
                }
                self.timing.tokens += 1;
                self.text.push(tok);
                self.emit(false)?;
                if step == 1
                    || (!self.remote && self.worker.is_none())
                    || self.spoken > 0
                    || self.text.len() >= 16
                    || voice
                    || self.rms >= 0.01
                    || !spare(frame_start.elapsed(), self.decode_cost)
                {
                    break;
                }
                let extra = Instant::now();
                let extra_logits = self.words(&[tok])?;
                tok = self.select_token(&extra_logits, false)?;
                self.decode_cost = estimate(self.decode_cost, extra.elapsed());
            }
        }
        if self.text.len() >= 512 && self.open {
            tok = self.end
        }
        if tok == self.end && self.open {
            self.open = false;
            self.direct = false;
            self.emit(true)?
        }
        self.prev = tok;
        self.poll()
    }
    pub fn close(mut self) -> Vec<Event> {
        self.cancel();
        self.events
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn phone_delegate_envelope_requires_a_complete_argument() {
        let call = |body: &str| {
            parse_tool(&format!(
                "<tool_call>{DELEGATE_HEADER}{body}{DELEGATE_FOOTER}</tool_call>"
            ))
        };
        let (name, args) = call("List files in ~/Projects.\n</parameter>").unwrap();
        assert_eq!(name, "delegate");
        assert_eq!(
            args["task"].as_str().unwrap().trim(),
            "List files in ~/Projects."
        );
        assert!(call("List files in").is_none());
        assert!(call("one</parameter><parameter=task>two</parameter>").is_none());
    }

    #[test]
    fn repeated_delegate_closer_preserves_only_complete_requests() {
        let start = "<tool_call><function=delegate><parameter=task>list files";
        let end = "</function></function></tool_call>";
        let call = format!("{start}</parameter>{end}");
        let (name, args) = parse_tool(&call).unwrap();
        assert_eq!(name, "delegate");
        assert_eq!(args["task"], "list files");
        assert!(parse_tool(&format!("{start}{end}")).is_none());
        assert!(parse_tool(&format!(
            "{start}</parameter><parameter=task>other</parameter>{end}"
        ))
        .is_none());
        assert!(parse_tool(&format!(
            "{start}</parameter></function><function=other>{end}"
        ))
        .is_none());
        assert!(parse_tool(&format!("{start}</parameter></function>")).is_none());
    }

    #[test]
    fn extra_token_budget() {
        let ms = Duration::from_millis;
        assert!(!spare(ms(10), Duration::ZERO));
        assert!(spare(ms(50), ms(20)));
        assert!(!spare(ms(44), ms(30)));
        assert!(!spare(ms(5), estimate(ms(10), ms(80))));
        assert!(estimate(ms(80), ms(20)) > ms(20));
    }
    #[test]
    fn short_greeting() {
        assert!(!should_prompt(0, 3));
        assert!(should_prompt(0, 4));
        assert!(!should_prompt(1, 4));
        assert!(should_prompt(1, 5));
    }
    #[test]
    fn sentence_boundaries() {
        let list = "Tokyo has many attractions, including Meiji Shrine, Tokyo Tower, and Shibuya Crossing.";
        for (i, _) in list.char_indices() {
            assert_eq!(speech_boundary(&list[..i]), 0);
        }
        assert_eq!(speech_boundary(list), list.len());
        assert_eq!(speech_boundary("Tea, or coffee? More"), 15);
        assert_eq!(speech_boundary("One sentence. Another"), 13);
        assert_eq!(speech_boundary("第一，第二。"), "第一，第二。".len());
    }
    #[test]
    fn streaming_list_boundaries() {
        for phrase in [
            "Sure, here are the 50 U.S. states:",
            "Alabama, Alaska;",
            "Arizona, Arkansas.",
        ] {
            for (i, _) in phrase.char_indices() {
                assert_eq!(speech_boundary(&phrase[..i]), 0);
            }
            assert_eq!(speech_boundary(&format!("{phrase} Next")), phrase.len());
        }
        for text in ["Meet at 10:30", "See https://example.org", "Use a;b"] {
            for i in 1..=text.len() {
                assert_eq!(speech_boundary(&text[..i]), 0);
            }
        }
    }
    #[test]
    fn stable_speech() {
        assert_eq!(speech_boundary("The capital is Paris."), 21);
        for text in [
            "Dr.",
            "The total is 3.",
            "Unfinished",
            "<tool_call>hello!",
            "Visit example.com",
        ] {
            assert_eq!(speech_boundary(text), 0, "{text}")
        }
        assert_eq!(speech_boundary("Hello! More"), 6);
    }
    #[test]
    fn tools() {
        assert_eq!(
            parse_tool(
                "<tool_call><function=mock><parameter=text>hi</parameter></function></tool_call>"
            )
            .unwrap()
            .1["text"],
            "hi"
        );
        assert!(parse_tool("<tool_call>partial").is_none())
    }
    #[test]
    fn interruptions() {
        let preset = serde_json::json!({"min_user_speech_frames":3,"yield_window":3,"yield_threshold":0.005});
        let mut g = Gate::default();
        for _ in 0..2 {
            for _ in 0..8 {
                assert!(!g.update(0., true, true, &preset))
            }
            g.update(0., false, false, &preset);
            g.update(0., false, false, &preset);
            assert!(!g.update(0.01, true, true, &preset));
            assert!(!g.update(0., true, true, &preset));
            assert!(g.update(0., true, true, &preset));
            g = Gate::default();
        }
    }
}
