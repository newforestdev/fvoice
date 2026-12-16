# fvoice

See the [optimisation record](OPTIMISATIONS.md) for current decisions, previous
experiments and short comparison runs. See [AGENTS.md](AGENTS.md) for contributor guidance.

## First run on a new Mac

Use an Apple Silicon Mac running macOS Tahoe 26 or later. This setup uses
the 4B model and was tested on a 16 GB M1. Allow at least 20 GB free for
weights, builds and model caches, plus space for Xcode. Keep several GB
free on the startup disk even if the checkout is on an external drive.

1. Install Xcode, open it once and install the Metal Toolchain in Xcode
   Settings → Components. Install Rust with Cargo, CMake and the Hugging
   Face CLI (`hf`). The build also uses Swift and Ruby.
2. Clone the repo and download the two model bundles. If you already have
   this checkout, start in its root and skip the first two commands.

```sh
git clone https://github.com/newforestdev/fvoice.git
cd fvoice
hf download AmphionLive/AmphionLive-1.0-4B-MLX-4bit \
  --revision 284e4889d00ff41fb66a0cc86111dc07788b45f6 \
  --local-dir ../fvoice-models/AmphionLive-1.0-4B-MLX-4bit
hf download mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit \
  --revision 0d6bb6fe33f92d47a507e23b9148940e8366ab5b \
  --local-dir models/qwen-base
```

3. Build and test with the included recording. Stay in the repo root.

```sh
./bootstrap.sh
./target/release/speech bench --backbone 4b --frames 127 \
  --input validation/question.wav --voice-ref validation/voice.wav \
  --output target/reply.wav
afplay target/reply.wav
```

Check for `Using asynchronous Core ML Listener` and `Using Core ML waveform decoder`.
The reply should name Paris. Allow several minutes for the first compilation.
If either message is missing, check the model paths and rerun `./bootstrap.sh`.
The executable can use Metal when compiled bundles are missing. It does
not download weights or rebuild missing bundles itself.

4. Start a conversation, grant microphone permission and wait for “Listening”.

```sh
./target/release/speech live --backbone 4b --voice-ref validation/voice.wav
```

Press Ctrl-C to stop. Keep `--backbone 4b` unless you also installed the
default 9B model.

## Models and commands

Run from this directory on Apple Silicon with macOS Tahoe 26 or newer. Keep mlx.metallib beside speech.
The default paths use the adjacent `AmphionLive/mac/models` bundle and
`models/qwen-base`. If the Amphion bundle is absent, the CLI also checks
`../fvoice-models/AmphionLive-1.0-9B-MLX-4bit`. 9B is the default.
Pass `--backbone 4b` to use the installed `AmphionLive-1.0-4B-MLX-4bit`
bundle in either location, including its tokenizer and duplex heads.
Alternatively, `--model-dir PATH` selects a bundle directly and detects the
architecture from its configuration. Both use the same Qwen Base voice model.

The sample voice is synthetic macOS speech. For your own reference, use
`--voice-ref voices/voice.wav`. The CLI automatically reads `voices/voice.txt`.
An explicit `--voice-text FILE` overrides this lookup. If neither is present, Qwen
uses the speaker embedding alone, which may reproduce less of the voice's delivery.
The AmphionLive Nemotron export has only the encoder, so no automatic transcript
is generated. An unreadable or empty transcript produces an error.

```sh
./target/release/speech live --voice-ref validation/voice.wav
./target/release/speech wav --input validation/question.wav --voice-ref validation/voice.wav --voice-text validation/voice.txt --output reply.wav
./target/release/speech chat
./target/release/speech encode --input validation/question.wav --output encoder.npy
./target/release/speech tts --text 'Hello there.' --voice-ref validation/voice.wav --voice-text validation/voice.txt --output hello.wav
./target/release/speech bench --backbone 4b --input validation/question.wav --frames 127
./target/release/speech bench --input validation/question.wav --frames 127 --trace timing.csv
```

In live mode allow microphone access. Wait for “Listening” after the first microphone
frame, then speak. No keyboard input is required. The CLI reports the selected devices,
initial microphone activity and quiet input. Dropped microphone frames are counted
in the shutdown summary. For low levels try `--mic-gain 3`.
For diagnosis, use headphones and `--no-aec` to compare with echo cancellation off.
Before speaker playback the microphone passes through without echo suppression.
 Type a line for written context, /cancel to stop
a response or /quit to exit. Ctrl-C also stops live mode. Optional flags include
--mic and --speaker (exact CoreAudio names), --system-prompt FILE, --transcript FILE,
--no-aec and --mock-tool. The mock result is scheduled 25 frames after a parsed call.
The model may acknowledge a tool request without generating the call.
WAV output contains assistant speech only. Bench runs unpaced and omits TTS unless a voice is supplied.
The session API is in src/session.rs. Acknowledge incremental played sample counts at 24 kHz,
and flush the host playback queue on Cancelled. Attention retains the initial 128 positions
and a rolling suffix after 4096 positions.

## Build details

Bootstrap exports Core ML bundles locally for the default 4B and Qwen Base
models. Rerun it after replacing weights. Custom paths use Metal for the
corresponding component. The 9B Listener stays on Metal. See the
[combined replays](validation/ane-both/README.md).

On first use the Core ML Listener saves its silence history and frontend weights
in `target/ane24/silence-v1.safetensors` (about 29 MB). This happens before
microphone capture. Later runs reuse the file and rebuild it if the source
weights, mel filters or configuration change. Removing the file forces a rebuild.

The project Cargo configuration
targets macOS 26.0 for Rust and the MLX source build. CMake respects Cargo's
job count, so `cargo build --release --locked -j 4` also limits native
compilation on memory-constrained machines. The MLX bindings and Qwen
Base implementation live in [crates](crates/README.md). No separate OminiX
checkout or patch is required. For a fresh native build install CMake and Xcode
with the Metal compiler. CMake fetches Apple MLX v0.32.0. Alternatively set
`MLX_PREBUILT_PATH` to a directory containing compatible static libraries
(`libmlx.a`, `libmlxc.a`, `libgguflib.a`) and `mlx.metallib`. A local
`.mlx-native/` directory is detected automatically. Native binaries, models
and personal voices are excluded from Git.

Run `cargo test --release` for unit tests. With Metal and the local Qwen model,
run `cargo test --release --test decoder_stream -- --ignored --nocapture --test-threads=1` to
compare streaming output with a continuous decode, including a one-frame tail.
The Qwen checkpoint is mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit at revision
0d6bb6fe33f92d47a507e23b9148940e8366ab5b. The executable runs offline.
Python files under validation are optional upstream comparisons only.

The original validation baseline on M3 Max 48 GB produced the upstream answer on
frame 33. The latency pass offers the start bias after four quiet frames following
sustained speech. While the user is quiet, a frame with spare time can produce one
additional text token before the first speech phrase. This can change the exact reply.
The yield head still receives each real input frame. The extra token must fit within 80 ms including queue age, GPU contention
and a 20% margin on the recent decode cost. TTS splits at sentence endings and at
colons and semicolons followed by whitespace. Commas stay inside the phrase.
Each phrase starts with a copy
of the decoder state conditioned on up to eight reference frames. Audio
decoding starts at two new codec frames and continues in groups of four. Attention and convolution history carry across groups until the phrase ends. Use `--trace timing.csv` for diagnostics.
The first PCM measurement is a software timestamp. Acoustic latency requires a separate measurement.

Before opening capture, the session runs a silent encoder step, a single-token
decode, the yield head and an assistant header on copies of the model state.
Voice mode also primes both decoder chunk sizes. The extra startup time moves
first-use costs ahead of the microphone. The [scheduling results](validation/scheduling.md)
include prewarming time, backlog and estimated gaps between PCM blocks.

A waiting capture frame can take the GPU between groups of TTS prefill layers.
When playback is running low, the worker can produce two codec steps per turn
if the first finishes in under 40 ms. It checks cancellation between steps.
The waveform chunk sizes and voice settings stay the same.

## Performance checks

The [4B duplex measurements](validation/duplex.md) use the recorded
question and synthetic voice. The GPU Listener was faster than the
experimental CPU worker on the M1. The isolated CPU contention test
is still available for hardware comparisons.

```sh
./target/release/speech bench --backbone 4b --input validation/question.wav --frames 127 --voice-ref validation/voice.wav --output gpu.wav --trace gpu.csv
FVOICE_MODEL=../fvoice-models/AmphionLive-1.0-4B-MLX-4bit cargo test --release --lib listener_contention -- --ignored --nocapture
```

Bench runs as fast as possible. The trace measures completion intervals including
time waiting for CPU work. Simulated input backlog after each frame is
`max(0, previous_backlog_ms + frame_ms - 80)`. A fast frame can pay down
existing lag. Time saved before a slowdown cannot offset a future delay.
Live and paced WAV runs instead measure how late each completion is relative
to capture or scheduled arrival plus 80 ms. Their frame timings cover the
session processing call, with input age tracked separately. The 2 s and 10 s
columns average the latest 25 and 125 input frames, using available frames
during startup. A recovery means backlog returned to zero.

`--trace FILE` adds per-frame GPU wait and hold times, Listener, fusion,
Thinker and yield times, emitted text tokens and input queue age. Times are
milliseconds. In normal runs the Thinker includes deferred fusion work.
Set `FVOICE_PROFILE=1` to synchronize the fusion boundary and log TTS
conditioning, memory, GPU scheduling, code prediction and delivery. This
adds synchronization overhead. At shutdown live mode reports dropped microphone
frames, queue peaks, callback times and playback starvation transitions.
WAV playback advances with processed frames. Check queue age for accumulated
lag when the engine cannot sustain 12.5 frames/s. File runs also estimate
playback gaps using the actual arrival time and 24 kHz duration of each PCM
block. This clock starts at the first block of each reply and excludes silence
between replies. The output WAV still contains only the generated samples.

The [Listener and yield measurements](validation/listener-yield.md) cover both
4B and 9B on the M1. GPU listening uses FP16 projection weights and FP32
accumulation. The yield head reuses the previous nine key/value pairs at each
layer. Weights on disk are unchanged.

For optional system sampling, compile the [monitor](validation/monitor.swift)
once and run the benchmark through it. Use a new CSV filename on each run.
It samples GPU utilisation, thermal state, memory pressure, compression and
swap once a second. The speech engine requires no monitor or elevated access.

```sh
swiftc -O validation/monitor.swift -o target/monitor
target/monitor system.csv ./target/release/speech bench --backbone 4b --input validation/question.wav --frames 127 --voice-ref validation/voice.wav --output gpu.wav --trace gpu.csv
```

DeltaNet uses one Metal dispatch per 128-wide layer for both prefill and
single-token decode. Each pair of value heads reads a shared query and key.
Attention
grows its KV buffers in 128-position blocks. The context and absolute RoPE
positions are unchanged. The source build uses MLX's own Metal version and
hardware checks. For a build directory left over from the old Tahoe beta
workaround, run `cargo clean -p mlx-sys --release` once before bootstrap
if the generated MLX device.cpp still contains `PATCHED: Force Metal 3.2`.

Run hardware tests serially with the model path set.

```sh
export FVOICE_MODEL=../fvoice-models/AmphionLive-1.0-9B-MLX-4bit
# Isolated decode, prefill, layer timings, native INT4 and memory
cargo test --release --lib thinker_benchmark -- --ignored --nocapture
# All hardware tests and microbenchmarks in the library
cargo test --release --lib -- --ignored --test-threads=1 --nocapture
cargo test --release --test replay -- --ignored --nocapture
```

The replay defaults to a 60-second development check. Set
`FVOICE_REPLAY_SECONDS=1800` for a 30-minute run. It reports processed
frames, late completions and MLX memory every minute. It preserves input order
when overloaded. A passing test confirms synthesis and completion. Compare
the processed count with 750 per minute and inspect late frames to assess real time.
See the [Thinker benchmark](validation/thinker.md) and the [earlier M1
measurements](validation/m1.md) for observed limits.
