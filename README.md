# fvoice

Run from this directory on Apple Silicon. Keep mlx.metallib beside speech.
The default paths use the adjacent AmphionLive/mac/models bundle and models/qwen-base.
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
./target/release/speech bench --input validation/question.wav --frames 127 --trace timing.csv
```

In live mode allow microphone access. Wait for “Listening” after the first microphone
frame, then speak. No keyboard input is required. The CLI reports the selected devices,
initial microphone activity and quiet input. For low levels try `--mic-gain 3`.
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

Run `./bootstrap.sh` to build the release binary. The MLX bindings and Qwen
Base implementation live in [crates](crates/README.md). No separate OminiX
checkout or patch is required. For a fresh native build install CMake and Xcode
with the Metal compiler. CMake fetches Apple MLX v0.32.0. Alternatively set
`MLX_PREBUILT_PATH` to a directory containing compatible static libraries
(`libmlx.a`, `libmlxc.a`, `libgguflib.a`) and `mlx.metallib`. A local
`.mlx-native/` directory is detected automatically. Native binaries, models
and personal voices are excluded from Git.

Run `cargo test --release` for unit tests. With Metal and the local Qwen model,
run `cargo test --release --test decoder_stream -- --ignored --nocapture` to
compare streaming output with a continuous decode, including a one-frame tail.
The Qwen checkpoint is mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit at revision
0d6bb6fe33f92d47a507e23b9148940e8366ab5b. The executable runs offline.
Python files under validation are optional upstream comparisons only.

The original validation baseline on M3 Max 48 GB produced the upstream answer on
frame 33. The latency pass offers the start bias after four quiet frames following
sustained speech. While the user is quiet, a frame with spare time can produce one
additional text token before the first clause. This can change the exact reply.
The yield head still receives each real input frame. Audio decoding starts at two
codec frames and continues in groups of four. Attention and convolution history carry across groups until the phrase ends. Use `--trace timing.csv` for diagnostics.
The first PCM measurement is a software timestamp, not acoustic latency.
Live microphone and AEC, voice similarity, a 30-minute soak and M1 Pro performance
remain unverified. The test runs do not establish all Phase 1 targets.
