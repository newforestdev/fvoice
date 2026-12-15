# Duplex prewarming and TTS scheduling

## What changed

The GPU Listener, fusion and yield histories, and Thinker cache are cloned
after loading the system prompt. The clones share immutable weights. An
unheard silence frame and an assistant header exercise the real inference
shapes on these copies.
Voice conditioning and warmup run before the session reports ready. The
voice worker discards two chunks to exercise both waveform sizes.

The scheduler still alternates capture and speech when both are waiting.
During prefill the Talker checks for pending input after layer three and
every seven layers thereafter. At a checkpoint it evaluates the pending
graph before releasing the GPU if the current turn has lasted 48 ms or
more. This is a target, not a hard upper bound. A single graph can run
longer. Without a waiting frame, prefill continues without an extra fence.

One steady waveform block represents 320 ms. When the estimated audio left
is at most one block or playback acknowledgements show at most 160 ms left,
the worker may perform a second codec step before releasing the GPU.
The worker checks cancellation and skips the second step if the first took
40 ms or more. A waveform pass still has a separate turn. This reduces
gaps without giving a whole phrase exclusive access to the GPU.

## M1 results

The benchmark uses 127 frames of recorded input (10.16 seconds including
silence) with the 4B model and the same synthetic cloned voice on a 16 GB
M1. These are individual software replays. The clock starts at session
readiness. Model loading time is reported separately.

| Metric | [Before](listener-yield/finalvoice.csv) | [After](scheduling/voice.csv) |
|---|---:|---:|
| Session ready | 12.12 s | 16.08 s |
| First input frame | 1283 ms | 133 ms |
| Mean including first frame | 98.80 ms | 88.92 ms |
| Mean excluding first frame | 89.40 ms | 88.57 ms |
| P95 | 143.65 ms | 145.48 ms |
| Maximum GPU wait for input | 325 ms | 199 ms |
| First PCM after last active frame | 2228 ms | 2022 ms |
| End backlog | 2387 ms | 1205 ms |
| Estimated missing playback time | 1438 ms | 565 ms |
| Empty playback frames on the simulation clock | 8 | 1 |

All 127 yield probabilities and per-frame text token counts matched.
Both runs printed “The capital of France is Paris.” on frame 31 and produced
byte-identical WAVs. The first PCM arrived on frame 42. Most of the reduction
in input backlog comes from moving first-use work ahead of capture. A cold
launch still has to do this work. The warm mean with TTS remains above 80 ms.

The file benchmark processes 1920 playback samples per input frame. To
estimate audible stalls separately, the new delivery clock starts on each
reply’s first PCM block and consumes audio at 24 kHz. It counts the time
between exhaustion and the next block, excluding silence between replies.
The before estimate was reconstructed from the trace by accumulating frame
times and inferring block lengths from the queue after each drain. This
calculation also reproduces the new estimate to within 1 ms. Both runs had
six estimated gaps. No microphone or physical output latency was measured.

The [4B replay without TTS](scheduling/no-tts.csv) averaged 79.02 ms over
127 frames, including an 82.93 ms first frame. Backlog peaked at 203 ms,
cleared 18 times and ended at 14 ms. This is a short capture test.

The [202-frame interruption replay](scheduling/interrupt.csv) cancelled
on frames 126 and 188, as in the previous optimised Listener run. It
discarded 26,880 unplayed samples at the first cancellation. The end backlog
was 4.17 seconds, down from 5.37 seconds. The longer speech workload still
exceeded the real-time budget.

## Reproduction

```sh
cargo test --locked --release
cargo build --locked --release
./target/release/speech bench --backbone 4b --input validation/question.wav --frames 127 --voice-ref validation/voice.wav --trace voice.csv --output voice-reply.wav
./target/release/speech bench --backbone 4b --input validation/question.wav --frames 127 --trace no-tts.csv
./target/release/speech bench --backbone 4b --input validation/interrupt.wav --frames 202 --voice-ref validation/voice.wav --trace interrupt.csv --output interrupted-reply.wav
```

Use `FVOICE_PROFILE=1` to inspect prefill slot times and warmup. It also
adds synchronization, so the results above use profiling disabled.

## Follow-up on GPU waits during speech startup

With the polyphase waveform decoder and original code predictor, I tested
whether checking for capture demand after smaller groups of GPU work
would reduce long waits. The original scheduler skips evaluation at a
checkpoint if no capture frame is waiting. A frame arriving during the
subsequent GPU execution can wait for the remaining graph.

The experiment evaluated the prompt embeddings and then each group of
four Talker layers during duplex prefill. It checked for waiting frames
after evaluation and yielded at a 55 ms target. No single operation can
be preempted by that check. A preliminary variant with the first check
after layer one and a 48 ms target had a 119 ms maximum wait.

These are four unprofiled 127-frame question replays in execution order.
The early mean covers frames 0–36, before the first speech GPU wait.
First audio is measured from the last active input frame. All times are
milliseconds and all four WAVs were byte-identical.

| Run | Early mean | Mean | Max GPU wait | End backlog | First audio | Estimated gaps |
|---|---:|---:|---:|---:|---:|---:|
| [Original A](scheduling/prefill-old-a.csv) | 92.48 | 100.59 | 80 | 2615 | 2437 | 898 |
| [Split A](scheduling/prefill-split-a.csv) | 93.55 | 101.69 | 104 | 2755 | 2355 | 1140 |
| [Original B](scheduling/prefill-old-b.csv) | 95.04 | 102.25 | 167 | 2826 | 2389 | 807 |
| [Split B](scheduling/prefill-split-b.csv) | 96.52 | 104.65 | 150 | 3130 | 2603 | 1014 |

The earlier 250 ms wait did not recur on either build. The early mean
increased throughout the sequence, so small differences in frame time
cannot be attributed to the scheduler alone. The split version had longer
estimated gaps in both pairs and no consistent improvement in worst wait.
The original scheduler remains active.
