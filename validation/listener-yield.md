# Listener and yield head on the 16 GB M1

GPU inference now packs the 24 encoder blocks' dense and pointwise weights into
FP16 once. The active encoder weight set, excluding the position matrices
already replaced by precomputed keys, drops from 2.336 to 1.178 GB. This is
the size of the tensors, not a hardware measurement of DRAM traffic. A Metal
SIMD group computes an output channel for both frames from one set of weight
loads. Q, K and V share a projection. The frontend, activation inputs,
accumulators, residuals, attention scores and history remain FP32.

The yield head computes only the newest query. Each of four causal layers sees
the current frame plus nine previous frames. The last output therefore depends
on at most 37 input frames. Keeping the previous nine keys and values per layer
preserves that receptive field. A shorter outer window falls back to the full
calculation. The same Metal kernel handles a single query. Yield transformer
weights drop from 201.5 to 100.9 MB. The readout, control head, thresholds and
gate logic are unchanged.

## Recorded question

The short 4B benchmark uses 127 frames including silence. Loading and conditioning
are outside the clock. Warm means omit only frame zero. Listener time is the mean
for the 63 remaining two-frame encoder batches. Yield time includes all 126
remaining frames. The earlier voice baseline is from the same machine with
the optimised waveform decoder.

| Run | Listener ms/batch | Yield ms/frame | Warm ms/frame | Overall ms/frame | Final backlog |
|---|---:|---:|---:|---:|---:|
| [FP32, no TTS](listener-yield/base.csv) | 61.21 | 8.90 | 96.14 | 108.48 | 3.62 s |
| [Optimised, no TTS](listener-yield/both.csv) | 34.27 | 4.61 | 77.14 | 86.39 | 0.81 s |
| [Repeat, no TTS](listener-yield/final.csv) | 33.97 | 4.46 | 76.56 | 83.55 | 0.45 s |
| [FP32, with TTS](duplex/final.csv) | 60.44 | 8.97 | 109.35 | 120.08 | 5.09 s |
| [Optimised, with TTS](listener-yield/voice.csv) | 33.67 | 4.61 | 90.34 | 99.91 | 2.53 s |
| [Repeat, with TTS](listener-yield/finalvoice.csv) | 33.45 | 4.38 | 89.40 | 98.80 | 2.39 s |

Both 4B voice runs began answering at frame 31 and delivered audio at frame
42. The WAVs matched the previous GPU baseline byte for byte. Peak MLX
allocation was 5.286 GiB, down from 6.459 GiB. The repeat spent an average of
13.23 ms per warm frame waiting for the GPU slot. The 80 ms budget is still
exceeded with TTS. The repeat without speech reduced its initial 884 ms
backlog to 451 ms over the recording. It did not fully recover. The 9B
smoke test produced the same correct answer starting at frame 32.

## Accuracy checks

The 28 recorded question features differed from FP32 by 6.31e-6 RMS with
a peak absolute difference of 9.62e-5. FP16 storage can change downstream
token decisions. The projection test compares both kernel shapes with FP32
matrix multiplication using the same rounded weights. Across 75 varying
synthetic feature frames, the maximum yield logit difference versus full
FP32 replay was 0.00560. On the question recording, switching only the yield
layers from incremental FP32 to incremental FP16 changed probabilities by at
most 2.01e-7.

The [FP32 interruption replay](listener-yield/intref.csv) and the
[optimised replay](listener-yield/interrupt.csv) both stopped the first reply
at frame 126. Their second replies began at frames 157 and 166 respectively.
The optimised run also cancelled at frame 188. The FP32 run continued counting
through the end of the recording. These are behaviour checks, not a claim of
identical turn-taking or live microphone performance.

Keeping the FP16 Listener and [restoring the full FP32 yield head](listener-yield/intyield.csv)
reproduced both cancellations at 126 and 188 and the second start at 166.
That points to changed Listener features or subsequent model decisions as
the source of the difference. The cache was not required to reproduce it.

## Reproduction

The original FP32 comparison is archived above. To test the current build, add
`--voice-ref validation/voice.wav --output reply.wav` to include TTS.
For interruptions use `validation/interrupt.wav` with 202 frames and TTS.

```sh
cargo build --locked --release
./target/release/speech bench --backbone 4b --input validation/question.wav --frames 127 --trace current.csv
export FVOICE_MODEL=../fvoice-models/AmphionLive-1.0-4B-MLX-4bit
cargo test --locked --release --lib projection_parity -- --ignored --nocapture
cargo test --locked --release --lib yield_window_parity -- --ignored --nocapture
```
