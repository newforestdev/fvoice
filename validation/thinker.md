# AmphionLive 9B Thinker on Apple M1

## Scope

The available machine reported Apple M1, eight GPU cores, 16 GB unified
memory and macOS 26.6.2. This is the same machine as the [earlier audio
pass](m1.md). The baseline here is the local implementation immediately
after that pass, including its fused single-token recurrence and fair GPU
scheduler. Both builds used the same affine INT4 group-64 checkpoint,
BF16 model path, FP32 recurrent state and 26.0 deployment target. M1 Pro
and M3 Max were unavailable.

## Isolated Thinker

| Metric | Original | Updated |
|---|---:|---:|
| Load through first prefill | 10.02 s | 10.01 s |
| 14-token prefill mean | 638.55 ms | 476.32 ms |
| Prefill throughput | 21.92 tokens/s | 29.39 tokens/s |
| Warm decode mean | 107.27 ms | 98.53 ms |
| Warm decode P95 | 138.41 ms | 103.90 ms |
| Decode throughput | 9.32 tokens/s | 10.15 tokens/s |
| DeltaNet layers | 27.63 ms | 26.01 ms |
| Full attention layers | 6.54 ms | 5.70 ms |
| MLP layers | 59.55 ms | 52.74 ms |
| Output projection | 11.85 ms | 9.76 ms |
| Affine projection sweep | 89.30 ms | 77.88 ms |
| Packed weight read and sum | 80.06 ms | 69.79 ms |
| MLX peak through decode | 4.96 GiB | 4.81 GiB |

[Original measurements](thinker/base.txt) · [Updated measurements](thinker/final.txt)

The Rust benchmark warms each stage once and times four prefills, 30 greedy
decode steps and seven passes per layer category. It continues through end
tokens for a fixed amount of work. Layer categories use independent inputs
and one synchronization per category. Their means are diagnostic and do
not add exactly to sequential decode. The projection and read sweeps use
six passes each. The updated isolated decode waited 0.34 µs on average for
the GPU permit. The baseline microbenchmark ran without a competing worker.
The weight-read control improved too, so the 8.1% drop in mean decode time
cannot be attributed entirely to code changes.

All 31 generated IDs, including the warmup, matched. The last FP32 logit
array was byte-identical across baseline and final runs (NPY SHA-256
`0e4627ea0c919fb4ed8dd3100671b4210461621709ee51fab1076aa9c1379dfc`).
The independent MLX recurrence and the new kernel also matched at all 24
layers' FP32 prefill states, prefill logits and 21 subsequent logit vectors.
The cache boundary test includes two trims and verifies visible keys and
values before each trim. Six regular tests, three Metal parity tests and
the two cache checks passed.

Reproduce from the checkout root with the local model installed.

```sh
./bootstrap.sh
export FVOICE_MODEL=../fvoice-models/AmphionLive-1.0-9B-MLX-4bit
cargo test --release --locked
cargo test --release --lib parity -- --ignored --test-threads=1 --nocapture
cargo test --release --lib cache_ -- --ignored --test-threads=1 --nocapture
FVOICE_LOGITS=/tmp/fvoice-logits.npy cargo test --release --lib thinker_benchmark -- --ignored --nocapture
target/release/speech bench --input validation/question.wav --frames 127 --trace /tmp/bench.csv
target/release/speech wav --input validation/question.wav --voice-ref validation/voice.wav --output /tmp/reply.wav --trace /tmp/wav.csv
```

## Bandwidth limit

The 249 native projection calls per token read 3,967,811,584 bytes of
packed weights and 495,976,448 bytes of scales and biases. This excludes
the token lookup table. A 2× gain over 107.27 ms would require about
83.2 GB/s for these matrices alone. A 3× gain would require 124.8 GB/s.
At the [M1's 68.25 GB/s nominal bandwidth](https://en.wikipedia.org/wiki/Apple_M1),
streaming 4.464 GB once takes about 65.4 ms even with no other traffic.
This estimate assumes negligible reuse of a multi-gigabyte dense model
between tokens. It excludes the Listener, recurrent state, KV traffic,
fusion, yield and TTS. The 80 ms frame budget allows less than 15 ms for
all of those costs even in this idealized estimate. [Apple specifies up to
200 GB/s for M1 Pro](https://www.apple.com/newsroom/2021/10/apple-unveils-game-changing-macbook-pro/).
The measured limitation here cannot establish an M1 Pro result.

The baseline native projection sweep took 89.30 ms (50.0 GB/s effective).
An independent MLX reduction reading just the packed uint32 arrays took
80.06 ms (49.6 GB/s). Reduction includes arithmetic and dispatch, so it
serves as a measured comparison, not a theoretical lower bound.

## Experiments

- MLX already selects its aligned affine qmv_fast kernel for the single-row
  shapes here. It uses two SIMD groups per threadgroup, four output rows per
  SIMD group and FP32 accumulation. A two-row Metal trial using vector nibble
  extraction on all 32 gate matrices produced identical 393,216 BF16 outputs
  for the test input. It took 19.04 ms versus native 18.04 ms over 15 trials.
  Retained native MLX, including its newer GPU paths.
- Concatenating packed gate and up rows while releasing the originals cut
  projection calls to 217. Decode averaged 108.74 ms and final logits matched.
  Joining the four DeltaNet inputs as well brought calls to 145 and decode
  to 103.56 ms but changed the generated sequence at position 25. Both
  experiments were removed. The shipped model has no second packed copy.
- Removing the legacy source patches alone measured 103.83 ms decode and
  641.17 ms prefill. MLX selects its Metal language version and checks OS
  and GPU architecture before using NAX. No new hardware feature is forced.
- The grouped DeltaNet pass alone on this build took 485.62 ms for 14-token
  prefill and 109.71 ms decode. Each SIMD group keeps one state row in
  registers through a chunk and directly indexes shared key/query heads.
  The kernel keeps the reference reduction order. Per-layer exponentials and
  the RMS unit vector are reused. The original MLX path remains selectable.
- With 4,000 positions, a separate eight-layer append benchmark measured
  7.29 ms per update with concatenation and 0.37 ms with block storage.
  This isolates cache updates from attention. Growth uses 128-position
  increments. Visible views exclude unfilled rows. Crossing 4,096 positions
  still scores the full input before keeping the first 128 and last 3,840.
- Compiling SiLU and its gate multiply together measured 104.23 ms decode
  versus 106.74 ms in the preceding cache trial. The small difference is
  within observed run variation. Stateful cache mutation stays outside the
  compiled expression. Intermediate context and replay chunks skip an unused
  vocabulary projection after warmup, worth about 12 ms per skipped head
  in isolation. They still evaluate the hidden state inside the GPU permit.

[Metal version](thinker/metal4.txt) · [Grouped recurrence](thinker/grouped.txt) ·
[Gate/up](thinker/mlp.txt) · [Combined projections](thinker/joined.txt) ·
[KV blocks](thinker/kv.txt) · [Compiled gates](thinker/compiled.txt) ·
[Alternative INT4](thinker/mv2.txt)

The experiments above are short sequential runs. Treat differences of a
few milliseconds cautiously. The following references informed the review
of grouping, rotary positions, recurrence and low-bit kernels.

[OminiX DeltaNet](https://github.com/OminiX-ai/OminiX-MLX/blob/main/qwen3.5-35B-mlx/src/deltanet.rs) ·
[OminiX attention](https://github.com/OminiX-ai/OminiX-MLX/blob/main/qwen3.5-35B-mlx/src/attention.rs) ·
[MLX-LM Qwen3.5](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5/layers.py) ·
[llama.cpp Metal](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal)

## Audio validation

The original and updated executables ran separately on the same machine
with the committed question and reference voice. Both printed “The capital
of France is Paris.” at frame 32. The 127 yield probabilities in each mode
and the final assistant WAV matched their respective baselines exactly.

| Metric | Earlier pass | Fresh baseline | Updated |
|---|---:|---:|---:|
| Listener/Thinker P50 | 173.47 ms | 170.74 ms | 166.99 ms |
| Listener/Thinker P95 | 210.63 ms | 203.45 ms | 196.92 ms |
| Listener/Thinker P99 | 1,382.93 ms | 651.37 ms | 1,421.97 ms |
| Full-duplex WAV P50 | 173.21 ms | 185.10 ms | 173.88 ms |
| Full-duplex WAV P95 | 303.60 ms | 2,502.24 ms | 373.79 ms |
| First PCM after last processed active frame | 4.33 s | 41.41 s | 5.39 s |
| Peak MLX with voice | 9.355 GiB | 9.357 GiB | 9.355 GiB |

Both new runs in each mode missed all 127 deadlines. The updated bench
took 17.37 s to open versus 17.79 s originally. P95 GPU wait was 0.001 ms
on both bench runs, with P95 GPU hold falling from 203.45 to 196.92 ms.
The updated WAV opened in 21.55 s versus 21.02 s. P95 GPU wait fell from
189.56 to 78.42 ms and hold from 1,845.03 to 214.89 ms. Eight empty playback
frames during the reply were observed in both WAV runs.

The fresh baseline stalled for 17.76 s on one frame during synthesis,
with 15.72 s in the Listener. System swap usage reached approximately 5.4 GiB
during the run. The updated run also trailed the earlier pass on WAV P95 and
first PCM. These results do not establish an end-to-end speedup. First PCM
is measured relative to the last active processed frame. The updated replay
actually delivered its first chunk 13.53 s after starting its 2.14 s input.
No live or soak test was run in this pass.

[Baseline bench](thinker/before-bench.csv) · [Updated bench](thinker/after-bench.csv) ·
[Baseline WAV](thinker/before-wav.csv) · [Updated WAV](thinker/after-wav.csv)
