# 4B duplex and waveform measurements

Tested on the 16 GB M1 with the 4-bit AmphionLive 4B bundle and cloned Qwen Base voice.
The [README](../README.md#performance-checks) has the reproduction commands. Each run
replays 127 frames of the same recorded question, or 10.16 seconds of input including
the silent tail. Loading and conditioning precede the clock. First-frame costs are
included. The baseline already includes the asynchronous TTS code predictor.

| Run | Mean ms | Mean excluding first ms | P95 ms | Final backlog | First PCM after last active frame | Peak MLX |
|---|---:|---:|---:|---:|---:|---:|
| [Original GPU](duplex/base.csv) | 121.79 | 109.88 | 193.05 | 5.31 s | 2.589 s | 6.661 GiB |
| [Updated GPU](duplex/final.csv) | 120.08 | 109.35 | 177.76 | 5.09 s | 2.640 s | 6.459 GiB |
| [Updated asynchronous CPU Listener](duplex/cpufinal.csv) | 174.13 | 160.94 | 311.84 | 11.95 s | 3.575 s | 6.460 GiB |

All runs printed “The capital of France is Paris.” starting on frame 31 and
delivered the first PCM on frame 42. All three WAVs were byte-identical.
The original trace measured just the processing call. Its backlog was calculated
from that column offline. Both updated runs include polling and loop overhead.
The small difference in GPU means is within plausible run-to-run variation.
Neither updated run cleared its initial backlog. Even the final 25 frames of
the GPU run averaged 97.5 ms, above the 80 ms budget. Bench simulates backlog
and advances playback with processed frames. These are software timings on a
short replay. A microphone, echo cancellation and physical output latency were
outside this measurement.

## CPU and GPU overlap

The retired CPU worker used MLX's Accelerate-enabled CPU backend. It loads, primes and
evaluates the Listener on one thread and hands off plain FP32 features through
a bounded channel. Each fusion step waits for its corresponding features.
Only later audio can overlap that step. The GPU continues to run the Thinker,
fusion, yield and TTS. The default remains GPU listening.

The isolated test first compares 16 input frames from both encoders. It then
times ten CPU pairs, warms the Thinker and times twelve pairs of GPU token
steps alone and another twelve with a simultaneous CPU pair. Each concurrent
trial waits for both sides before the next trial. This controls the amount
of work per trial. The CPU can finish after GPU inference stops.

In the first run the CPU pair went from 216.46 ms alone to 316.14 ms during
overlap. GPU token time went from 49.48 to 130.96 ms. The CPU encoder output
RMSE was 2.06e-8 against GPU. A CPU pair alone exceeded the 160 ms budget.
A repeat measured 206.52 to 268.27 ms per CPU pair and 46.81 to 121.45 ms
per GPU token. Both trials showed substantial contention.

Approximate effective weight throughput divides model weight bytes by elapsed
time, assuming one pass per CPU pair or GPU token. This gives about 10.8 to
7.4 GB/s for CPU and 45.7 to 17.3 GB/s for GPU using the 2.263 GB tied-weight
Thinker. These are workload throughput estimates. Cache reuse, extra memory
traffic, shared runtime scheduling and power limits can all affect them. No
hardware DRAM counters were collected.

## Waveform decoding

The decoder now retains contiguous convolution weights in MLX layout and
submits intermediate GPU work as it builds the remaining graph. It waits for
the flattened PCM once. The benchmark forks an eight-frame reference history,
warms each shape once, then measures 12 decodes per shape.

| Chunk | Original median | Packed weights and one final wait | With early submission |
|---|---:|---:|---:|
| 2 frames | 41.60 ms | 35.02 ms | 31.35 ms |
| 4 frames | 65.21 ms | 54.14 ms | 51.88 ms |

The raw FP32 samples matched exactly across variants for both shapes.
Continuous versus streamed decoding had peak absolute error 1.80e-6.
The warm default 2/4 chunk test on “Hello there.” produced first audio in
162 ms at an RTF of 0.595. The first cold call took 1.88 s to first audio.
These isolated numbers exclude Listener and Thinker work.

## Polyphase waveform decoding

The decoder now packs each transposed convolution into a causal convolution
at the input rate. Each output channel group contains one phase of the
upsampled signal. A reshape interleaves those phases in time. The history
still carries the overlapping inputs between chunks.

| Chunk | Previous isolated median | Polyphase median | Peak absolute sample change |
|---|---:|---:|---:|
| 2 frames | 31.35 ms | 19.43 ms | 6.56e-7 |
| 4 frames | 51.88 ms | 27.58 ms | 1.35e-6 |

The previous medians are from the isolated test above. The new medians use
the same 12 warm passes on the 16 GB M1. Raw FP32 comparisons use the same
reference and codes with both implementations. Streamed versus continuous
decoding with the new implementation had 2.46e-6 peak error.

To compare raw samples, run this on each revision with a separate output directory.

```sh
mkdir -p /tmp/decoder-pcm
FVOICE_PCM_DIR=/tmp/decoder-pcm cargo test --release --locked --test decoder_stream -- --ignored --test-threads=1 --nocapture
```

Using the [same 127-frame 4B replay](scheduling.md#reproduction) with
profiling off, the [new trace](duplex/polyphase.csv) averaged 86.61 ms per
80 ms frame, down from 88.92 ms. Final backlog fell from 1205 to 954 ms
and estimated playback gaps from 565 to 361 ms. First audio was essentially
unchanged at 2019 versus 2022 ms after the last active input frame.
These are single runs. The replay still falls behind real time.

## Passing predictor codes directly to the Talker

The predictor submits each codebook as soon as it is available. Waiting for
groups of 2, 4 or 7 increased the median predictor time on “Hello there.”
from 240 ms to 244, 248 and 255 ms respectively. A concatenating KV cache
also failed to improve the combined codec time. Both experiments were reverted.

The experimental streaming path stacked the 15 predicted IDs on the GPU and uses them
to look up the next embeddings. The CPU reads the IDs for waveform decoding
after the Talker completes. The profile reports submission time because
the GPU can still be working when the predictor returns. To include that
work, sum the codec hold times for each utterance.

```sh
FVOICE_PROFILE=1 cargo test --locked --release --lib chunk_comparison -- --ignored --nocapture
```

Across seven warm utterances, the median codec time including the Talker
fell from 370.74 to 352.39 ms (4.9%). This excludes prefill and waveform
decoding. The 4B replays below ran with profiling disabled.

| Run | Mean frame | End backlog | First PCM after last active frame | Estimated gaps |
|---|---:|---:|---:|---:|
| Original 1 | 86.61 ms | 954 ms | 2019 ms | 361 ms |
| Experimental 1 | 87.91 ms | 1135 ms | 2063 ms | 373 ms |
| Experimental 2 | 87.78 ms | 1072 ms | 2196 ms | 332 ms |
| Original 2 | 86.03 ms | 906 ms | 1915 ms | 376 ms |

All four output WAVs matched byte for byte. Both experimental runs had
over 250 ms of GPU wait at frame 38 during speech startup. These short
runs cannot establish the cause. The modest isolated saving did not
translate into a duplex gain, so the original implementation remains active.
