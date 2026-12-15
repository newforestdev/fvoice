# 24-block Listener experiment on the 16 GB M1

Run from this branch on Tahoe with Xcode, Ruby and the local 4B model.

```sh
validation/ane-listener/prepare.sh
cargo build --release --locked
validation/ane-listener/replay.sh metal ane2 ane-paced ane-irq metal-paced metal-irq
ruby validation/ane-listener/stats.rb validation/ane-listener/results/{metal,ane2,ane-paced,ane-irq}.csv
```

Preparation writes about 3.3 GB to target/ane24. Allow several additional
GB on the startup disk for Core ML compilation and caching. Rebuild the
graphs whenever the Listener weights change. Set FVOICE_MODEL for a custom
export source. The replay script uses custom bundle paths for the Metal
control and explicitly selects the compiled encoder for asynchronous runs.

## Execution

The existing MLX Listener primes on silence. Its 24 key, value and
convolution histories initialise four six-block Core ML models. After
priming all 56 attention positions are valid. The CPU runs the FFT,
mel and subsampling front end. Each pair runs the four graphs in sequence
and feeds all 72 new histories forward. Only the output rows cross back to
the GPU for fusion, the 4B Thinker and yield head. TTS is unchanged.

A separate thread owns the encoder. A synchronous channel lets it work
one frame ahead while the consumer processes the current frame. The worker
waits for microphone frames in live mode and scheduled input deadlines
in voiced WAV mode. Bench is an unpaced throughput test. It can overlap
the next available recording frame immediately. The paced traces include
encoder time in queue age. Compare backlog from scheduled arrival across
paced runs, since frame_ms alone excludes time before the consumer starts.

Core ML preferred ANE for 2,424 operations including 216 convolutions,
72 attention matrix multiplies and 24 softmax operations. The remaining
288 constants and 144 elementwise operations had unknown placement.
This describes the compute plan. It cannot prove exclusive ANE execution.

The parity test replays the first 160 frames of interrupt.wav against
Metal with independently advancing histories. Relative L2 was 0.145%
overall and at most 0.418% for any one frame. This is a short check.
It does not measure long-term drift or general recognition quality.

## Results

All question replays used validation/voice.wav and the optimised GPU TTS.
The first experiment loaded Core ML after GPU warmup and took 795 ms on
frame zero, including 723 ms in the Thinker. Loading Core ML before the
Thinker and warming the pipeline last brought that frame to 89 ms on the
next run. Session readiness also depends on Core ML compilation caches.

| Question, 127 frames unpaced | Metal | Async CPU + ANE |
| --- | ---: | ---: |
| Ready, seconds | 15.08 | 16.58 |
| Mean frame, ms | 78.11 | 74.92 |
| P95 frame, ms | 138.21 | 109.58 |
| Peak backlog, ms | 899.9 | 825.4 |
| End backlog, ms | 113.7 | 0.0 |
| Mean Listener pair, ms | 29.36 | 40.75 |
| Estimated playback gaps, ms | 333.4 | 512.5 |

The Listener itself took longer during duplex. Overlap made up the
difference. These single runs cannot establish the size of a repeatable
speedup. The ANE path missed 35 deadlines versus 76 on Metal.

| Question, 125 frames paced at 80 ms | Metal | Async CPU + ANE |
| --- | ---: | ---: |
| Peak backlog, ms | 1088.8 | 788.8 |
| End backlog, ms | 816.8 | 13.3 |
| Mean arrival to completion, ms | 681.9 | 353.0 |
| Estimated playback gaps, ms | 330.0 | 500.4 |

The four question WAVs matched byte for byte. Output files preserve sample
order and omit starvation periods. Playback gap estimates use delivery
timing, so identical files can still have different gap estimates. No
microphone or speaker test was performed. The 1 Hz monitor recorded nominal
thermal state and no new swap-outs in the question runs. Both Metal runs
briefly reached pressure level 2 around startup. The monitor does not
measure bandwidth or GPU clock speed.

| Interruption, 202 frames unpaced | Metal | Async CPU + ANE |
| --- | ---: | ---: |
| Mean frame, ms | 96.03 | 79.79 |
| P95 frame, ms | 145.51 | 112.64 |
| Peak backlog, ms | 3395.2 | 1264.6 |
| End backlog, ms | 3368.3 | 781.7 |
| Estimated playback gaps, ms | 1672.7 | 1335.0 |
| Empty playback frames | 2 | 6 |

Both runs cancelled on frames 126 and 188. First reply text began one
frame earlier with the ANE path. Speech generation and playback deadlines
remain a problem. The mean barely fits the budget on this workload and
there is still substantial backlog at the end. Keep this experimental.
