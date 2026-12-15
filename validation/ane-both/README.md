# Concurrent Core ML Listener and waveform decoder

This benchmark combines the full 24-block Listener with the FP16
waveform experiment. The 4B Thinker, Talker, codec generation and decoder
through ConvNeXt stay on Metal. A separate worker runs the causal waveform
tail on Core ML. The decoder has its own histories and one queued chunk.
Both Core ML clients request CPU and Neural Engine. They can submit work
independently. The operating system schedules the hardware.

## Replay

Run from the repository root with the default 4B and Qwen Base bundles.
The comparison uses a temporary path to the same voice weights to select
the generic Metal decoder in the control run.

```sh
./bootstrap.sh
validation/ane-both/replay.sh both listener listener-irq both-irq
validation/ane-both/replay.sh both-paced listener-paced
```

Each script prints its output directory. Compare the two question WAVs
by passing listener.wav and both.wav in that order to
`ruby validation/ane-both/compare.rb`. Use the corresponding -paced files
for the paced run. Use `ruby validation/ane-listener/stats.rb` with the
frame CSVs for timing. Files ending in -sys.csv are one-second system
samples. WAVs contain the delivered samples without the gaps.

Both runs use the FP16 Listener weights. There is no INT8 change.

## 16 GB M1 results

Each cell shows the GPU waveform baseline followed by the Core ML waveform
variant. Both use the asynchronous Core ML Listener. One run per condition.
The first combined launch took 75.9 s including model preparation. The
next took 16.6 s. The table starts at session readiness.

| Metric | Question, 127 frames | Interruption, 202 frames |
| --- | ---: | ---: |
| Mean frame, ms | 76.98 → 76.69 | 84.11 → 85.75 |
| P95 frame, ms | 112.15 → 112.10 | 114.61 → 122.11 |
| Mean Listener pair, ms | 47.50 → 49.06 | 47.87 → 47.18 |
| Peak input backlog, ms | 707 → 662 | 1475 → 1754 |
| End input backlog, ms | 0 → 0 | 1311 → 1602 |
| Estimated playback gaps, ms | 547 → 163 | 1598 → 804 |
| Empty playback frames | 2 → 1 | 7 → 2 |

Both runs cancelled at frames 126 and 188. The first cancellation discarded
1,920 samples with GPU waveform and 24,960 with Core ML. The combined build
had more audio ready. Cancellation indices refer to recording time. Real
delivery was later when the queue was longer. Mean GPU wait on interruption
rose from 18.29 to 19.93 ms while mean GPU hold stayed near 65.2 ms.
The measurements cannot isolate the cause of that additional wait.

Both unpaced question WAVs contained 51,840 samples. Signal-to-error ratio
was 50.96 dB and peak normalised difference was 0.00351.

## Paced question replay

With one frame arriving every 80 ms for 125 frames, playback gaps fell
from 558 to 158 ms and first PCM arrived 1,843 ms after the last active
frame instead of 2,018 ms. Peak backlog fell from 790 to 714 ms. The
remaining backlog fell from 172 to 34 ms. Mean arrival-to-completion
time fell from 438 to 345 ms including queueing. Audio comparison matched
the unpaced result. These are software replays, without a live microphone,
speaker or perceptual test.

The waveform path improved speech continuity in every comparison here.
The interruption replay still exceeded 80 ms per frame and accumulated
more input delay. Keep the combination experimental until scheduling
improves under sustained speech.

## Hardware observations

The one-second samples showed nominal thermal state, normal pressure and
no new swap-outs. Core ML preferred ANE for 29 of 30 convolutions in the
two-frame decoder and all 30 in the four-frame decoder. Some operations
preferred CPU, including 61 and 59 elementwise operations respectively.
This is a compute plan, not a trace of device utilisation. Recheck with
`target/ane24/check target/ane phase2 phase4` after rebuilding the checker
from this branch's validation/ane-listener/placement.swift.
