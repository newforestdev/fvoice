# Two-frame Thinker experiment on M1

The 4B Thinker uses ordinary causal attention. The asynchronous Core ML Listener already has its second encoding when it returns the first. On a closed text stream with a PAD input and no pending control work, predict both positions with one weight pass. Keep the second KV position hidden and reuse it only when the first decision remains PAD and the next encoding and session state agree. Actual audio, the yield head, tools and playback still advance frame by frame. Writing, recurrent layers and rolling cache boundaries use the serial path.

## Reproduction

Use the release CLI, 4B MLX weights, Core ML Listener and Core ML waveform decoder. Compare master at ee812f1 (base), speculative pairs with the original rendezvous (pair, 6e7ceb1) and pairs with one queued Listener row (queue, 85d7626). Each replay has one run per variant. These short runs measure recorded input and estimated delivery gaps, without a microphone or speaker.

```sh
cargo build --release --locked
FVOICE_MODEL=../fvoice-models/AmphionLive-1.0-4B-MLX-4bit cargo test --release --locked --lib pair_benchmark -- --ignored --nocapture
run_replay() {
    label="$1"
    shift
    target/release/speech "$@" --backbone 4b --voice-ref validation/voice.wav \
        --output "/tmp/$label.wav" --trace "/tmp/$label.csv"
}
run_replay paced wav --input validation/question.wav --tail-frames 98
run_replay liveirq wav --input validation/interrupt.wav --tail-frames 0
run_replay irq bench --input validation/interrupt.wav --frames 202
```

The isolated test alternates serial and paired calls, ignores four warm-ups and times 26 pairs. Columns in benchmark.csv are trial, serial milliseconds, paired milliseconds and relative logit error. The original run averaged 94.70 ms serial and 62.09 ms paired. All 60 greedy choices matched.

## Duplex measurements

Paced WAV frame time starts when the encoded row arrives. Completion age includes time since scheduled arrival. Backlog is lateness past the 80 ms deadline. Unpaced bench includes waiting for the Listener and simulates backlog without saving idle time. Compare within each mode.

| Replay | Build | Mean ms | P95 ms | Mean age ms | Peak backlog ms | Final backlog ms | Gaps ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| paced | base | 74.48 | 113.91 | 370.7 | 744.5 | 34.0 | 156.1 |
| paced | pair | 57.42 | 113.45 | 195.8 | 375.2 | 22.8 | 212.2 |
| paced | queue | 58.48 | 122.11 | 228.6 | 527.6 | 39.9 | 184.0 |
| liveirq | base | 84.91 | 121.89 | 1196.8 | 2054.3 | 1924.7 | 894.9 |
| liveirq | pair | 74.08 | 122.38 | 957.0 | 1620.3 | 1322.0 | 728.9 |
| liveirq | queue | 76.75 | 122.18 | 952.7 | 1877.4 | 867.1 | 561.2 |
| irq | base | 86.06 | 121.90 | – | 1767.2 | 1623.3 | 851.9 |
| irq | pair | 83.16 | 132.27 | – | 1588.1 | 1263.8 | 692.0 |
| irq | queue | 78.22 | 124.17 | – | 1760.0 | 727.9 | 494.2 |

## Interpretation

On both interruption replays, each experimental build accepted 52 of 54 pairs. All three builds emitted 92 text tokens and cancelled on frames 126 and 188. The queued build reduced paced backlog at those frames from 2054 to 1877 ms and from 1803 to 979 ms. Cancellation frame parity therefore does not imply an immediate response in wall time. The second reply started playing one frame later with the queue. The amount of audio played before cancellation changed.

The extra queue slot mainly helped recovery after the first cancellation. Compared with batching alone it worsened peak paced backlog and improved final backlog. During frames 36 through 111 of the paced interruption, 70 text tokens were emitted. The queued version averaged 99.0 ms per frame, including 41.0 ms waiting for the GPU and 51.5 ms in the Thinker. Serial writing with concurrent TTS remains the main bottleneck. Faster listening cannot bank time before the next utterance arrives.

The Metal test also checks exact logits after keeping or replacing the second position and continuing both histories. The test suite passed with nine ordinary tests plus the explicitly selected model test.

Across all three replays the per-frame yield probabilities and text token counts matched the baseline. On the question both variants accepted all 58 pairs and matched all 51,840 output PCM samples. Estimated question playback gaps increased by 56 ms with pairs and 28 ms with the queue. Repeat on a live device before drawing conclusions on playback quality. The system monitor recorded nominal thermal state and no swap-outs, with temporary elevated memory pressure during loading.
