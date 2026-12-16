# fvoice optimisation record

Start here before repeating a performance experiment. Last reviewed 2026-12-15 against `4d9a592`. The measurements below are from a 16 GB M1 unless labelled otherwise. The original [M3 Max results](validation/m1.md) used a different build. There is no comparable M3 Pro baseline here yet.

- [Current implementation](#current-implementation)
- [Trials we did not keep](#trials-we-did-not-keep)
- [How to compare a change](#how-to-compare-a-change)
- [Open questions](#open-questions)

**The main remaining constraint is simultaneous writing and speech generation.** In the [paired Thinker replay](validation/thinker-pairs/README.md), frames 36–111 averaged 99 ms including 41 ms waiting for the GPU. The input budget is 80 ms. The engine recovered during listening, but a mean below 80 ms still left substantial backlog at the first interruption.

## Current implementation

The 4B path uses a streaming Listener, fusion and yield heads, the Thinker, then a Qwen Base Talker, residual code predictor and waveform decoder. Core ML uses CPU and Neural Engine compute units. Individual operations may run on CPU. Configuration alone does not prove ANE placement.

### Listener and yield

| Kept | Evidence and constraint |
| --- | --- |
| Reuse the Hann window, FFT scratch and power buffer. Precompute relative positional keys and release 24 source matrices. Cache steady-state fusion and yield biases. | [Original M1 validation](validation/m1.md) found identical question features and yield probabilities at this stage. |
| Pack dense and pointwise encoder weights in FP16, combine QKV and use a two-row SIMD projection with FP32 accumulation. Keep scores and history in FP32. | [GPU Listener tests](validation/listener-yield.md) reduced active encoder weights from 2.336 to 1.178 GB and time from about 61 to 34 ms per pair. This path also primes the Core ML state on a cache miss. |
| Compute only the newest yield query. Keep nine prior keys and values per layer with a full-window fallback. Use FP16 projection weights. | [Yield tests](validation/listener-yield.md) measured about 9 to 4.4 ms per frame. Check both probability drift and real interruption decisions after precision changes. |
| Run all 24 Listener blocks asynchronously in four six-block Core ML stacks. Use the Metal path when eligible bundles are unavailable. | [Full Listener](validation/ane-listener/README.md) reduced interruption mean from 96.03 to 79.79 ms despite a slower isolated pair. The benefit came from overlap. See [implementation](src/listener/ane.rs). |
| Cache silence priming and frontend weights, with source metadata invalidation. Signal listening on the first captured frame. | `cf57375` writes a roughly 29 MB file under `target/ane24/`. A local question replay measured 17.4 s before and 11.4 s with cache, with identical output audio. Startup varies with device compilation and memory residency. The cache contains no microphone audio. |

### Thinker and context

| Kept | Evidence and constraint |
| --- | --- |
| Native affine INT4 projections and architecture-specific model loading. The 4B Qwen3 model uses ordinary attention. The 9B model also has recurrent DeltaNet layers. | [Thinker measurements](validation/thinker.md) and [implementation](src/thinker.rs). Use explicit backbone selection when comparing results. |
| Grouped Metal DeltaNet recurrence with preserved reduction order, reused exponentials and RMS constants. | [9B experiments](validation/thinker.md) reduced 14-token prefill from 639 to 476 ms across the optimisation pass. This kernel does not accelerate 4B. |
| Grow KV buffers in 128-position blocks and expose only filled positions. On crossing 4096, score first, then keep the first 128 and last 3840. Fuse SiLU and multiplication. Skip unused vocabulary heads for intermediate context and replay. | [KV and gate tests](validation/thinker.md) measured 7.29 to 0.37 ms per eight-layer cache update at 4000 positions. The skipped 9B output projection cost about 12 ms in isolation. The gate benefit alone was small. |
| Batch two ready encodings during listening or post-writing speech. Allow one queued Listener row. Keep writing serial. | [Paired Thinker](validation/thinker-pairs/README.md) measured 94.70 to 62.09 ms per two positions. Paced interruption final backlog fell from 1925 to 867 ms and gaps from 895 to 561 ms. The short question had 28 ms more gaps. These figures predate sentence-level TTS. |

The second encoding is already available from the primed Listener. Never wait for another microphone frame just to form a pair. The [session](src/session.rs) commits the second KV position only if the first decision remains PAD, the next encoding matches and no control work invalidates it. Yield, playback and tools advance on real frames. Recurrent state and rolling-window boundaries use the serial path. Run the [acceptance and rollback test](src/thinker/bench.rs) after changing these assumptions.

### Speech and scheduling

| Kept | Evidence and constraint |
| --- | --- |
| Warm the model on cloned histories before capture. Alternate waiting input and speech work. Yield at Talker prefill checkpoints. Allow a second codec step when playback is low and the first took under 40 ms. | [Scheduling](validation/scheduling.md) moved first-frame cost from 1283 to 133 ms at the expense of startup time. [GPU permits](src/runtime.rs) protect shared MLX command encoding. A checkpoint cannot preempt a running kernel. |
| Offer at most one extra text-only step before first speech when measured decode cost, queue age and a 20% margin fit. | [Session logic](src/session.rs) processes actual input and yield first. This can change token timing. It rarely helps under sustained overload. |
| Merge QKV, use fused residual normalization and SwiGLU, reuse predictor KV storage and submit each greedy codebook choice asynchronously. Read the 15 IDs together. | [Talker](crates/qwen3-tts-mlx/src/talker.rs) uses two prefill positions and fourteen serial updates per codec frame. [Predictor timing](validation/duplex.md) must include completion, not just submission. |
| Reuse up to eight reference codec frames. Emit two codec frames first and four thereafter. Pack convolution weights, submit work early and decode transposed convolutions as polyphase convolutions. | [Decoder tests](validation/duplex.md) reduced isolated two/four-frame medians from 41.60/65.21 to 19.43/27.58 ms. Terminal partial blocks need correct trimming. |
| Run waveform synthesis on a bounded Core ML worker alongside GPU codec generation, retaining causal history and checking cancellation. | [Both Core ML paths](validation/ane-both/README.md) cut estimated interruption gaps from 1598 to 804 ms, with final backlog increasing from 1311 to 1602 ms in that comparison. Hardware placement and end-to-end results both matter. |
| Restore only colon and semicolon breaks before whitespace (2026-12-16, M1) | Against `dff33fd`, replaying the 50 U.S. states list token by token with both 4B and 9B tokenizers moved the first TTS submission from token 123 to 14. Two jobs total, one for the introduction and one for all the states. Keep commas intact. Check for a pause after the introduction in live audio. Recheck with `cargo test --locked --release streaming_list_boundaries` for punctuation behaviour. |
| Split at sentence endings and at colons or semicolons followed by whitespace. Flush remaining text at the end. Retain the original direct-answer prompt. Cap TTS sampling temperature at 0.7. | `7e8b467`, `00eb0e7`, `4d9a592`. Fewer synthesis restarts improved perceived fluency. Long first sentences can delay first audio. See the voice trials below. |
| Four consecutive above-threshold 80 ms frames arm the first greeting fallback, five thereafter. Keep text visible and report capture drops at shutdown. | `cf57375`. Shorter answers can still trigger the model directly. The fallback also waits for quiet. Suppressing console messages does not prevent capture loss. |

## Trials we did not keep

These are historical comparisons against the control used in each trial. Do not add speedups across rows. Some prototypes exist only in the original development checkout. Their short Git IDs below are provenance for local archaeology. A fresh clone can use these findings without fetching those branches.

### Listener placement and precision

| Trial | Result and decision |
| --- | --- |
| Accelerate through MLX CPU, isolated and asynchronous | [CPU overlap](validation/duplex.md) took 216 ms per pair alone and 316 ms alongside GPU inference. GPU tokens slowed from 49 to 131 ms. Even the isolated pair exceeded 160 ms. Retest only with materially different CPU kernels or hardware. |
| INT8 Listener feed-forward projections, GPU and CPU | Local `e809668`. Per-row INT8 Metal reduced question pair time from 33–34 to 27 ms. The second reply began at frame 157 instead of 166 and missed cancellation at 188. Group-64 MLX CPU INT8 increased per-matrix medians from roughly 1.0 to 1.39 ms. The two quantisation layouts differed. |
| INT8 Listener plus Core ML waveform | Local `ad22ec6`. Question end backlog fell from 896 to 475 ms against FP16 Metal, but the interruption regression persisted. The FP16 Listener plus Core ML waveform kept both cancellations. Require a new precision strategy and turn-taking checks before retrying. |
| Send individual feed-forward modules to Core ML | [48 calls](validation/ane-ff/README.md) took 28.52 ms including conversions versus 15.71 ms grouped on Metal. Six modules in one call took 2.12 ms. A [whole block](validation/ane-block/README.md) took 1.23 ms versus 2.17 ms Metal. This motivated moving whole stacks together. |
| Direct waveform export and CPU-only inference | Local `e809668`. Core ML CPU + ANE direct two/four-frame times were 29/40 ms versus 19/28 ms polyphase and 13/20 ms for the corresponding Metal section. CPU-only polyphase took 25/39 ms. Offloading made sense for concurrent playback, not isolated latency. |

### Thinker kernels and batching

| Trial | Result and decision |
| --- | --- |
| 9B custom INT4 matvec, packed gate/up and combined DeltaNet inputs | [Kernel trials](validation/thinker.md) measured 19.04 vs 18.04 ms for custom vs MLX gate matrices. Gate/up joining did not establish a win. Combining DeltaNet inputs changed a token at position 25. A contracted recurrence also lost exact parity. Keep native MLX and the validated grouped recurrence. |
| 4B custom INT4 kernels with 1, 2, 4 or 8 output rows per SIMD group | Local `e809668`. All matched final logits on the test prompt. Alternating trials gave 47.19 ms per MLX token, 50.85 ms with four rows everywhere and 48.85 ms for MLP only. These output rows are distinct from batching time positions. |
| Four or eight causal positions | Local `c9d77f0`. Two/four/eight positions averaged 31.31/28.79/31.34 ms per position. Four matched all 120 greedy choices. Eight differed once. Four with two queue slots ended 738 ms behind versus 692 ms for pairs. Three slots reduced this to 603 ms but raised peak backlog from 1800 to 1966 ms and gaps from 648 to 748 ms. Keep pairs unless a new kernel or device changes the trade-off. |
| Waiting for a larger group | The four-position trial used only ready encodings. Deliberate extra buffering and a four-frame Listener were not tested. Do not infer their performance from the Thinker test. |

### Scheduling, TTS and conversation

| Trial | Result and decision |
| --- | --- |
| Strict input priority | [M1 scheduling](validation/m1.md) processed 704 frames in two minutes while delivering zero samples. Keep bounded alternation. |
| Smaller prefill slices and extra fences | [Split prefill](validation/scheduling.md) increased estimated gaps in both comparisons and gave no consistent maximum-wait benefit. |
| Limit paired codec steps whenever input or speech waits | Local `7b728b8`. With both Core ML components, the speech-only policy reduced final backlog by 198–264 ms but added 78–276 ms of gaps. Less audio was generated before cancellation. |
| State-aware TTS scheduling on top of paired Thinker | Local `09ade61`. Tried playback thresholds of 240 ms while writing, 400 ms while speaking and 160 ms on incoming speech. On the repeat, end backlog fell from 735 to 636 ms but gaps rose from 641 to 903 ms. Writing GPU wait stayed near 39 ms. The first run included a 3.09 s Listener stall. Count down the reserve by wall time as well as playback acknowledgements. |
| Smaller waveform chunks | [Chunk tests](validation/m1.md) found faster first audio with 1/4 but worse sustained synthesis. The later ignored `chunk_comparison` test switches decoder backends between 2/4 and 1/2. Both the baseline and fused predictor saw peak error 0.00337 against a 0.0001 tolerance. Keep the decoder fixed for predictor comparisons. |
| Group predictor submissions, concatenate KV, pass predicted IDs straight to the Talker | [Predictor trials](validation/duplex.md) found groups of 2/4/7 slower than immediate submission. Concatenating KV did not help. Delaying ID readback saved 4.9% in isolated codec time but worsened both duplex backlog comparisons. |
| Entire 15-code predictor in one Core ML graph | Local `ad77711`. MLX INT4 took 18.52 ms with 405/405 IDs matching. FP16 Core ML CPU took 221 ms with 293 matches. CPU + ANE took 410 ms with 281 matches. Graph placement favoured CPU for top-k and gathers. Revisit only with a different representation or execution strategy. |
| Fused predictor Q/K RMSNorm and RoPE on Metal | Local `347aa6a`. Mean fell from 17.76 to 17.06 ms with 960/960 IDs and identical fixed-decoder PCM. Paced interruption gaps improved from 661 to 591 ms while backlog rose from 724 to 747 ms. Additional gate/up/SwiGLU fusion and fused KV writes gave little extra benefit. No clear duplex win. |
| Split speech at commas and conjunctions as well as semicolons | A list could trigger eight synthesis jobs instead of two sentences. Each restart needs prefill and initial audio. Live feedback favoured sentence-level output. Revisit if long first sentences dominate latency, ideally with continuity across chunks. |
| Prompt requiring a short opening sentence | The live session had terse replies and a refused list. Both prompts listed all 50 states in fresh replays, so prompt causation is unresolved. The original prompt was restored. Check multi-turn context and factual accuracy separately. |
| TTS temperature sweep | A local cloned-voice list generated 8.00 s at 0.9 and 8.96 s at 0.8, including long quiet intervals. At 0.7 it took 3.44 s. At 0.5 another list was silent, and greedy decoding produced silence on the probes. The 0.7 cap is an empirical choice. Test several voices and listen for omissions. |

## How to compare a change

Follow the [Mac setup](README.md#first-run-on-a-new-mac) first. Use the same model revisions, synthetic reference, system prompt, build profile and power conditions for both builds. Record the chip, memory, macOS, Git revision and startup messages. Time the first compilation, cache miss and warm startup separately.

Run these short checks from the repository root. Each invocation uses a fresh output directory under the ignored build tree. The question tests normal speech. The interruption stresses simultaneous writing, playback and cancellation.

```sh
cargo fmt --check
cargo test --locked --release
cargo build --locked --release
out=$(mktemp -d target/replay.XXXXXX)
git rev-parse HEAD > "$out/revision.txt"
run_replay() {
    label="$1"
    shift
    ./target/release/speech "$@" --backbone 4b --voice-ref validation/voice.wav \
        --output "$out/$label.wav" --trace "$out/$label.csv" \
        > "$out/$label.log" 2>&1
}
run_replay question wav --input validation/question.wav --tail-frames 98
run_replay interrupt wav --input validation/interrupt.wav --tail-frames 0
run_replay throughput bench --input validation/interrupt.wav --frames 202
ruby validation/ane-listener/stats.rb "$out"/*.csv
cat "$out"/*.log
```

- **Paced WAV** measures arrival-to-completion age as queue age plus processing time. Backlog is lateness beyond the 80 ms deadline. Report mean, P95, peak and final backlog and recovery after interruptions. A low mean can coexist with a late response.
- **Unpaced bench** includes waiting for the next encoded row and simulates backlog without banking idle time. Compare it only with the same mode. The stats script's listener average uses the even-numbered input frames.
- **Playback** needs a separate clock. Compare first PCM, estimated gaps, samples played and discarded, reply content, yield probabilities and cancellation frames. Historical counting replays cancelled at 126 and 188. Sentence-level TTS can play far fewer samples before those same decisions. A short first reply can even be cancelled before its first audio.
- **Live tests** should also check microphone drops, starvation transitions, a short greeting, yes/no answers, a list and interruption during playback. A frame trace does not contain words or audio. Keep personal transcripts and recordings local.
- **Repeat small differences** in reverse order. Use the [optional system monitor](README.md#performance-checks) to flag swap, pressure and thermal changes. Effective weight throughput is a proxy. It does not measure DRAM traffic. Keep `FVOICE_PROFILE` unset for timing comparisons because it adds synchronization.

For an isolated 4B change, run the [paired benchmark](validation/thinker-pairs/README.md#reproduction) as well. Use [the CPU contention test](README.md#performance-checks) for placement experiments and [the streaming decoder check](README.md#build-details) for waveform changes. The [historical M1 report](validation/m1.md) covers the original 9B work, tool calls and live device checks.

## Open questions

First establish a matched M3 Pro baseline. Investigate the writing interval separately from listening and post-writing recovery. Mixed INT3/INT4 Thinker weights, a 1.7B backbone, speculative text or codebook decoding, and a dedicated Metal 4 TensorOps comparison have no recorded end-to-end result here. A newer MLX backend or a different chip can justify a focused repeat.

For each new trial add a row here or link a report under `validation/`. Record the date, device, control and candidate revisions, exact commands, relevant metrics, correctness checks, decision and what would change that decision. Preserve negative results even when removing the implementation.

## 2026-12-16 · Steelbeach phone Listener experiment

The 4B phone endpoint bypasses the Mac Listener and Qwen worker. On a 16 GB
M1 the Swift frontend with the four exported Core ML stacks tracked the
Metal Listener on validation/question.wav. Worst relative L2 across 28
rows was 0.0029 with scalar convolutions and 0.0020 after switching the
initial projection, depthwise operations and activations to Accelerate.
Keep Accelerate. Both implementations produced the expected Paris reply
on the iPhone 16 Pro. The final paced Debug replay fed 127 frames in
10.1602 s for 10.16 s of input and received all 127 confirmations over
local TLS. This measures paced delivery after model preparation, not
uncapped inference speed or an improvement to Mac throughput. The first
build lacked comparable timing. A separate unpaced Mac feature replay
of validation/interrupt.wav with playback confirmations deliberately
withheld emitted cancellation for the counting response. That checks
the remote playback gate, not acoustic echo handling. Repeat on the
12 Pro Max and 14 before deciding the minimum device. Measure sustained
queue age and live barge-in separately.

### Live microphone follow-up

The iPhone 16 Pro with Vera passed file replay but sent zero live frames
with a player attached to the microphone engine. Waiting 15 seconds and
adding a muted monitoring bus did not recover input. Using a separate
playback engine and requesting system echo cancellation when supported
produced over 375 consecutive frames on the same phone and M1. These
changes were tested together. Recheck older phones on the voice processing
fallback before drawing conclusions about them. Reinstalling the app
can incur over a minute of Core ML preparation despite cached weights.
Steelbeach now prepares a fresh Listener in advance and shares the
in-flight Pocket TTS load with the call. No user audio is cached.

### Phone delegation formatting, 16 December 2026

Two live tool calls failed parsing. Their text was not logged. In agent mode
the 4B model now selects the tool and writes the task through its closing
parameter tag. The session supplies the fixed header and footer for the
single available tool. Keep the parser and reject incomplete arguments.

On a 16 GB M1 running macOS 26.6.2, release build at 312b098 with the local
phone changes, three unpaced WebSocket feature replays with simulated
playback receipts each delegated once before and after. The two capitals
were answered directly and the follow-up about completion produced no
extra task. The directory, cat image and directory with follow-up dispatched
at frame indices 269, 67 and 81 before and 256, 56 and 70 after. First speech
indices stayed at 35, 43 and 56. These are protocol checks, with no audio
playback or frame latency measurements. They do not reproduce the original
failures. Revisit if live logs show incomplete arguments or rejected calls.

### Managed phone transport, 16 December 2026

On a 16 GB M1, a Watchdog WebSocket proxy and a 1,400-character DM
prefill took about 10 seconds to open Rex. A live iPhone call reached
the existing 20-frame disconnect limit after 82 receipts. On a paced
135-frame synthetic image request over a local Unix socket, the serial
worker averaged 88 ms per frame (P95 108 ms), with peak and final
receipt age 1,261 ms. Speculatively pairing already queued features
averaged 80 ms (P95 123 ms), with peak age 942 ms and final age 168 ms.
Both first spoke at frame 43 and delegated at frame 56. With pairing
and no DM prefill another live call still reached the limit after 140
receipts. Neither replay included actual TTS or measured playback gaps.

Keep the original direct phone WebSocket and serial remote inference.
Supervise the persistent server separately and use a private control
socket for agent events only. A paced 358-frame standalone loopback
replay with simulated playback averaged 79 ms (P95 93 ms), with peak
receipt age 494 ms, final age 205 ms and first speech at frame 40.
These single runs include transport overhead and variable desktop GPU
load. Compare on a quiet machine and verify live speech before drawing
throughput conclusions. Revisit pairing only if direct calls under
sustained load need extra headroom.

A subsequent direct live call using the original serial path ran out
of headroom at 200 receipts during a delegation. For managed agent calls
only, reuse the existing causal two-row Thinker path when a complete
second feature message is already queued. Never wait for a pair or look
past a control message. The startup prompt contains no prior DM messages.
Keep the original serial path for standalone calls.

A paced 358-frame direct agent replay with a synthetic control peer,
three indexed skills and a simulated tool completion averaged 78.8 ms
per frame (P95 109.9 ms). The queue peaked at nine waiting frames and
drained by the end. Peak and final receipt ages were 769 and 70 ms.
First speech was at frame 35, a cancellation at 245, one delegation
at 256 and spoken completion text at 301. Playback confirmations were
simulated, so this does not measure speaker gaps. These conditions differ
from the standalone run. Check sustained calls on the actual device.

### Managed completion speech

In the live paired call, the signed task and 248-character threaded
reply both arrived. The phone hit the 20-frame limit after 183
acknowledgements around result delivery. Avoid putting a long tool
prefill and another decode on the frame path. Wait for quiet and put
the bounded answer directly through the existing phrase, yield and
playback machinery. Standalone tool results keep the original path.

With the same M1, a 358-frame paced direct replay using the configured
Rex capability labels and a longer synthetic response averaged 78.8 ms
(P95 99.7 ms). Peak queue was ten, final queue zero, peak receipt age
860 ms and final age 75 ms. First speech was at frame 35, cancellation
at 245, delegation at 256 and the supplied answer at 287. Playback was
simulated. The inputs differ from the previous run, so this checks
delivery and headroom, not a speedup. Revisit if follow-up requests
need the full tool result in the voice model's own context.

### Restore model-generated completion summaries

Keep managed spoken task results in the Thinker's call context. In a
200-frame paced comparison on the same M1 with a synthetic task reply,
the original server peaked at 11 queued frames, the managed server with
model summaries at 13 and direct reading at 6. All drained the queue.
Both model paths generated the same short summary. These were single
runs with simulated playback. Direct reading reduced the peak but lost
result context. Keep the original summary behavior and investigate
measured stalls before changing that behavior again.

### Answer a stopped task directly

In a managed phone replay on the M1, a simulated Watchdog accepted
a delegation and returned the question “What's the capital of France?”
with the stop acknowledgement. The 4B model said “Paris.” six frames
later. Plain cancellation produced no further speech. Neither action
sent another delegation. In single runs of 200 frames paced at 80 ms,
the respective peaks were eight and six queued frames, both draining
to zero. Playback acknowledgements were simulated. The mock reader
reported EOF on teardown after all frames were acknowledged.

Block the tool token only for the requested direct answer. Queue that
answer until the current turn is clear, invalidate speculative reuse
and leave ordinary completion summaries on the existing result path.

### Separate overlapping call results

Two simulated Watchdog replies arrived together in a 330-frame
managed 4B replay on the M1. Queuing them separately still let the
model mention the cat image twice. Giving each result its short task
description and asking for just that result produced one image
announcement followed by the two filenames. Peak backlog was 13
frames and drained to zero with simulated playback. This checks a
single pair of tasks and does not establish a general latency change.

The model needs cancellation in its context to avoid claiming a result
later. A tool message alone prompted an unsolicited spoken reply in
replay. Keep plain cancellation silent until speech or another update.
For Answer directly, supply only the replacement question to the model.
