# Listener feed-forward timing on the 16 GB M1

Run `validation/ane-ff/run.sh` from the checkout root with the local 4B
model installed. Override `FVOICE_MODEL` if needed. The script needs the
Tahoe Xcode tools and about 3 GB of temporary storage. It prints a fresh
directory containing the model exports, inputs, references and measurements.
Initial ANE compilation can take several minutes. No deployed binaries are changed.

The Rust test taps the two normalized input rows at each feed-forward
module during a replay of validation/question.wav. Each of 24 encoder
layers has two such modules. Each module uses two real FP16 matrices
(1024 → 4096 → 1024) with SiLU in between. The comparison excludes layer
normalization, the half-scale residual add and surrounding attention and
convolution. The exporter uses the [Core ML schema](https://github.com/apple/coremltools/tree/main/mlmodel/format)
to represent each projection as a 1×1 convolution and SiLU as sigmoid and
multiply. The input and output interfaces are FP32.

## Interpreting the measurements

Metal grouped queues all projections on the GPU with one wait, approximating
the absence of intermediate host waits in the actual encoder. Serial Metal
deliberately adds a wait after each module. Both feed captured activations to
each module independently. Core ML uses one synchronous prediction per
module. The copy measurement includes conversion between two contiguous
rows and channels-first layout. The predict measurement has inputs already
prepared. Neither measures the additional MLX synchronizations required
for switching devices in a real stream.

The six-way control uses both modules from layers 0, 11 and 23. It puts
six independent pairs of projections into one graph with six inputs and
six outputs. It demonstrates the effect of fewer calls. In the real network
the inputs depend on the intervening operations, so this grouping cannot
be used directly.

Metal uses 12 timed passes after three warmups. Core ML uses 24 passes
per timing boundary after validating 13 two-frame inputs per module.
The compute plan reported the Neural Engine as the preferred device for
all 192 operations across 48 models. These are placement preferences,
not a hardware execution trace. CPU-only Core ML provides a control.

## Findings on the M1

| Two-frame workload | Median ms |
|---|---:|
| 48 modules, Metal grouped | 15.71 |
| 48 modules, Metal with a wait per module | 44.16 |
| 48 separate Core ML calls, CPU only, including layout conversion | 97.25 |
| 48 separate Core ML calls, CPU + ANE, prepared inputs | 28.24 |
| 48 separate Core ML calls, CPU + ANE, including layout conversion | 28.52 |
| Six modules, Metal grouped | 2.30 |
| Six modules, separate Core ML calls, prepared inputs | 3.15 |
| Six modules in one Core ML call, prepared inputs | 2.12 |

The [raw samples](results/timings.csv) contain backend, module count,
timing boundary, zero-based pass and total milliseconds per sweep. The
[per-module errors](results/accuracy.csv) use zero-based module index
2 × layer + 0 or 1. Aggregate relative L2 error was 0.118% for CPU + ANE
and 0.000114% for CPU only. The largest relative error was 10.78% in
layer 11's first feed-forward module. That module's output RMS was
0.01297 and the RMS error was 0.00140. Errors were measured against
each module's Metal output using the same input. This does not quantify
how error propagates through the Listener or affects turn-taking.

The 48-call path uses more time than the Metal work it could replace.
It would also require synchronization with the intervening GPU work.
The six-way result motivates testing one entire Conformer block in a
single call before considering an ANE port. No full pipeline or live
audio was tested in this experiment.

A [fresh export and repeat](results/repeat.csv) measured 15.88 ms for
grouped Metal and 28.38 ms for the 48 separate Core ML calls including
layout conversion. The six-module control took 2.26 ms on Metal and
2.06 ms in a single Core ML call. Device preparation took about three
minutes on this repeat, excluded from the warm timings.
