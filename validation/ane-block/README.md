# Streaming Listener block on the M1

Run `validation/ane-block/run.sh` from the checkout root on Tahoe with Xcode,
Rust and Ruby. Set FVOICE_MODEL to override the default 4B model directory.
The script prints a temporary path containing about 180 MB of weights,
captures and compiled models. Only measurements are checked in.
Run `ruby validation/ane-block/stats.rb validation/ane-block/results/*.txt`
to summarise the saved run.

The release test captures block 12 of 24 after the usual 76 priming frames,
using 40 pairs of frames from repeated question.wav audio. The model takes
two hidden rows, a mask, 56 previous key and value rows and eight previous
convolution rows. It returns two output rows and all three updated histories.
The graph includes both feed-forward modules, relative attention and the
gated convolution. Explicit channel reductions for normalisation resolved
Core ML error -7 when loading the original layer-normalisation graph.

| 16 GB M1, ms per pair | Mean | Median | P95 |
| --- | ---: | ---: | ---: |
| MLX Metal, isolated block | 2.168 | 2.032 | 2.939 |
| Core ML CPU only | 4.005 | 3.994 | 4.043 |
| Core ML CPU and ANE | 1.234 | 1.206 | 1.347 |
| Core ML CPU and ANE repeat | 1.246 | 1.215 | 1.443 |
| MLX Metal, whole Listener | 31.669 | 31.482 | 32.351 |

Block timings include 160 warm calls each. MLX restores captured history,
evaluates the output and updated history together and checks the first
replay against the original output exactly. Core ML feeds state forward
within each 40-call pass. Its timings include input dictionary construction
and synchronous prediction. All input tensors are resident before timing.
Whole Listener timings cover 28 calls that ran the encoder after warmup.
Metal amortises dispatch and synchronisation across the full stack.

Core ML preferred ANE for 101 operations including all nine convolutions,
three matrix multiplies and softmax. Eighteen normalisation constants and
intermediates had unknown placement. This is a plan, not a hardware trace.
Output relative L2 against MLX was 0.0817% with reference histories and
0.0836% with carried histories. The latter had peak absolute error 0.143.
Key, value and convolution history relative errors were 0.0627%, 0.0843%
and 0.0774%. These checks cover one primed block with fixed upstream inputs.
They cannot establish stacked accuracy, cold-start behaviour or duplex speed.

The two ANE means extrapolate to 29.6–29.9 ms for 24 blocks before the
front end. A single block reuses its weights. Measure several consecutive
distinct blocks together before drawing conclusions about memory traffic,
GPU overlap or audio backlog.
