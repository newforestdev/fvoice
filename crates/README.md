# Local MLX and speech sources

Adapted from [OminiX-MLX at 3c22ec5](https://github.com/OminiX-ai/OminiX-MLX/tree/3c22ec5c4f1d2d48521c6ebaf9f20794e4d062ce).
The upstream Rust licenses are included in [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE). The MLX Rust workspace credits Minghua Wu
and David Chavez. Apple MLX-C includes its own [license](mlx-rs/mlx-sys/src/mlx-c/LICENSE)
and [acknowledgments](mlx-rs/mlx-sys/src/mlx-c/ACKNOWLEDGMENTS.md).

* `mlx-rs` includes the bindings, procedural macros and MLX-C sources.
  The build uses local native libraries or builds Apple MLX with CMake.
* `mlx-rs-core` provides cache, memory and Metal utilities.
* `qwen3-tts-core` contains configuration and errors.
* `qwen3-tts-mlx` contains the Base inference path. Local changes include
  reusable speaker conditioning, Base projection handling, resumable generation,
  model-driven phrase endings and stateful streaming waveform decoding.

These sources are maintained in fvoice. The upstream link records provenance only.
