#!/bin/bash
# Run from the fvoice root. The experimental binary reads these two
# compiled Core ML models from target/ane at startup.
set -euo pipefail
mkdir -p target/ane
for frames in 2 4; do
  model="target/ane/phase$frames"
  ruby validation/ane/export.rb "$frames" "$model.mlmodel" --polyphase
  xcrun coremlcompiler compile "$model.mlmodel" target/ane
done
cargo build --locked --release
