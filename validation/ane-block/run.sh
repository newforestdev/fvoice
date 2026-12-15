#!/bin/bash
# From the repository root. Only the test executable captures tensors.
set -euo pipefail
export FVOICE_MODEL=${FVOICE_MODEL:-../fvoice-models/AmphionLive-1.0-4B-MLX-4bit}
export FVOICE_PROBE=$(mktemp -d "${TMPDIR:-/tmp}/fvoice-block.XXXXXX")
dir=$FVOICE_PROBE
echo "Output in $dir"
probe=validation/ane-block
swiftc -O "$probe/bench.swift" -o "$dir/bench"
cargo test --locked --release --lib conformer_probe -- --ignored --nocapture 2>&1 | tee "$dir/metal.log"
ruby "$probe/export.rb" "$dir"
for file in "$dir"/*.mlmodel; do
  xcrun coremlcompiler compile "$file" "$dir"
done
"$dir/bench" "$dir" > "$dir/ane.log"
"$dir/bench" "$dir" --cpu > "$dir/cpu.log"
"$dir/bench" "$dir" > "$dir/repeat.log"
awk '/^placement / {n[$NF]++} END {for (k in n) print "preferred", k, n[k]}' "$dir/ane.log"
ruby "$probe/stats.rb" "$dir"/{metal,ane,cpu,repeat}.log
