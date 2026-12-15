#!/bin/bash
# From the repository root. Only the test executable captures tensors.
set -euo pipefail
export FVOICE_MODEL=${FVOICE_MODEL:-../fvoice-models/AmphionLive-1.0-4B-MLX-4bit}
export FVOICE_PROBE=$(mktemp -d "${TMPDIR:-/tmp}/fvoice-ff.XXXXXX")
dir=$FVOICE_PROBE
echo "Output in $dir"
probe=validation/ane-ff
swiftc -O "$probe/bench.swift" -o "$dir/bench"
cargo test --locked --release --lib listener_ff_probe -- --ignored --nocapture 2>&1 | tee "$dir/metal.log"
ruby "$probe/export.rb" "$dir"
ruby "$probe/export.rb" "$dir" --group
for file in "$dir"/*.mlmodel; do
  xcrun coremlcompiler compile "$file" "$dir"
done
"$dir/bench" "$dir" > "$dir/ane.log"
"$dir/bench" "$dir" --cpu > "$dir/cpu.log"
"$dir/bench" "$dir" --group > "$dir/group.log"
"$dir/bench" "$dir" --six > "$dir/six.log"
grep -h '^accuracy' "$dir"/{ane,cpu,group,six}.log
awk '/^placement / {n[$NF]++} END {for (k in n) print "preferred", k, n[k]}' "$dir/ane.log"
ruby "$probe/stats.rb" "$dir"/{metal,ane,cpu,group,six}.log
