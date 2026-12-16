#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
job=net.maximumroi.fvoice
if ! launchctl print "gui/$(id -u)/$job" >/dev/null 2>&1; then
    echo "Standalone fvoice job is not loaded. For Watchdog, follow watchdog/VOICE.md in Maximum ROI." >&2
    exit 1
fi
bin="$HOME/Library/Application Support/MaximumROI/fvoice/bin"
: "${SIGN_IDENTITY:?Set SIGN_IDENTITY to the installed Apple Development signing identity}"
test -x "$bin/speech"
stage=$(mktemp "$bin/speech.XXXXXX")
lib=$(mktemp "$bin/listener.XXXXXX")
trap 'rm -f "$stage" "$lib"' EXIT
install -m 755 target/release/speech "$stage"
rpath=$(otool -l "$stage" | awk '/cmd LC_RPATH/{getline; getline; sub(/^ *path /,""); sub(/ \(offset .*/,""); print; exit}')
install -m 755 "$rpath/libAneListener.dylib" "$lib"
codesign --force --sign "$SIGN_IDENTITY" --identifier "$job.listener" "$lib"
codesign --verify --strict "$lib"
install_name_tool -rpath "$rpath" '@executable_path' "$stage"
codesign --force --sign "$SIGN_IDENTITY" --identifier "$job" "$stage"
codesign --verify --strict -R='anchor apple generic' "$stage"
if codesign --verify -R='anchor apple generic' "$bin/speech" 2>/dev/null; then
    requirement=$(codesign -d -r- "$bin/speech" 2>&1 | sed -n 's/^designated => //p')
    codesign --verify -R="$requirement" "$stage"
fi
if lsof -nP -iTCP:9826 -sTCP:ESTABLISHED >/dev/null; then
    echo 'End the active call before updating.' >&2
    exit 1
fi
mv "$lib" "$bin/libAneListener.dylib"
cp -p "$bin/speech" "$bin/speech.previous"
mv "$stage" "$bin/speech"
launchctl kickstart -k "gui/$(id -u)/$job"
