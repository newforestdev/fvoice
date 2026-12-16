#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${FVOICE_IP:-}" ]]; then
    export FVOICE_BIND="$FVOICE_IP:9826" FVOICE_FUNNEL=0
else
    export FVOICE_BIND=127.0.0.1:9826 FVOICE_FUNNEL=1
fi
export FVOICE_TOKEN="$(cat target/phone.token)"
exec target/release/speech phone --backbone 4b
