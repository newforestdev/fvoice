#!/bin/bash
# Run from fvoice after installing the development app on the paired phone.
set -euo pipefail
umask 077
device=${1:?Pass the paired device ID}
bundle=${2:-net.steelbeach.hive}
ip=${FVOICE_IP:-}
dir=target/PhoneListener
ruby phone-model.rb
if [[ ! -s target/phone.token ]]; then
    openssl rand -hex 32 >target/phone.token
fi
if [[ -z "$ip" ]]; then
    host=$(tailscale status --json | ruby -rjson -e 'puts JSON.parse(STDIN.read).fetch("Self").fetch("DNSName").chomp(".")')
    [[ "$host" == *.ts.net ]] || exit 1
    printf 'wss://%s/voice\n%s\n' "$host" "$(cat target/phone.token)" >"$dir/connection.txt"
else
    if [[ ! -s target/phone-key.der || ! -s "$dir/server.der" ]] ||
       ! openssl x509 -inform DER -in "$dir/server.der" -checkend 86400 -noout ||
       ! openssl x509 -inform DER -in "$dir/server.der" -noout -checkip "$ip" | grep -q 'does match'; then
        openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
          -keyout target/phone-key.pem -outform DER -out "$dir/server.der" -days 365 \
          -subj "/CN=$ip" -addext "subjectAltName=IP:$ip" -addext "extendedKeyUsage=serverAuth" \
          -addext "basicConstraints=critical,CA:FALSE"
        openssl pkcs8 -topk8 -nocrypt -in target/phone-key.pem -outform DER -out target/phone-key.der
        rm target/phone-key.pem
    fi
    printf 'wss://%s:9826\n%s\n' "$ip" "$(cat target/phone.token)" >"$dir/connection.txt"
fi
tail -c 68432 validation/question.wav >"$dir/question.pcm"
xcrun devicectl device copy to --device "$device" --domain-type appDataContainer \
    --domain-identifier "$bundle" --source "$dir" --destination 'Library/Application Support/PhoneListener'
