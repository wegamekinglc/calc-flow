#!/usr/bin/env bash
set -euo pipefail
umask 077

fixture_tls=${1:?pass a fresh private fixture directory}
mkdir -p "$fixture_tls/writable" "$fixture_tls/mount"
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 2 \
   -keyout "$fixture_tls/writable/ca.key" -out "$fixture_tls/mount/ca.pem" \
   -subj /CN=CalcFlowBinlogFixtureCA
openssl req -newkey rsa:2048 -nodes -sha256 -keyout "$fixture_tls/mount/server.key" \
   -out "$fixture_tls/writable/server.csr" -subj /CN=localhost
printf '%s\n' 'subjectAltName=IP:127.0.0.1,DNS:localhost' 'extendedKeyUsage=serverAuth' \
   > "$fixture_tls/writable/extensions.cnf"
openssl x509 -req -sha256 -days 2 -in "$fixture_tls/writable/server.csr" \
   -CA "$fixture_tls/mount/ca.pem" -CAkey "$fixture_tls/writable/ca.key" \
   -CAserial "$fixture_tls/writable/ca.srl" -CAcreateserial \
   -extfile "$fixture_tls/writable/extensions.cnf" -out "$fixture_tls/mount/server.pem"
