#!/usr/bin/env bash
# Install the versioned Linux x86_64 connector fixtures into a private tools directory.
set -euo pipefail
tools=$(realpath -m -- "$1")
env_file=$2
mkdir -p "$tools"

download_archive() {
    local url=$1 archive=$2 delay
    # curl --retry discards partial downloads. Resume only this install's bytes.
    rm -f -- "$archive" || return 1
    for delay in 0 1 2 4; do
        sleep "$delay"
        if curl --fail --silent --show-error --location --max-time 300 \
            --continue-at - --output "$archive" "$url"; then
            return 0
        elif (( $? == 33 )); then
            # The server ignored the range. Retry with a full request.
            rm -f -- "$archive" || return 1
        fi
    done
    return 1
}

install_archive() {
    local name=$1 url=$2 sha=$3 variable=$4 relative=$5
    local archive="$tools/$name.tgz" destination="$tools/$name"
    if ! download_archive "$url" "$archive" ||
        ! printf '%s  %s\n' "$sha" "$archive" | sha256sum --check --status ||
        ! mkdir -p "$destination" ||
        ! tar -xzf "$archive" -C "$destination" ||
        [[ ! -e "$destination/$relative" ]]; then
        printf '%s dependency unavailable or failed checksum validation\n' "$name" >&2
        return 0
    fi
    printf '%s=%s\n' "$variable" "$destination/$relative" >> "$env_file"
}

install_archive kafka \
    https://archive.apache.org/dist/kafka/3.9.0/kafka_2.13-3.9.0.tgz \
    abc44402ddf103e38f19b0e4b44e65da9a831ba9e58fd7725041b1aa168ee8d1 \
    KAFKA_HOME kafka_2.13-3.9.0
install_archive arroyo \
    https://github.com/ArroyoSystems/arroyo/releases/download/v0.16.0/arroyo-linux-x86_64.tar.gz \
    3e4a30603df9782b6e0a44f1f43d24be251c88c64aa091176dc12e2436fb34a6 \
    ARROYO_BIN arroyo-linux-x86_64/arroyo
install_archive risingwave \
    https://github.com/risingwavelabs/risingwave/releases/download/v3.1.2/risingwave-v3.1.2-x86_64-unknown-linux.tar.gz \
    a0a41b9d048b12ed9342af38986eb0aca9fbf3538140a225288dbf29946d5ad6 \
    RW_BIN risingwave
install_archive clickhouse \
    https://packages.clickhouse.com/tgz/lts/clickhouse-common-static-26.8.61.11-amd64.tgz \
    a16d16dba50322811316844a1c0ea5886b3061908cd9a74dfa2a35ef257fe1d4 \
    CLICKHOUSE_BIN clickhouse-common-static-26.8.61.11/usr/bin/clickhouse

if [[ -n ${JAVA_HOME_21_X64:-} && -x $JAVA_HOME_21_X64/bin/java ]]; then
    printf 'JAVA_HOME=%s\n' "$JAVA_HOME_21_X64" >> "$env_file"
else
    printf 'Java 21 hosted toolchain unavailable\n' >&2
fi
