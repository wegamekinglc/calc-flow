#!/usr/bin/env bash
set -euo pipefail
: "${KAFKA_HOME:?point to kafka_2.13-3.9.0}"
: "${JAVA_HOME:?point to Java 21}"
assets=$(cd -- "$(dirname -- "$0")" && pwd)
CONNECTOR_TASKSET_BIN=$(realpath -e -- "${CONNECTOR_TASKSET_BIN:-$(type -P taskset)}")
export CONNECTOR_TASKSET_BIN
cd -- "$CONNECTOR_OUTPUT"
run_dir=$(mktemp -d "$CONNECTOR_OUTPUT/broker.XXXXXX")
broker_pid=
producer_pid=
daemon_pid=
if [[ -n ${MULTICA_CLI_PATH:-} ]]; then
    daemon_pid=$(GODEBUG=tlsmlkem=0 "$MULTICA_CLI_PATH" daemon status --output json | python3 -c 'import json,sys; print(json.load(sys.stdin)["pid"])')
fi
export DAEMON_PID="$daemon_pid"
cleanup() {
    for child in "$producer_pid" "$broker_pid"; do
        if [[ -n "$child" && "$child" != "$daemon_pid" ]] && kill -0 "$child" 2>/dev/null; then
            kill "$child"
            wait "$child" || true
        fi
    done
    cp "$run_dir/server.properties" kafka-final-kraft.properties
    tail -100 "$run_dir/broker.log" > kafka-final-broker-tail.log
    rm -rf -- "$run_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export LOG_DIR="$run_dir/logs"
export KAFKA_HEAP_OPTS="-Xms2g -Xmx4g -XX:ActiveProcessorCount=12"
export CALC_FLOW_KAFKA_BOOTSTRAP=127.0.0.1:29392
cat > "$run_dir/server.properties" <<CONFIG
process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:29393
listeners=PLAINTEXT://127.0.0.1:29392,CONTROLLER://127.0.0.1:29393
advertised.listeners=PLAINTEXT://127.0.0.1:29392
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
inter.broker.listener.name=PLAINTEXT
log.dirs=$run_dir/data
num.network.threads=8
num.io.threads=16
num.partitions=24
default.replication.factor=1
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
min.insync.replicas=1
auto.create.topics.enable=false
group.initial.rebalance.delay.ms=0
CONFIG
tool() {
    KAFKA_HEAP_OPTS="-Xms64m -Xmx256m" "$KAFKA_HOME/bin/$@"
}
topics() {
    tool kafka-topics.sh --bootstrap-server "$CALC_FLOW_KAFKA_BOOTSTRAP" "$@"
}
cluster_id=$(tool kafka-storage.sh random-uuid)
tool kafka-storage.sh format -t "$cluster_id" -c "$run_dir/server.properties"
"$CONNECTOR_TASKSET_BIN" -c "$BROKER_CPU" "$KAFKA_HOME/bin/kafka-server-start.sh" "$run_dir/server.properties" > "$run_dir/broker.log" 2>&1 &
broker_pid=$!
for _ in {1..30}; do
    if timeout 6s bash -c 'until (echo > /dev/tcp/127.0.0.1/29392) 2>/dev/null; do sleep .25; done'; then
        break
    fi
    kill -0 "$broker_pid"
done
timeout 15s "$KAFKA_HOME/bin/kafka-broker-api-versions.sh" --bootstrap-server "$CALC_FLOW_KAFKA_BOOTSTRAP" > kafka-final-api.log
export COMPARE_ROOT="$run_dir"
export BROKER_PID="$broker_pid"
"$COMPARE_PYTHON" "$assets/kafka.py"
