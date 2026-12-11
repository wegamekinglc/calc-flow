#!/usr/bin/env bash
set -euo pipefail
umask 077

fixture_dir=${1:?pass a fresh fixture directory}
container=${2:?pass a unique disposable container name}
image='mysql@sha256:d749cff259216c79bc22f77d1f1cbbe8a4673cfa22d9ad810fa4119b03e183e1'
mkdir -p "$fixture_dir/private" "$fixture_dir/public"
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 2 \
  -keyout "$fixture_dir/private/ca.key" -out "$fixture_dir/public/ca.pem" \
  -subj /CN=CalcFlowManagedMySQLFixture
openssl req -newkey rsa:2048 -nodes -sha256 -keyout "$fixture_dir/public/server.key" \
  -out "$fixture_dir/private/server.csr" -subj /CN=localhost
printf '%s\n' 'subjectAltName=IP:127.0.0.1,DNS:localhost' 'extendedKeyUsage=serverAuth' \
  > "$fixture_dir/private/extensions.cnf"
openssl x509 -req -sha256 -days 2 -in "$fixture_dir/private/server.csr" \
  -CA "$fixture_dir/public/ca.pem" -CAkey "$fixture_dir/private/ca.key" \
  -CAserial "$fixture_dir/private/ca.srl" -CAcreateserial \
  -extfile "$fixture_dir/private/extensions.cnf" -out "$fixture_dir/public/server.pem"

mysql_group="$(timeout 180s docker run --rm --entrypoint id "$image" -g mysql)"
sudo chgrp "$mysql_group" "$fixture_dir/public" "$fixture_dir/public/server.key"
chmod 750 "$fixture_dir/public"
chmod 640 "$fixture_dir/public/server.key"
chmod 644 "$fixture_dir/public/ca.pem" "$fixture_dir/public/server.pem"
printf 'CALC_FLOW_MYSQL_CDC_CONTAINER=%s\n' "$container" >> "$GITHUB_ENV"
timeout 180s docker run --detach --name "$container" --publish 127.0.0.1::3306 \
  --env MYSQL_ROOT_PASSWORD=managed-admin-fixture --env MYSQL_DATABASE=calcflow \
  --mount "type=bind,src=$fixture_dir/public,dst=/cf/tls,readonly" \
  "$image" --require-secure-transport=ON --server-id=92 --log-bin=calc-bin \
  --innodb-buffer-pool-size=64M --binlog-checksum=CRC32 \
  --binlog-row-image=FULL --binlog-row-metadata=FULL --binlog-transaction-compression=ON \
  --ssl-ca=/cf/tls/ca.pem --ssl-cert=/cf/tls/server.pem --ssl-key=/cf/tls/server.key

for attempt in {1..45}; do
    if timeout 5s docker exec --env MYSQL_PWD=managed-admin-fixture "$container" \
        mysqladmin --host=127.0.0.1 --protocol=TCP --user=root ping; then
        timeout 10s docker exec -i --env MYSQL_PWD=managed-admin-fixture "$container" \
          mysql --user=root < benchmarks/connectors/mysql_managed_cdc/fixture.mysql.txt
        port="$(docker inspect --format '{{(index (index .NetworkSettings.Ports "3306/tcp") 0).HostPort}}' "$container")"
        reader="mysql://cf_cdc_reader:managed-reader-fixture@127.0.0.1:$port/calcflow?prefer_socket=false"
        writer="mysql://cf_cdc_writer:managed-writer-fixture@127.0.0.1:$port/calcflow?prefer_socket=false"
        {
            printf 'CALC_FLOW_MYSQL_CDC_TEST_URL=%s\n' "$reader"
            printf 'CALC_FLOW_MYSQL_CDC_WRITER_URL=%s\n' "$writer"
            printf 'CALC_FLOW_MYSQL_CDC_BENCH_URL=%s\n' "$reader"
            printf 'CALC_FLOW_MYSQL_CDC_BENCH_SQL_URL=%s\n' "$writer"
            printf 'CALC_FLOW_MYSQL_CDC_BENCH_TLS_CA=%s\n' "$fixture_dir/public/ca.pem"
            printf '%s\n' 'CALC_FLOW_MYSQL_CDC_TEST_CA_PEM<<CALC_FLOW_CDC_TEST_CA'
            cat "$fixture_dir/public/ca.pem"
            printf '%s\n' CALC_FLOW_CDC_TEST_CA
        } >> "$GITHUB_ENV"
        exit 0
    fi
    sleep 1
done
docker logs "$container" >&2
exit 1
