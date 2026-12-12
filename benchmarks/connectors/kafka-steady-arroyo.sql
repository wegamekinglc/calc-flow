CREATE TABLE input_data (
  id BIGINT NOT NULL, ts BIGINT NOT NULL, price DOUBLE PRECISION NOT NULL,
  symbol TEXT NOT NULL, pad TEXT NOT NULL
) WITH (
  connector = 'kafka', type = 'source', bootstrap_servers = '127.0.0.1:29392',
  topic = 'compare-input', format = 'json', 'source.offset' = 'earliest',
  'source.group_id' = 'dal621-arroyo', 'source.read_mode' = 'read_committed',
  client_configs = 'fetch.queue.backoff.ms=50,queued.max.messages.kbytes=65536'
);
CREATE TABLE projection_out (id BIGINT NOT NULL) WITH (
  connector = 'kafka', type = 'sink', bootstrap_servers = '127.0.0.1:29392',
  topic = 'compare-arroyo', format = 'json', 'sink.commit_mode' = 'exactly_once',
  client_configs = 'acks=all,compression.type=none'
);
INSERT INTO projection_out SELECT id FROM input_data;
