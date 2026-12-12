CREATE SOURCE input_data (
  id BIGINT, ts BIGINT, price DOUBLE PRECISION, symbol VARCHAR, pad VARCHAR
) WITH (
  connector = 'kafka', properties.bootstrap.server = '127.0.0.1:29392',
  topic = 'compare-input', scan.startup.mode = 'earliest',
  properties.fetch.queue.backoff.ms = '50', properties.queued.max.messages.kbytes = '65536'
) FORMAT PLAIN ENCODE JSON;
CREATE SINK projection_out AS SELECT id FROM input_data WITH (
  connector = 'kafka', properties.bootstrap.server = '127.0.0.1:29392',
  topic = 'compare-risingwave', properties.request.required.acks = '-1'
) FORMAT PLAIN ENCODE JSON (force_append_only = 'true');
