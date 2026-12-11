//! Integration tests for the M6.5 `ClickHouse` connector: offline option
//! and identifier contracts plus the dedup token derivation, with
//! broker-backed tests gated behind `CALC_FLOW_CONNECTOR_CONTAINERS=1`.

#![cfg(feature = "clickhouse")]

use std::collections::BTreeMap;

use calc_flow_connectors::clickhouse::{ChSourceMode, ClickHouseSourceConfig, ch_identifier};
use calc_flow_connectors::clickhouse_sink::{ClickHouseSink, ClickHouseSinkConfig, dedup_token};
use calc_flow_connectors::register_clickhouse_connectors;
use serde_json::{Value, json};

fn source_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".to_string(), json!("events")),
        ("mode".to_string(), json!("snapshot")),
        ("cursor_column".to_string(), json!("updated_at")),
        ("tie_breaker_column".to_string(), json!("id")),
        ("tie_breaker_unique".to_string(), json!(true)),
        ("max_batch_rows".to_string(), json!(2)),
        (
            "columns".to_string(),
            json!([
                {"name": "updated_at", "data_type": "string", "nullable": false},
                {"name": "id", "data_type": "int64", "nullable": false},
                {"name": "label", "data_type": "string", "nullable": false}
            ]),
        ),
    ])
}

fn incremental_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".to_string(), json!("events")),
        ("mode".to_string(), json!("incremental_query")),
        ("cursor_column".to_string(), json!("updated_at")),
        ("tie_breaker_column".to_string(), json!("id")),
        ("tie_breaker_unique".to_string(), json!(true)),
        (
            "columns".to_string(),
            json!([
                {"name": "updated_at", "data_type": "string", "nullable": false},
                {"name": "id", "data_type": "int64", "nullable": false},
                {"name": "label", "data_type": "string", "nullable": false}
            ]),
        ),
    ])
}

fn sink_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".to_string(), json!("events_out")),
        ("pipeline".to_string(), json!("ch_test")),
        ("output".to_string(), json!("out")),
    ])
}

struct PassUrl;

impl calc_flow::SecretResolver for PassUrl {
    fn resolve(
        &self,
        _reference: &calc_flow::SecretReference,
    ) -> calc_flow::Result<calc_flow::SecretHandle> {
        Ok(calc_flow::SecretHandle::from_bytes(
            connection_url().as_bytes(),
        ))
    }
}

fn containers_enabled() -> bool {
    std::env::var("CALC_FLOW_CONNECTOR_CONTAINERS").is_ok_and(|value| value == "1")
}

fn connection_url() -> String {
    std::env::var("CH_TEST_URL").unwrap_or_else(|_| "http://localhost:8123".into())
}

fn query_url() -> String {
    format!("{}/?user=default", connection_url())
}

#[test]
fn identifiers_reject_injection() {
    assert_eq!(ch_identifier("events").unwrap(), "events");
    let long_name = "a".repeat(64);
    for bad in [
        "",
        "DROP",
        "users; DROP TABLE x",
        "col-name",
        long_name.as_str(),
        "1abc",
        "db.table",
        "col with space",
    ] {
        assert!(ch_identifier(bad).is_err(), "{bad:?} must be rejected");
    }
}

#[test]
fn source_config_parses_modes_and_validates_identifiers() {
    let config = ClickHouseSourceConfig::from_options(&source_options()).expect("snapshot parses");
    assert_eq!(config.mode, ChSourceMode::Snapshot);
    assert_eq!(config.cursor_column, "updated_at");
    assert_eq!(config.tie_breaker_column, "id");

    let config =
        ClickHouseSourceConfig::from_options(&incremental_options()).expect("incremental parses");
    assert_eq!(config.mode, ChSourceMode::IncrementalQuery);

    let mut bad_table = source_options();
    bad_table.insert("table".to_string(), json!("system.users; --"));
    let error = ClickHouseSourceConfig::from_options(&bad_table).expect_err("identifier checked");
    assert!(error.to_string().contains("identifier"), "{error}");

    let mut bad_cursor = source_options();
    bad_cursor.insert("cursor_column".to_string(), json!("1 UNION SELECT 1"));
    let error = ClickHouseSourceConfig::from_options(&bad_cursor).expect_err("cursor validated");
    assert!(error.to_string().contains("identifier"), "{error}");

    let mut bad_tie = source_options();
    bad_tie.insert("tie_breaker_column".to_string(), json!(""));
    let error = ClickHouseSourceConfig::from_options(&bad_tie).expect_err("tie-breaker required");
    assert!(error.to_string().contains("identifier"), "{error}");

    let mut bad_mode = source_options();
    bad_mode.insert("mode".to_string(), json!("cdc"));
    let error = ClickHouseSourceConfig::from_options(&bad_mode).expect_err("cdc rejected");
    assert!(error.to_string().contains("mode"), "{error}");
}

#[test]
fn rust_source_configuration_preserves_struct_literal_construction() {
    use calc_flow::StreamSource as _;
    use calc_flow_connectors::clickhouse::ClickHouseSource;

    let source = ClickHouseSource::new(ClickHouseSourceConfig {
        table: "events".into(),
        mode: ChSourceMode::Snapshot,
        cursor_column: "updated_at".into(),
        tie_breaker_column: "id".into(),
        tie_breaker_unique: true,
        columns: vec![
            calc_flow::ArrowFieldSpec {
                name: "updated_at".into(),
                data_type: "string".into(),
                nullable: false,
            },
            calc_flow::ArrowFieldSpec {
                name: "id".into(),
                data_type: "int64".into(),
                nullable: false,
            },
        ],
        max_batch_rows: 2,
        max_batch_bytes: 4096,
        poll_interval: std::time::Duration::from_millis(500),
        query_timeout: std::time::Duration::from_secs(30),
    })
    .unwrap();
    assert_eq!(source.capabilities().max_batch_rows, 2);
}

#[test]
fn sink_config_parses_identity() {
    let config = ClickHouseSinkConfig::from_options(&sink_options()).expect("parses");
    assert_eq!(config.table, "events_out");
    assert_eq!(config.pipeline, "ch_test");

    let mut bad = sink_options();
    bad.insert("table".to_string(), json!("information_schema.tables"));
    let error = ClickHouseSinkConfig::from_options(&bad).expect_err("identifier");
    assert!(error.to_string().contains("identifier"), "{error}");

    let mut missing = sink_options();
    missing.remove("pipeline");
    let error = ClickHouseSinkConfig::from_options(&missing).expect_err("pipeline required");
    assert!(error.to_string().contains("pipeline"), "{error}");
}

#[test]
fn dedup_tokens_are_stable_and_distinct_per_epoch() {
    let first = dedup_token("orders", "totals", 1);
    let replay = dedup_token("orders", "totals", 1);
    let next = dedup_token("orders", "totals", 2);
    let other_output = dedup_token("orders", "archive", 1);

    assert_eq!(first, replay, "stable for one (pipeline, output, epoch)");
    assert_ne!(first, next, "distinct per epoch");
    assert_ne!(first, other_output, "distinct per output");
    assert!(first.starts_with("calc-flow-"), "{first}");
    assert!(
        !first.contains(':') && !first.contains('/'),
        "the token is safe for `ClickHouse` headers: {first}"
    );
}

#[tokio::test]
async fn pre_commit_is_side_effect_free_and_carries_the_stable_block() {
    use calc_flow::TransactionalStreamSink as _;

    let mut sink = ClickHouseSink::new(
        ClickHouseSinkConfig::from_options(&sink_options()).expect("configuration parses"),
    )
    .expect("sink builds");
    sink.begin_epoch(calc_flow::Epoch::INITIAL)
        .await
        .expect("epoch begins");
    let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int64, false),
        arrow::datatypes::Field::new("label", arrow::datatypes::DataType::Utf8, false),
    ]));
    let record = arrow::record_batch::RecordBatch::try_new(
        schema,
        vec![
            std::sync::Arc::new(arrow::array::Int64Array::from(vec![1, 2])),
            std::sync::Arc::new(arrow::array::StringArray::from(vec!["a", "b"])),
        ],
    )
    .expect("record batch");
    let batch = calc_flow::Batch::table(
        vec![record],
        calc_flow::BatchMetadata::new("test", 1, BTreeMap::new()).expect("metadata"),
    )
    .expect("batch");
    sink.write(&batch).await.expect("batch stages");

    // A direct sink has no endpoint. Pre-commit must still succeed because it
    // only freezes durable evidence and performs no network operation.
    let evidence = sink
        .pre_commit(calc_flow::Epoch::INITIAL)
        .await
        .expect("pre-commit is local");
    assert_eq!(evidence["rows"], json!(2));
    assert_eq!(
        evidence["token"],
        json!(dedup_token(
            "ch_test",
            "out",
            calc_flow::Epoch::INITIAL.as_u64()
        ))
    );
    assert_eq!(evidence["segment_id"], json!("insert-block"));
    let segments = sink
        .pre_commit_segments(calc_flow::Epoch::INITIAL)
        .await
        .expect("insert block becomes a state segment");
    assert_eq!(
        segments["insert-block"],
        b"{\"id\":1,\"label\":\"a\"}\n{\"id\":2,\"label\":\"b\"}"
    );

    let error = sink
        .commit(calc_flow::Epoch::INITIAL, &evidence)
        .await
        .expect_err("the side effect starts only at commit");
    assert!(error.to_string().contains("trusted factory"), "{error}");
}

#[test]
fn descriptor_exposes_retry_deduplication_without_exactly_once() {
    let mut registry = calc_flow::ConnectorRegistry::new();
    register_clickhouse_connectors(&mut registry).expect("registers");
    let identity = calc_flow::ConnectorIdentity::new(
        "calc-flow-connectors",
        "clickhouse",
        calc_flow_connectors::clickhouse::IDENTITY_VERSION,
    )
    .expect("identity");
    let sink = registry.snapshot().resolve_sink(&identity).expect("sink");

    assert_eq!(
        sink.descriptor().capabilities.transaction,
        calc_flow::TransactionSupport::None,
    );
    let mut retry_options = sink_options();
    retry_options.insert("retry_deduplicated".into(), json!(true));
    let retry_capabilities = sink
        .capabilities(&retry_options)
        .expect("retry capability validates");
    assert_eq!(
        retry_capabilities.transaction,
        calc_flow::TransactionSupport::RetryDeduplicated,
    );
    let participant = calc_flow::DeliveryParticipant {
        path: "sinks[0]".into(),
        role: calc_flow::ParticipantRole::Sink,
        capabilities: retry_capabilities,
    };
    assert!(
        calc_flow::validate_delivery_guarantee(
            calc_flow::DeliveryGuarantee::ExactlyOnce,
            &[participant],
        )
        .is_err()
    );
}

#[tokio::test]
async fn default_factory_constructs_the_declared_ordinary_sink() {
    use calc_flow::ConnectorSinkFactory as _;

    let factory = calc_flow_connectors::clickhouse::ClickHouseSinkFactory::new();
    factory
        .open(&sink_options(), &PassUrl)
        .await
        .expect("default at-least-once mode constructs an ordinary sink");
}

#[test]
fn url_only_from_secrets() {
    struct OneUrl;
    impl calc_flow::SecretResolver for OneUrl {
        fn resolve(
            &self,
            reference: &calc_flow::SecretReference,
        ) -> calc_flow::Result<calc_flow::SecretHandle> {
            if reference.key == "CH_URL" {
                Ok(calc_flow::SecretHandle::from_bytes(
                    b"http://user:pass@localhost:8123",
                ))
            } else {
                Err(calc_flow::CalcFlowError::NotFound {
                    resource: "secret".into(),
                    key: reference.key.clone(),
                })
            }
        }
    }

    let url = calc_flow_connectors::clickhouse::resolve_clickhouse_url(&OneUrl, "CH_URL")
        .expect("resolves");
    assert!(url.starts_with("http://"), "{url}");

    let error = calc_flow_connectors::clickhouse::resolve_clickhouse_url(&OneUrl, "WRONG")
        .expect_err("missing key");
    assert!(
        error.to_string().contains("could not be resolved"),
        "{error}"
    );
    assert!(!error.to_string().contains("pass"), "URL never in error");
}

#[test]
#[ignore = "broker-backed; set CALC_FLOW_CONNECTOR_CONTAINERS=1 with a `ClickHouse` service"]
#[allow(
    clippy::too_many_lines,
    reason = "one gated end-to-end flow exercising the full source and sink matrix"
)]
fn snapshot_reads_and_dedup_sink_commits() {
    use calc_flow::ConnectorSinkFactory as _;

    if !containers_enabled() {
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    rt.block_on(async {
        // Create tables and seed source data via the HTTP interface.
        let client = reqwest::Client::new();
        client
            .post(query_url())
            .body("DROP TABLE IF EXISTS events")
            .send()
            .await
            .expect("drops events")
            .error_for_status()
            .expect("drop ok");
        client
            .post(query_url())
            .body("DROP TABLE IF EXISTS events_out")
            .send()
            .await
            .expect("drops output")
            .error_for_status()
            .expect("drop ok");
        client
            .post(query_url())
            .body(
                "CREATE TABLE events (id UInt64, amount Int64, label String, \
                 updated_at DateTime) ENGINE = MergeTree ORDER BY (updated_at, id)",
            )
            .send()
            .await
            .expect("creates events")
            .error_for_status()
            .expect("create ok");
        client
            .post(query_url())
            .body(
                "CREATE TABLE events_out (id UInt64, amount Int64, label String, \
                 updated_at DateTime) ENGINE = MergeTree ORDER BY (updated_at, id)",
            )
            .send()
            .await
            .expect("creates output")
            .error_for_status()
            .expect("create ok");
        client
            .post(query_url())
            .body(
                "INSERT INTO events (id, amount, label, updated_at) VALUES \
                 (1, 10, 'a', '2026-01-01 00:00:01'), \
                 (2, 20, 'b', '2026-01-01 00:00:02'), \
                 (3, 30, 'c', '2026-01-01 00:00:03')",
            )
            .send()
            .await
            .expect("seeds events")
            .error_for_status()
            .expect("seed ok");

        // Snapshot source reads all rows.
        let config =
            ClickHouseSourceConfig::from_options(&source_options()).expect("source parses");
        let mut source =
            calc_flow_connectors::clickhouse::ClickHouseSource::new(config).expect("builds");
        source
            .open_with_secrets(None, &PassUrl)
            .await
            .expect("opens");
        let first = source
            .next_with_secrets(&PassUrl)
            .await
            .expect("reads first page")
            .expect("first page exists");
        let calc_flow::SourceEvent::Data { batch, .. } = first else {
            panic!("snapshot starts with data")
        };
        assert_eq!(batch.num_rows(), 2, "configured page bound is enforced");
        let mut total_rows = batch.num_rows();

        // Both rows are outside the composite upper bound captured by open:
        // one shares its cursor with the old maximum but has a higher unique
        // tie-breaker, and the other has a later cursor.
        client
            .post(query_url())
            .body(
                "INSERT INTO events (id, amount, label, updated_at) VALUES \
                 (4, 40, 'same-cursor-late', '2026-01-01 00:00:03'), \
                 (5, 50, 'later-cursor', '2026-01-01 00:00:04')",
            )
            .send()
            .await
            .expect("writes concurrent rows")
            .error_for_status()
            .expect("concurrent insert ok");
        for _ in 0..10 {
            match source.next_with_secrets(&PassUrl).await.expect("reads") {
                Some(calc_flow::SourceEvent::Data { batch, .. }) => {
                    total_rows += batch.num_rows();
                }
                Some(calc_flow::SourceEvent::Idle) | None => break,
                Some(calc_flow::SourceEvent::Watermark(_)) => {}
            }
        }
        assert_eq!(total_rows, 3, "snapshot reads every seeded row");

        // The exact factory-resolved sink writes and commits the insert block.
        let factory = calc_flow_connectors::clickhouse::ClickHouseSinkFactory::new();
        let mut sink = factory
            .open_transactional(&sink_options(), &PassUrl)
            .await
            .expect("factory opens")
            .expect("clickhouse exposes the checkpoint-aware sink");
        sink.open().await.expect("opens");
        sink.begin_epoch(calc_flow::Epoch::INITIAL)
            .await
            .expect("begins");

        let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::UInt64, false),
            arrow::datatypes::Field::new("amount", arrow::datatypes::DataType::Int64, false),
            arrow::datatypes::Field::new("label", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("updated_at", arrow::datatypes::DataType::Utf8, false),
        ]));
        let record = arrow::record_batch::RecordBatch::try_new(
            schema,
            vec![
                std::sync::Arc::new(arrow::array::UInt64Array::from(vec![100, 200])),
                std::sync::Arc::new(arrow::array::Int64Array::from(vec![5, 6])),
                std::sync::Arc::new(arrow::array::StringArray::from(vec!["x", "y"])),
                std::sync::Arc::new(arrow::array::StringArray::from(vec![
                    "2026-02-01 00:00:00",
                    "2026-02-01 00:00:01",
                ])),
            ],
        )
        .expect("record batch");
        let batch = calc_flow::Batch::table(
            vec![record],
            calc_flow::BatchMetadata::new("test", 1, BTreeMap::new()).unwrap(),
        )
        .unwrap();
        sink.write(&batch).await.expect("stages");
        let evidence = sink
            .pre_commit(calc_flow::Epoch::INITIAL)
            .await
            .expect("freezes insert block");
        let segments = sink
            .pre_commit_segments(calc_flow::Epoch::INITIAL)
            .await
            .expect("insert block becomes a state segment");
        assert_eq!(
            segments["insert-block"]
                .split(|byte| *byte == b'\n')
                .count(),
            2,
            "the exact two-row block is durable before commit"
        );
        sink.commit(calc_flow::Epoch::INITIAL, &evidence)
            .await
            .expect("commits insert block");

        // Verify the rows landed.
        let count_text: String = client
            .post(query_url())
            .body("SELECT COUNT(*) FROM events_out FORMAT TabSeparated")
            .send()
            .await
            .expect("counts")
            .text()
            .await
            .expect("body");
        let count: i64 = count_text.trim().parse().expect("numeric count");
        assert_eq!(count, 2, "dedup-token insert landed both rows");

        sink.close().await.expect("closes");
    });
}

async fn execute_ch(client: &reqwest::Client, sql: &str) {
    client
        .post(query_url())
        .body(sql.to_string())
        .send()
        .await
        .expect("ClickHouse request")
        .error_for_status()
        .expect(sql);
}

fn arrow_options(table: &str) -> BTreeMap<String, Value> {
    let mut options = source_options();
    options.insert("table".into(), json!(table));
    options.insert("read_format".into(), json!("arrow_stream"));
    options.insert(
        "columns".into(),
        json!([
            {"name": "updated_at", "data_type": "int64", "nullable": false},
            {"name": "id", "data_type": "uint64", "nullable": false},
            {"name": "amount", "data_type": "int32", "nullable": true},
            {"name": "observed", "data_type": "timestamp[us, UTC]", "nullable": false}
        ]),
    );
    options
}

async fn next_arrow_page(
    source: &mut dyn calc_flow::StreamSource,
) -> (calc_flow::Batch, calc_flow::Cursor) {
    let Some(calc_flow::SourceEvent::Data { batch, cursor }) = source.next().await.unwrap() else {
        panic!("expected a data page");
    };
    (batch, cursor)
}

fn assert_live_arrow_batch(batch: &calc_flow::Batch) {
    let record = &batch.table_payload().unwrap().batches()[0];
    let values = record
        .column(2)
        .as_any()
        .downcast_ref::<arrow::array::Int32Array>()
        .unwrap();
    assert_eq!(values.iter().collect::<Vec<_>>(), [None, Some(-5)]);
    let timestamps = record
        .column(3)
        .as_any()
        .downcast_ref::<arrow::array::TimestampMicrosecondArray>()
        .unwrap();
    assert_eq!(timestamps.timezone(), Some("UTC"));
    assert_eq!(timestamps.value(0), 1_767_225_600_123_456);
}

#[tokio::test]
#[ignore = "requires a local ClickHouse service"]
async fn arrow_snapshot_preserves_schema_nulls_timestamps_and_recovery() {
    use calc_flow::ConnectorSourceFactory as _;
    use calc_flow_connectors::clickhouse::ClickHouseSourceFactory;

    if !containers_enabled() {
        return;
    }
    let client = reqwest::Client::new();
    execute_ch(&client, "DROP TABLE IF EXISTS ch_arrow_source_test").await;
    execute_ch(
        &client,
        "CREATE TABLE ch_arrow_source_test (updated_at Int64, id UInt64, amount Nullable(Int32), \
         observed DateTime64(6, 'UTC')) ENGINE=Memory",
    )
    .await;
    execute_ch(
        &client,
        "INSERT INTO ch_arrow_source_test VALUES \
        (-2, 3, NULL, '2026-01-01 00:00:00.123456'), \
        (-2, 5, -5, '2026-01-01 00:00:00.500000'), \
        (3, 2, 7, '2026-01-01 00:00:00.750000')",
    )
    .await;

    let options = arrow_options("ch_arrow_source_test");
    let factory = ClickHouseSourceFactory::new();
    let mut source = factory.open(&options, &PassUrl).await.unwrap();
    source.open(None).await.unwrap();
    let (batch, cursor) = next_arrow_page(source.as_mut()).await;
    assert_live_arrow_batch(&batch);
    assert_eq!(cursor.payload()["cursor"], "-2");
    assert_eq!(cursor.payload()["tie_breaker"], "5");
    assert_eq!(cursor.payload()["upper_cursor"], "3");

    execute_ch(
        &client,
        "INSERT INTO ch_arrow_source_test VALUES (5, 7, 9, '2026-01-01 00:00:01.000000')",
    )
    .await;
    let mut restored = factory.open(&options, &PassUrl).await.unwrap();
    restored.open(Some(cursor)).await.unwrap();
    let (batch, cursor) = next_arrow_page(restored.as_mut()).await;
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(cursor.payload()["tie_breaker"], "2");
    assert_eq!(cursor.order(), 2_u64.to_be_bytes());
    assert!(restored.next().await.unwrap().is_none());
    execute_ch(&client, "DROP TABLE ch_arrow_source_test").await;
}

#[tokio::test]
#[ignore = "requires a local ClickHouse service"]
async fn arrow_snapshot_enforces_response_bounds_and_rejects_mismatched_schema() {
    use calc_flow_connectors::clickhouse::ClickHouseSource;

    if !containers_enabled() {
        return;
    }
    let client = reqwest::Client::new();
    execute_ch(&client, "DROP TABLE IF EXISTS ch_arrow_invalid_test").await;
    execute_ch(
        &client,
        "CREATE TABLE ch_arrow_invalid_test (updated_at Int64, id UInt64, amount Decimal(18, 3), \
         label String) ENGINE=Memory",
    )
    .await;
    execute_ch(
        &client,
        "INSERT INTO ch_arrow_invalid_test SELECT 1, 1, toDecimal64('0.125', 3), repeat('x', 4096)",
    )
    .await;
    let mut options = arrow_options("ch_arrow_invalid_test");
    options.insert(
        "columns".into(),
        json!([
            {"name": "updated_at", "data_type": "int64", "nullable": false},
            {"name": "id", "data_type": "uint64", "nullable": false},
            {"name": "amount", "data_type": "float64", "nullable": false},
            {"name": "label", "data_type": "string", "nullable": false}
        ]),
    );
    let mut source = ClickHouseSource::from_options(&options).unwrap();
    source.open_with_secrets(None, &PassUrl).await.unwrap();
    let error = source.next_with_secrets(&PassUrl).await.err().unwrap();
    assert!(
        error.to_string().contains("exact declared Arrow schema"),
        "{error}"
    );

    let mut bounded_options = options.clone();
    bounded_options.insert("max_batch_bytes".into(), json!(2048));
    let mut bounded = ClickHouseSource::from_options(&bounded_options).unwrap();
    bounded.open_with_secrets(None, &PassUrl).await.unwrap();
    let error = bounded.next_with_secrets(&PassUrl).await.err().unwrap();
    assert!(error.to_string().contains("max_batch_bytes"), "{error}");

    execute_ch(&client, "TRUNCATE TABLE ch_arrow_invalid_test").await;
    let mut empty = ClickHouseSource::from_options(&options).unwrap();
    let error = empty.open_with_secrets(None, &PassUrl).await.unwrap_err();
    assert!(
        error.to_string().contains("exact declared Arrow schema"),
        "{error}"
    );
    execute_ch(&client, "DROP TABLE ch_arrow_invalid_test").await;
}

async fn read_declared_decimals(options: &BTreeMap<String, Value>) -> Vec<Option<i128>> {
    use arrow::array::Decimal128Array;
    use arrow::datatypes::DataType;
    use calc_flow::ConnectorSourceFactory as _;
    use calc_flow_connectors::clickhouse::ClickHouseSourceFactory;

    let mut source = ClickHouseSourceFactory::new()
        .open(options, &PassUrl)
        .await
        .unwrap();
    source.open(None).await.unwrap();
    let mut values = Vec::new();
    while let Some(event) = source.next().await.unwrap() {
        let calc_flow::SourceEvent::Data { batch, .. } = event else {
            panic!("a finite decimal snapshot emitted a control record");
        };
        for record in batch.table_payload().unwrap().batches() {
            let column = record.column_by_name("amount").unwrap();
            assert_eq!(column.data_type(), &DataType::Decimal128(38, 6));
            values.extend(
                column
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .unwrap()
                    .iter(),
            );
        }
    }
    source.close().await.unwrap();
    values
}

#[tokio::test]
#[ignore = "requires a local ClickHouse service"]
async fn snapshot_preserves_exact_nullable_decimal_in_both_formats() {
    if !containers_enabled() {
        return;
    }
    let client = reqwest::Client::new();
    execute_ch(&client, "DROP TABLE IF EXISTS ch_decimal_exact_test").await;
    execute_ch(
        &client,
        "CREATE TABLE ch_decimal_exact_test (updated_at Int64, id UInt64,         amount Nullable(Decimal(38, 6))) ENGINE=Memory",
    )
    .await;
    execute_ch(
        &client,
        "INSERT INTO ch_decimal_exact_test VALUES         (1,1,'9007199254740993.123456'), (1,2,NULL), (2,3,'-0.000001')",
    )
    .await;

    let mut options = arrow_options("ch_decimal_exact_test");
    options.insert(
        "columns".into(),
        json!([
            {"name": "updated_at", "data_type": "int64", "nullable": false},
            {"name": "id", "data_type": "uint64", "nullable": false},
            {"name": "amount", "data_type": "decimal128(38, 6)", "nullable": true}
        ]),
    );
    for format in ["json_each_row", "arrow_stream"] {
        options.insert("read_format".into(), json!(format));
        assert_eq!(
            read_declared_decimals(&options).await,
            [Some(9_007_199_254_740_993_123_456), None, Some(-1)],
            "{format}",
        );
    }
    options.insert("read_format".into(), json!("json_each_row"));
    options.get_mut("columns").unwrap()[2]["data_type"] = json!("decimal128(38, 5)");
    let mut source =
        calc_flow_connectors::clickhouse::ClickHouseSource::from_options(&options).unwrap();
    source.open_with_secrets(None, &PassUrl).await.unwrap();
    let error = source.next_with_secrets(&PassUrl).await.err().unwrap();
    assert!(error.to_string().contains("not an exact quoted decimal"));
    execute_ch(&client, "DROP TABLE ch_decimal_exact_test").await;
}

#[tokio::test]
#[ignore = "requires a local ClickHouse service"]
async fn json_snapshot_pins_an_exact_decimal_cursor_upper_bound() {
    if !containers_enabled() {
        return;
    }
    let client = reqwest::Client::new();
    execute_ch(&client, "DROP TABLE IF EXISTS ch_decimal_cursor_test").await;
    execute_ch(
        &client,
        "CREATE TABLE ch_decimal_cursor_test (tie_breaker Decimal(38, 6), cursor UInt64) ENGINE=Memory",
    )
    .await;
    execute_ch(
        &client,
        "INSERT INTO ch_decimal_cursor_test VALUES ('9007199254740993.000001',1)",
    )
    .await;

    let mut options = arrow_options("ch_decimal_cursor_test");
    options.insert("read_format".into(), json!("json_each_row"));
    options.insert("cursor_column".into(), json!("tie_breaker"));
    options.insert("tie_breaker_column".into(), json!("cursor"));
    options.insert(
        "columns".into(),
        json!([
            {"name": "tie_breaker", "data_type": "decimal128(38, 6)", "nullable": false},
            {"name": "cursor", "data_type": "uint64", "nullable": false}
        ]),
    );
    let mut source =
        calc_flow_connectors::clickhouse::ClickHouseSource::from_options(&options).unwrap();
    source.open_with_secrets(None, &PassUrl).await.unwrap();
    execute_ch(
        &client,
        "INSERT INTO ch_decimal_cursor_test VALUES ('9007199254740993.000002',2)",
    )
    .await;
    let event = source.next_with_secrets(&PassUrl).await.unwrap();
    let later = source.next_with_secrets(&PassUrl).await.unwrap();
    execute_ch(&client, "DROP TABLE ch_decimal_cursor_test").await;
    assert!(later.is_none(), "post-open append escaped the frozen bound");
    let Some(calc_flow::SourceEvent::Data { batch, cursor }) = event else {
        panic!("the captured decimal row is missing");
    };
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(cursor.payload()["upper_cursor"], "9007199254740993.000001");
    assert_eq!(cursor.payload()["cursor"], "9007199254740993.000001");
}
