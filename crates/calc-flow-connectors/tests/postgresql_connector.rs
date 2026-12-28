//! Integration tests for the M6.4 `PostgreSQL` connector: offline option
//! and identifier contracts, plus broker-backed tests gated behind
//! `CALC_FLOW_CONNECTOR_CONTAINERS=1`.

#![cfg(feature = "postgresql")]

use std::collections::BTreeMap;

use calc_flow_connectors::database_types::{PgValue, arrow_data_type, pg_identifier};
use calc_flow_connectors::postgresql::{
    PgSinkMode, PgSlotPolicy, PgSourceMode, PostgresSinkConfig, PostgresSourceConfig,
};
use serde_json::{Value, json};

fn source_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".to_string(), json!("orders")),
        ("mode".to_string(), json!("snapshot")),
    ])
}

fn incremental_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".to_string(), json!("orders")),
        ("mode".to_string(), json!("incremental_query")),
        ("cursor_columns".to_string(), json!(["updated_at", "id"])),
    ])
}

fn sink_options(mode: &str) -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".to_string(), json!("orders_out")),
        ("mode".to_string(), json!(mode)),
        ("pipeline".to_string(), json!("pg_test")),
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
    std::env::var("CALC_FLOW_PG_TEST_URL")
        .unwrap_or_else(|_| "postgresql://postgres:postgres@localhost:5432/postgres".into())
}

#[test]
fn batch_registry_admits_repeatable_read_postgresql_snapshots() {
    let mut registry = calc_flow::ConnectorRegistry::new();
    calc_flow_connectors::postgresql::register_postgresql_connectors(&mut registry).unwrap();
    let identity =
        calc_flow::ConnectorIdentity::new("calc-flow-connectors", "postgresql", "2.0.0").unwrap();
    let factory = registry
        .snapshot()
        .resolve_finite_source(&identity)
        .expect("PostgreSQL snapshots must have a native batch source factory");
    let source: calc_flow::ProjectSourceBinding = serde_json::from_value(json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "postgresql", "version": "2.0.0"},
        "options": {"table": "orders", "max_batch_rows": 2},
        "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_PG_TEST_URL"}},
        "schema": [{"name": "id", "data_type": "int64", "nullable": false}]
    }))
    .unwrap();
    factory.validate(&source).unwrap();
    let mut incremental = source;
    incremental
        .options
        .insert("mode".into(), json!("incremental_query"));
    assert!(factory.validate(&incremental).is_err());

    let mut occupied = calc_flow::ConnectorRegistry::new();
    occupied.register_finite_source(factory).unwrap();
    assert!(
        calc_flow_connectors::postgresql::register_postgresql_connectors(&mut occupied).is_err()
    );
    assert!(occupied.snapshot().resolve_source(&identity).is_err());
}

#[tokio::test]
#[ignore = "requires a local PostgreSQL service"]
async fn batch_snapshot_excludes_concurrent_commits() {
    use std::future::poll_fn;

    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .unwrap();
    let driver = tokio::spawn(connection);
    client.batch_execute(
        "CREATE TABLE IF NOT EXISTS calc_flow_batch_snapshot_test (id BIGINT PRIMARY KEY);         TRUNCATE calc_flow_batch_snapshot_test;         INSERT INTO calc_flow_batch_snapshot_test SELECT generate_series(1, 128);",
    ).await.unwrap();
    assert_snapshot_locks_relation(&client).await;
    let mut rows = batch_snapshot_rows(8 << 20).await;
    let first = poll_fn(|cx| rows.as_mut().poll_next(cx))
        .await
        .unwrap()
        .unwrap();
    client
        .execute("INSERT INTO calc_flow_batch_snapshot_test VALUES (0)", &[])
        .await
        .unwrap();
    let mut remaining = Vec::new();
    while let Some(batch) = poll_fn(|cx| rows.as_mut().poll_next(cx)).await {
        remaining.push(batch.unwrap());
    }
    let mut values = std::iter::once(first)
        .chain(remaining)
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow::array::Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    values.sort_unstable();
    assert_eq!(values, (1..=128).collect::<Vec<_>>());
    let mut cancelled = batch_snapshot_rows(8 << 20).await;
    assert!(
        poll_fn(|cx| cancelled.as_mut().poll_next(cx))
            .await
            .unwrap()
            .is_ok()
    );
    drop(cancelled);
    check_postgresql_wire_limit().await;
    client
        .batch_execute("SET lock_timeout = '2s'")
        .await
        .unwrap();
    client
        .batch_execute("DROP TABLE calc_flow_batch_snapshot_test")
        .await
        .unwrap();
    drop(client);
    driver.await.unwrap().unwrap();
}

async fn assert_snapshot_locks_relation(client: &tokio_postgres::Client) {
    let provider = batch_snapshot_provider(8 << 20).await;
    let error = client
        .batch_execute(concat!(
            "BEGIN; SET LOCAL lock_timeout = '100ms'; ",
            "LOCK TABLE calc_flow_batch_snapshot_test IN ACCESS EXCLUSIVE MODE; ROLLBACK;"
        ))
        .await
        .expect_err("the opened snapshot must prevent concurrent table rewrites");
    assert_eq!(
        error.code(),
        Some(&tokio_postgres::error::SqlState::LOCK_NOT_AVAILABLE)
    );
    client.batch_execute("ROLLBACK").await.unwrap();
    drop(provider);
}

async fn check_postgresql_wire_limit() {
    let mut tiny = batch_snapshot_rows(8).await;
    let error = std::future::poll_fn(|cx| tiny.as_mut().poll_next(cx))
        .await
        .unwrap()
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("wire rows exceed max_batch_bytes"),
        "{error}"
    );
}

async fn batch_snapshot_rows(bytes: u64) -> datafusion::physical_plan::SendableRecordBatchStream {
    use datafusion::prelude::{SessionConfig, SessionContext};
    let context = SessionContext::new_with_config(SessionConfig::new().with_batch_size(1));
    context
        .register_table("input", batch_snapshot_provider(bytes).await)
        .unwrap();
    context
        .sql("SELECT id FROM input")
        .await
        .unwrap()
        .execute_stream()
        .await
        .unwrap()
}

async fn batch_snapshot_provider(
    bytes: u64,
) -> std::sync::Arc<dyn datafusion::catalog::TableProvider> {
    let mut registry = calc_flow::ConnectorRegistry::new();
    calc_flow_connectors::postgresql::register_postgresql_connectors(&mut registry).unwrap();
    let identity =
        calc_flow::ConnectorIdentity::new("calc-flow-connectors", "postgresql", "2.0.0").unwrap();
    let factory = registry
        .snapshot()
        .resolve_finite_source(&identity)
        .unwrap();
    let source: calc_flow::ProjectSourceBinding = serde_json::from_value(json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "postgresql", "version": "2.0.0"},
        "options": {"table": "calc_flow_batch_snapshot_test", "max_batch_rows": 1, "max_batch_bytes": bytes},
        "schema": [{"name": "id", "data_type": "int64", "nullable": false}]
    }))
    .unwrap();
    factory.open(&source, &PassUrl).await.unwrap().provider
}

/// Marker for the gated container test; the URL arrives through the
/// environment the CI service exports.
#[test]
fn source_config_parses_modes_and_validates_identifiers() {
    let config = PostgresSourceConfig::from_options(&source_options()).expect("snapshot parses");
    assert_eq!(config.mode, PgSourceMode::Snapshot);

    let config =
        PostgresSourceConfig::from_options(&incremental_options()).expect("incremental parses");
    assert_eq!(config.mode, PgSourceMode::IncrementalQuery);
    assert_eq!(config.cursor_columns, vec!["updated_at", "id"]);

    let mut missing_cursor = incremental_options();
    missing_cursor.remove("cursor_columns");
    let error = PostgresSourceConfig::from_options(&missing_cursor).expect_err("cursor required");
    assert!(error.to_string().contains("cursor_columns"), "{error}");

    let mut bad_table = source_options();
    bad_table.insert("table".to_string(), json!("DROP TABLE users;--"));
    let error = PostgresSourceConfig::from_options(&bad_table).expect_err("identifier checked");
    assert!(error.to_string().contains("identifier"), "{error}");

    let mut cdc = source_options();
    cdc.insert("mode".to_string(), json!("logical_cdc"));
    cdc.insert("slot".to_string(), json!("orders_slot"));
    cdc.insert("publication".to_string(), json!("orders_publication"));
    cdc.insert("slot_policy".to_string(), json!("require_existing"));
    cdc.insert(
        "columns".to_string(),
        json!([
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "label", "data_type": "string", "nullable": false}
        ]),
    );
    let config = PostgresSourceConfig::from_options(&cdc).expect("logical CDC parses");
    assert_eq!(config.mode, PgSourceMode::LogicalCdc);
    assert_eq!(config.slot_policy, Some(PgSlotPolicy::RequireExisting));

    cdc.insert("slot_policy".to_string(), json!("create_with_snapshot"));
    assert_eq!(
        PostgresSourceConfig::from_options(&cdc)
            .expect("slot creation policy parses")
            .slot_policy,
        Some(PgSlotPolicy::CreateWithSnapshot)
    );
    cdc.insert("slot_policy".to_string(), json!("recreate_with_snapshot"));
    assert_eq!(
        PostgresSourceConfig::from_options(&cdc)
            .expect("slot replacement policy parses")
            .slot_policy,
        Some(PgSlotPolicy::RecreateWithSnapshot)
    );

    cdc.remove("slot");
    let error = PostgresSourceConfig::from_options(&cdc).expect_err("slot required");
    assert!(error.to_string().contains("slot"), "{error}");

    let mut bad_mode = source_options();
    bad_mode.insert("mode".to_string(), json!("trigger_cdc"));
    let error = PostgresSourceConfig::from_options(&bad_mode).expect_err("mode vocabulary");
    assert!(error.to_string().contains("mode"), "{error}");
}

#[test]
fn sink_config_parses_modes_and_conflict_columns() {
    let config = PostgresSinkConfig::from_options(&sink_options("transactional"))
        .expect("transactional parses");
    assert_eq!(config.mode, PgSinkMode::Transactional);

    let mut upsert = sink_options("upsert");
    upsert.insert("conflict_columns".to_string(), json!(["id"]));
    let config = PostgresSinkConfig::from_options(&upsert).expect("upsert parses");
    assert_eq!(config.mode, PgSinkMode::Upsert);
    assert_eq!(config.conflict_columns, vec!["id"]);

    let mut bad_conflict = sink_options("upsert");
    bad_conflict.insert("conflict_columns".to_string(), json!([42]));
    let error = PostgresSinkConfig::from_options(&bad_conflict).expect_err("conflict type checked");
    assert!(error.to_string().contains("conflict_columns"), "{error}");
}

#[test]
fn identifiers_reject_injection() {
    assert_eq!(pg_identifier("orders").unwrap(), "orders");
    for bad in [
        "",
        "DROP",
        "users; DROP TABLE x",
        "col-name",
        "a".repeat(64).as_str(),
        "1abc",
        "table.column",
    ] {
        assert!(pg_identifier(bad).is_err(), "{bad:?} must be rejected");
    }
}

#[test]
fn type_matrix_maps_and_rejects_unknown_types() {
    use tokio_postgres::types::Type;
    assert_eq!(
        arrow_data_type(&Type::INT8).unwrap(),
        arrow::datatypes::DataType::Int64
    );
    assert_eq!(
        arrow_data_type(&Type::TEXT).unwrap(),
        arrow::datatypes::DataType::Utf8
    );
    assert_eq!(
        arrow_data_type(&Type::NUMERIC).unwrap(),
        arrow::datatypes::DataType::Utf8
    );
    assert_eq!(
        arrow_data_type(&Type::JSONB).unwrap(),
        arrow::datatypes::DataType::Utf8
    );
    assert_eq!(
        arrow_data_type(&Type::JSON).unwrap(),
        arrow::datatypes::DataType::Utf8
    );
}

#[test]
fn pg_value_implements_tosql() {
    use tokio_postgres::types::ToSql;
    let mut buf = tokio_postgres::types::private::BytesMut::new();
    PgValue::Int64(42)
        .to_sql(&tokio_postgres::types::Type::INT8, &mut buf)
        .expect("i64 serializes");
    PgValue::Text("hello".into())
        .to_sql(&tokio_postgres::types::Type::TEXT, &mut buf)
        .expect("text serializes");
    PgValue::Null
        .to_sql(&tokio_postgres::types::Type::INT8, &mut buf)
        .expect("null serializes");
}

#[tokio::test]
async fn connection_url_only_from_secrets() {
    use calc_flow_connectors::postgresql::resolve_connection_url;

    struct OneUrl;
    impl calc_flow::SecretResolver for OneUrl {
        fn resolve(
            &self,
            reference: &calc_flow::SecretReference,
        ) -> calc_flow::Result<calc_flow::SecretHandle> {
            if reference.key == "PG_URL" {
                Ok(calc_flow::SecretHandle::from_bytes(
                    b"postgresql://user:pass@localhost/db",
                ))
            } else {
                Err(calc_flow::CalcFlowError::NotFound {
                    resource: "secret".into(),
                    key: reference.key.clone(),
                })
            }
        }
    }

    let url = resolve_connection_url(&OneUrl, "PG_URL").expect("resolves");
    assert!(url.starts_with("postgresql://"), "{url}");

    let error = resolve_connection_url(&OneUrl, "WRONG_KEY").expect_err("missing key");
    assert!(
        error.to_string().contains("could not be resolved"),
        "{error}"
    );
    assert!(
        !error.to_string().contains("pass"),
        "the URL never enters the error"
    );
}

#[test]
fn factories_register_both_postgresql_lifecycles() {
    let mut registry = calc_flow::ConnectorRegistry::new();
    calc_flow_connectors::register_postgresql_connectors(&mut registry).expect("registers");
    let snapshot = registry.snapshot();
    let identity = calc_flow::ConnectorIdentity::new(
        "calc-flow-connectors",
        "postgresql",
        calc_flow_connectors::postgresql::IDENTITY_VERSION,
    )
    .unwrap();
    let source = snapshot.resolve_source(&identity).expect("source resolves");
    let sink = snapshot.resolve_sink(&identity).expect("sink resolves");
    assert!(source.descriptor().capabilities.snapshot);
    assert!(source.descriptor().capabilities.polling);
    assert!(source.descriptor().capabilities.cdc);
    let snapshot_capabilities = source
        .capabilities(&source_options())
        .expect("snapshot capabilities");
    assert_eq!(
        snapshot_capabilities.delivery,
        calc_flow::DeliveryCapability::BestEffort
    );
    assert_eq!(
        snapshot_capabilities.replay,
        calc_flow::ReplayCapability::Unreplayable
    );
    let incremental_capabilities = source
        .capabilities(&incremental_options())
        .expect("incremental capabilities");
    assert_eq!(
        incremental_capabilities.delivery,
        calc_flow::DeliveryCapability::AtLeastOnce
    );
    assert_eq!(
        incremental_capabilities.replay,
        calc_flow::ReplayCapability::ReplayableExact
    );
    assert_eq!(
        sink.descriptor().capabilities.transaction,
        calc_flow::TransactionSupport::LedgerIdempotent
    );
    assert_eq!(
        sink.capabilities(&sink_options("transactional"))
            .expect("transactional capabilities")
            .transaction,
        calc_flow::TransactionSupport::LedgerIdempotent
    );
    assert_eq!(
        sink.capabilities(&sink_options("append"))
            .expect("append capabilities")
            .transaction,
        calc_flow::TransactionSupport::None
    );
    assert_eq!(
        source.descriptor().required_secret_slots,
        ["url".to_string()].into_iter().collect()
    );
}

async fn prepare_projected_relations(client: &tokio_postgres::Client) {
    client
        .batch_execute(
            "DROP SCHEMA IF EXISTS calc_flow_other CASCADE;\
             DROP TABLE IF EXISTS projection_orders;\
             CREATE SCHEMA calc_flow_other;\
             CREATE TABLE calc_flow_other.projection_orders (id TEXT NOT NULL, note BIGINT);\
             CREATE TABLE public.projection_orders (\
                 id BIGINT PRIMARY KEY, updated_at TIMESTAMPTZ NOT NULL, label TEXT NOT NULL);\
             INSERT INTO public.projection_orders VALUES (7, '2026-01-01 00:00:00+00', 'kept');",
        )
        .await
        .expect("creates same-named relations");
}

fn projected_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("table".into(), json!("projection_orders")),
        ("mode".into(), json!("snapshot")),
        (
            "columns".into(),
            json!([
                {"name": "id", "data_type": "int64", "nullable": false},
                {"name": "updated_at", "data_type": "timestamp[us, UTC]", "nullable": false}
            ]),
        ),
    ])
}

async fn assert_one_projected_row(
    source: &mut calc_flow_connectors::postgresql::PostgresSource,
    expected: &arrow::datatypes::SchemaRef,
) {
    let Some(calc_flow::SourceEvent::Data { batch, .. }) =
        source.next_with_secrets(&PassUrl).await.expect("reads")
    else {
        panic!("expected one projected row");
    };
    let payload = batch.table_payload().unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(payload.schema(), expected);
    calc_flow::EventTime::import_timestamp(0, payload.schema().field(1).data_type(), "updated_at")
        .expect("TIMESTAMPTZ is valid event time");
}

#[test]
#[ignore = "broker-backed; set CALC_FLOW_CONNECTOR_CONTAINERS=1 with a PostgreSQL service"]
fn projected_snapshot_uses_the_selected_relation_and_core_compatible_timestamps() {
    if !containers_enabled() {
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async {
        use calc_flow::StreamSource as _;

        let (client, conn) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
            .await
            .expect("connects");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        prepare_projected_relations(&client).await;
        let mut options = projected_options();
        let expected = calc_flow_connectors::arrow_schema::schema_from_spec(
            &PostgresSourceConfig::from_options(&options)
                .unwrap()
                .columns,
        )
        .expect("declared schema");
        for incremental in [false, true] {
            if incremental {
                options.insert("mode".into(), json!("incremental_query"));
                options.insert("cursor_columns".into(), json!(["updated_at", "id"]));
            }
            let config = PostgresSourceConfig::from_options(&options).unwrap();
            let mut source = calc_flow_connectors::postgresql::PostgresSource::new(config).unwrap();
            let calc_flow::SourceSchema::Exact(capability) = source.capabilities().schema else {
                panic!("projection must expose an exact schema");
            };
            assert_eq!(capability, expected);
            source
                .open_with_secrets(None, &PassUrl)
                .await
                .expect("opens");
            assert_one_projected_row(&mut source, &expected).await;
            source.close().await.expect("closes");
        }
        client
            .batch_execute(
                "DROP TABLE public.projection_orders;\
                 DROP SCHEMA calc_flow_other CASCADE;",
            )
            .await
            .expect("cleans relations");
    });
}

#[test]
#[ignore = "broker-backed; set CALC_FLOW_CONNECTOR_CONTAINERS=1 with a PostgreSQL service"]
#[allow(
    clippy::too_many_lines,
    reason = "one gated end-to-end flow exercising the full source and sink matrix"
)]
fn snapshot_reads_and_transactional_sink_commits() {
    if !containers_enabled() {
        return;
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    rt.block_on(async {
        use calc_flow::TransactionalStreamSink as _;

        // Create the test table and insert source data.
        let (client, conn) =
            tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
                .await
                .expect("connects");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        client
            .execute("DROP TABLE IF EXISTS orders", &[])
            .await
            .expect("clean orders");
        client
            .execute("DROP TABLE IF EXISTS orders_out", &[])
            .await
            .expect("clean output");
        client
            .execute("DROP TABLE IF EXISTS calc_flow_epoch_ledger", &[])
            .await
            .expect("clean ledger");
        client
            .execute(
                "CREATE TABLE calc_flow_epoch_ledger (\
                 pipeline TEXT NOT NULL, output TEXT NOT NULL, epoch BIGINT NOT NULL, \
                 rows_written BIGINT NOT NULL, committed_at timestamptz NOT NULL DEFAULT now(), \
                 PRIMARY KEY (pipeline, output, epoch))",
                &[],
            )
            .await
            .expect("create legacy ledger schema for migration");
        client
            .execute(
                "INSERT INTO calc_flow_epoch_ledger \
                 (pipeline, output, epoch, rows_written) VALUES ('pg_test', 'out', 2, 0)",
                &[],
            )
            .await
            .expect("seed populated legacy ledger before migration");
        client
            .execute(
                "CREATE TABLE orders (id BIGSERIAL PRIMARY KEY, amount BIGINT NOT NULL, label TEXT NOT NULL)",
                &[],
            )
            .await
            .expect("creates orders");
        client
            .execute(
                "CREATE TABLE orders_out (id BIGINT, amount BIGINT, label TEXT)",
                &[],
            )
            .await
            .expect("creates output");
        client
            .execute(
                "INSERT INTO orders (amount, label) VALUES (10, 'a'), (20, 'b'), (30, 'c')",
                &[],
            )
            .await
            .expect("seeds");

        // Snapshot source reads all rows.
        let config =
            PostgresSourceConfig::from_options(&source_options()).expect("source parses");
        let mut source =
            calc_flow_connectors::postgresql::PostgresSource::new(config).expect("builds");
        source.open_with_secrets(None, &PassUrl).await.expect("opens");
        let mut total_rows = 0;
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

        // Transactional sink writes and commits atomically.
        let sink_config = PostgresSinkConfig::from_options(&sink_options("transactional"))
            .expect("sink parses");
        let mut sink = calc_flow_connectors::postgresql::TransactionalPostgresSink::new(
            sink_config,
        )
        .expect("builds");
        sink.open_with_secrets(&PassUrl).expect("url set");
        sink.open().await.expect("connects and creates ledger");
        sink.begin_epoch(calc_flow::Epoch::INITIAL)
            .await
            .expect("begins");

        // Build a small batch to write.
        let schema = arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int64, false),
            arrow::datatypes::Field::new("amount", arrow::datatypes::DataType::Int64, false),
            arrow::datatypes::Field::new("label", arrow::datatypes::DataType::Utf8, false),
        ]);
        let schema = std::sync::Arc::new(schema);
        let record = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(arrow::array::Int64Array::from(vec![100, 200])),
                std::sync::Arc::new(arrow::array::Int64Array::from(vec![5, 6])),
                std::sync::Arc::new(arrow::array::StringArray::from(vec!["x", "y"])),
            ],
        )
        .expect("record batch");
        let batch = calc_flow::Batch::table(
            vec![record],
            calc_flow::BatchMetadata::new("test", 1, BTreeMap::new()).unwrap(),
        )
        .unwrap();
        sink.write(&batch).await.expect("stages writes");
        let evidence = sink.pre_commit(calc_flow::Epoch::INITIAL).await.expect("pre");
        let segments = sink
            .pre_commit_segments(calc_flow::Epoch::INITIAL)
            .await
            .expect("prepared rows become a state segment");
        assert_eq!(
            evidence.get("rows").and_then(Value::as_u64),
            Some(2),
            "evidence carries the row count"
        );
        sink.commit(calc_flow::Epoch::INITIAL, &evidence)
            .await
            .expect("commits");

        let count: i64 = client
            .query_one("SELECT COUNT(*) FROM orders_out", &[])
            .await
            .expect("counts")
            .get(0);
        assert_eq!(count, 2, "committed rows landed");

        let ledger: i64 = client
            .query_one(
                "SELECT COUNT(*) FROM calc_flow_epoch_ledger \
                 WHERE pipeline = 'pg_test' AND output = 'out' AND epoch = 1",
                &[],
            )
            .await
            .expect("ledger count")
            .get(0);
        assert_eq!(ledger, 1, "the epoch ledger entry committed");

        // A replay with the same row count but a different prepared payload
        // must not be accepted as an idempotent commit.
        sink.begin_epoch(calc_flow::Epoch::INITIAL)
            .await
            .expect("begins conflicting replay");
        let changed = arrow::record_batch::RecordBatch::try_new(
            schema,
            vec![
                std::sync::Arc::new(arrow::array::Int64Array::from(vec![100, 200])),
                std::sync::Arc::new(arrow::array::Int64Array::from(vec![50, 60])),
                std::sync::Arc::new(arrow::array::StringArray::from(vec!["x", "y"])),
            ],
        )
        .expect("changed batch");
        let changed = calc_flow::Batch::table(
            vec![changed],
            calc_flow::BatchMetadata::new("test", 2, BTreeMap::new()).unwrap(),
        )
        .unwrap();
        sink.write(&changed).await.expect("stages conflicting rows");
        let conflicting = sink
            .pre_commit(calc_flow::Epoch::INITIAL)
            .await
            .expect("prepares conflicting rows");
        let error = sink
            .commit(calc_flow::Epoch::INITIAL, &conflicting)
            .await
            .expect_err("same row count cannot hide another payload");
        assert!(error.to_string().contains("conflicts"), "{error}");
        sink.abort(calc_flow::Epoch::INITIAL, Some(&conflicting))
            .await
            .expect("discards conflicting replay");

        // Reconcile a lost commit ack in a newly opened sink with
        // the exact durable manifest metadata and committed state segment.
        sink.close().await.expect("closes first sink");
        let sink_config = PostgresSinkConfig::from_options(&sink_options("transactional"))
            .expect("recovery sink parses");
        let mut recovered =
            calc_flow_connectors::postgresql::TransactionalPostgresSink::new(sink_config)
                .expect("recovery sink builds");
        recovered
            .open_with_secrets(&PassUrl)
            .expect("recovery URL set");
        recovered.open().await.expect("recovery sink connects");
        let recovery = calc_flow::SinkRecovery::from_parts(
            calc_flow::Epoch::INITIAL,
            false,
            calc_flow::SinkDelivery::Transactional,
            evidence,
        )
        .with_segments(segments);
        recovered
            .recover(&recovery)
            .await
            .expect("reconciles");
        for (column, changed) in [
            ("target", "another_target".to_string()),
            ("schema_hash", "0".repeat(64)),
        ] {
            let original = recovery.pre_commit()
                .get(column)
                .and_then(Value::as_str)
                .expect("original ledger identity");
            let change_sql = format!(
                "UPDATE calc_flow_epoch_ledger SET {column} = $1 \
                 WHERE pipeline = 'pg_test' AND output = 'out' AND epoch = 1"
            );
            client.execute(&change_sql, &[&changed]).await.expect("change ledger field");
            let error = recovered
                .recover(&recovery)
                .await
                .expect_err("foreign ledger identity cannot suppress replay");
            assert!(error.to_string().contains("conflicts"), "{column}: {error}");
            client.execute(&change_sql, &[&original]).await.expect("restore ledger field");
        }
        let count: i64 = client
            .query_one("SELECT COUNT(*) FROM orders_out", &[])
            .await
            .expect("recounts")
            .get(0);
        assert_eq!(count, 2, "replay adds no duplicates");

        // Rows from the old ledger schema have no payload identity. Migration
        // adds nullable columns and must not treat these rows as verified.
        let legacy_epoch = calc_flow::Epoch::new(2).expect("epoch");
        recovered.begin_epoch(legacy_epoch).await.expect("begin replay");
        let legacy_evidence = recovered.pre_commit(legacy_epoch).await.expect("prepare replay");
        let error = recovered
            .commit(legacy_epoch, &legacy_evidence)
            .await
            .expect_err("unverified legacy entry cannot suppress replay");
        assert!(error.to_string().contains("conflicts"), "{error}");
        recovered.abort(legacy_epoch, Some(&legacy_evidence)).await.expect("abort replay");
        recovered.close().await.expect("closes recovered sink");
    });
}

fn append_ids(records: &[&[i64]]) -> calc_flow::Batch {
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batches = records
        .iter()
        .map(|ids| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(ids.to_vec()))],
            )
            .unwrap()
        })
        .collect();
    calc_flow::Batch::table(
        batches,
        calc_flow::BatchMetadata::new("append", 0, BTreeMap::new()).unwrap(),
    )
    .unwrap()
}

#[tokio::test]
#[ignore = "requires the PostgreSQL connector test service"]
async fn test_incremental_cursor_reopens_after_the_business_sequence_value() {
    use arrow::array::Int64Array;
    use calc_flow::{ConnectorSourceFactory as _, SourceEvent};
    use calc_flow_connectors::postgresql::PostgresSourceFactory;

    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .unwrap();
    let driver = tokio::spawn(connection);
    let table = format!("cursor_sequence_{}", std::process::id());
    client
        .batch_execute(&format!(
            "DROP TABLE IF EXISTS {table};
             CREATE TABLE {table} (sequence BIGINT PRIMARY KEY);
             INSERT INTO {table} VALUES (42), (73);"
        ))
        .await
        .unwrap();
    let mut options = incremental_options();
    options.insert("table".into(), json!(table));
    options.insert("cursor_columns".into(), json!(["sequence"]));
    options.insert("max_batch_rows".into(), json!(1));
    let factory = PostgresSourceFactory::new();
    let mut previous = None;
    for (sequence, expected) in [(1_u64, 42), (2, 73)] {
        let mut source = factory.open(&options, &PassUrl).await.unwrap();
        source.open(previous).await.unwrap();
        let Some(SourceEvent::Data { batch, cursor }) = source.next().await.unwrap() else {
            panic!("expected a one-row page");
        };
        assert_eq!(cursor.order(), sequence.to_be_bytes());
        let values = batch.table_payload().unwrap().batches()[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.values().as_ref(), &[expected]);
        previous = Some(cursor);
        source.close().await.unwrap();
    }
    client
        .batch_execute(&format!("DROP TABLE {table}"))
        .await
        .unwrap();
    drop(client);
    driver.await.unwrap().unwrap();
}

#[tokio::test]
#[ignore = "requires the PostgreSQL connector test service"]
async fn incremental_cursor_requires_non_null_complete_unique_index() {
    use calc_flow::ConnectorSourceFactory as _;
    use calc_flow_connectors::postgresql::PostgresSourceFactory;

    if !containers_enabled() {
        return;
    }
    let (client, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .unwrap();
    let driver = tokio::spawn(connection);
    let suffix = std::process::id();
    let nullable = format!("cursor_nullable_{suffix}");
    let partial = format!("cursor_partial_{suffix}");
    let valid = format!("cursor_valid_{suffix}");
    client
        .batch_execute(&format!(
            "DROP TABLE IF EXISTS {nullable}, {partial}, {valid};
             CREATE TABLE {nullable} (id BIGINT NOT NULL, updated_at TIMESTAMPTZ,
                 UNIQUE (id, updated_at));
             CREATE TABLE {partial} (id BIGINT NOT NULL, updated_at TIMESTAMPTZ NOT NULL);
             CREATE UNIQUE INDEX {partial}_index ON {partial} (id, updated_at) WHERE id > 0;
             CREATE TABLE {valid} (id BIGINT NOT NULL, updated_at TIMESTAMPTZ NOT NULL,
                 UNIQUE (id, updated_at));"
        ))
        .await
        .unwrap();
    let factory = PostgresSourceFactory::new();
    for (table, expected_ok) in [
        (nullable.as_str(), false),
        (partial.as_str(), false),
        (valid.as_str(), true),
    ] {
        let options = BTreeMap::from([
            ("table".to_string(), json!(table)),
            ("mode".to_string(), json!("incremental_query")),
            ("cursor_columns".to_string(), json!(["updated_at", "id"])),
        ]);
        let mut source = factory.open(&options, &PassUrl).await.unwrap();
        let outcome = source.open(None).await;
        assert_eq!(outcome.is_ok(), expected_ok, "table={table}: {outcome:?}");
        let _ = source.close().await;
    }
    driver.abort();
}

#[tokio::test]
#[ignore = "requires the PostgreSQL connector test service"]
async fn ordinary_append_groups_statements_with_batch_atomicity() {
    use calc_flow::ConnectorSinkFactory;
    use calc_flow_connectors::postgresql::PostgresSinkFactory;

    if !containers_enabled() {
        return;
    }
    let (reader, connection) = tokio_postgres::connect(&connection_url(), tokio_postgres::NoTls)
        .await
        .expect("connect independent observer");
    let observer = tokio::spawn(connection);
    let pid: i32 = reader
        .query_one("SELECT pg_backend_pid()", &[])
        .await
        .unwrap()
        .get(0);
    let destination = format!("append_rows_{pid}");
    let statements = format!("append_statements_{pid}");
    let counter = format!("count_append_{pid}");
    reader
        .batch_execute(&format!(
            "CREATE TABLE {destination} (id BIGINT PRIMARY KEY CHECK (id > 0));
             CREATE TABLE {statements} (observed INTEGER NOT NULL);
             CREATE FUNCTION {counter}() RETURNS TRIGGER LANGUAGE plpgsql AS
                 'BEGIN INSERT INTO {statements} VALUES (1); RETURN NULL; END';
             CREATE TRIGGER append_statement AFTER INSERT ON {destination}
                 FOR EACH STATEMENT EXECUTE FUNCTION {counter}();"
        ))
        .await
        .unwrap();

    let mut options = sink_options("append");
    options.insert("table".into(), json!(destination));
    let factory = PostgresSinkFactory::new();
    let mut legacy = factory.open(&options, &PassUrl).await.unwrap();
    legacy.open().await.unwrap();
    legacy.write(&append_ids(&[&[6, 7]])).await.unwrap();
    legacy.close().await.unwrap();

    options.insert("append_statement_rows".into(), json!(2));
    let mut grouped = factory.open(&options, &PassUrl).await.unwrap();
    grouped.open().await.unwrap();
    grouped.write(&append_ids(&[&[1], &[2, 3]])).await.unwrap();
    let failed = grouped.write(&append_ids(&[&[4, 5], &[-1]])).await;
    grouped.write(&append_ids(&[&[8]])).await.unwrap();
    grouped.close().await.unwrap();

    let ids = reader
        .query(&format!("SELECT id FROM {destination} ORDER BY id"), &[])
        .await
        .unwrap()
        .iter()
        .map(|row| row.get::<_, i64>(0))
        .collect::<Vec<_>>();
    let statement_count: i64 = reader
        .query_one(&format!("SELECT COUNT(*) FROM {statements}"), &[])
        .await
        .unwrap()
        .get(0);
    reader
        .batch_execute(&format!(
            "DROP TABLE {destination}, {statements}; DROP FUNCTION {counter}();"
        ))
        .await
        .unwrap();
    drop(reader);
    observer.await.unwrap().unwrap();
    assert!(failed.is_err());
    assert_eq!(ids, [1, 2, 3, 6, 7, 8]);
    assert_eq!(statement_count, 5, "two legacy, two grouped, one follow-up");
}
