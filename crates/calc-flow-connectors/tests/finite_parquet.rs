#![cfg(feature = "file")]

use std::fs::File;
use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use calc_flow::{
    CancellationToken, ConnectorIdentity, ConnectorRegistry, EnvironmentSecretResolver,
    FiniteSinkFactory, FiniteWriteContext, ProjectSinkBinding, ProjectSourceBinding,
};
use calc_flow_connectors::register_file_connectors;
use datafusion::dataframe::DataFrame;
use datafusion::execution::context::{SessionConfig, SessionContext};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;

fn fixture(path: &std::path::Path, large_unused: bool) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("quantity", DataType::Int64, true),
        Field::new("unused", DataType::Utf8, false),
    ]));
    let mut values = vec!["placeholder".to_owned(); 16];
    if large_unused {
        values[0] = "x".repeat(128 * 1024);
    }
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..16)),
            Arc::new(Int64Array::from_iter(
                [Some(2), Some(0), None, Some(3)].repeat(4),
            )),
            Arc::new(StringArray::from(values)),
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(
        File::create(path).unwrap(),
        Arc::clone(&schema),
        Some(
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(4))
                .set_dictionary_enabled(false)
                .build(),
        ),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn source(path: &std::path::Path) -> ProjectSourceBinding {
    serde_json::from_value(serde_json::json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "file", "version": "2.0.0"},
        "format": {"name": "parquet", "version": "1"},
        "options": {"path": path, "max_batch_rows": 2},
        "schema": [
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "quantity", "data_type": "int64", "nullable": true},
            {"name": "unused", "data_type": "string", "nullable": false}
        ]
    }))
    .unwrap()
}

#[tokio::test]
async fn finite_parquet_reads_and_publishes_without_clobbering() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("input.parquet");
    let output = dir.path().join("result.parquet");
    fixture(&input, false);
    let source = source(&input);
    let sink: ProjectSinkBinding = serde_json::from_value(serde_json::json!({
        "binding": "output",
        "connector": {"provider": "calc-flow-connectors", "name": "file", "version": "2.0.0"},
        "format": {"name": "parquet", "version": "1"},
        "options": {"path": output},
        "delivery": "best_effort"
    }))
    .unwrap();
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    let snapshot = registry.snapshot();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "file", "2.0.0").unwrap();
    let reader = snapshot.resolve_finite_source(&identity).unwrap();
    let writer = snapshot.resolve_finite_sink(&identity).unwrap();
    let secrets = EnvironmentSecretResolver;
    let context = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(2),
    );
    let opened = reader.open(&source, &secrets).await.unwrap();
    context.register_table("input", opened.provider).unwrap();
    let query = context
        .sql("select id from input where id >= 8 and id < 12 and quantity > 0")
        .await
        .unwrap();
    let cancellation = CancellationToken::new();
    let write = FiniteWriteContext {
        operation_id: "once",
        plan_fingerprint: "same-plan",
        source: &source,
        source_snapshot: opened.snapshot.as_deref(),
        cancellation: &cancellation,
        deadline: None,
    };
    let other = FiniteWriteContext {
        operation_id: "different",
        ..write
    };
    let first_stream = query.clone().execute_stream().await.unwrap();
    let second_stream = query.clone().execute_stream().await.unwrap();
    let (first, second) = tokio::join!(
        writer.write(&sink, &secrets, first_stream, &write),
        writer.write(&sink, &secrets, second_stream, &other),
    );
    let (receipt, error) = match (first, second) {
        (Ok(receipt), Err(error)) | (Err(error), Ok(receipt)) => (receipt, error),
        outcomes => panic!("expected exactly one published file: {outcomes:?}"),
    };
    assert!(error.to_string().contains("conflict"), "{error}");
    assert_eq!(receipt.rows, 2);
    let operation = receipt.operation_id.as_str();
    let verified = writer
        .verify(&sink, &secrets, operation, "same-plan")
        .await
        .unwrap();
    assert_eq!(receipt, verified);
    let write = FiniteWriteContext {
        operation_id: operation,
        ..write
    };
    let again = writer
        .write(
            &sink,
            &secrets,
            query.clone().execute_stream().await.unwrap(),
            &write,
        )
        .await
        .unwrap();
    assert_eq!(again.content_digest, receipt.content_digest);

    let rows = ParquetRecordBatchReaderBuilder::try_new(File::open(&output).unwrap())
        .unwrap()
        .build()
        .unwrap()
        .flat_map(|batch| {
            batch
                .unwrap()
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect::<Vec<_>>();
    assert_eq!(rows, vec![8, 11]);

    assert_corrupt_publication_is_rejected(writer.as_ref(), &sink, &write, query.clone(), &output)
        .await;
    assert_cancelled_write_is_clean(writer.as_ref(), sink, &write, query, &dir).await;
}

async fn assert_corrupt_publication_is_rejected(
    writer: &dyn FiniteSinkFactory,
    sink: &ProjectSinkBinding,
    write: &FiniteWriteContext<'_>,
    query: DataFrame,
    output: &std::path::Path,
) {
    replace_published_rows(output);
    let secrets = EnvironmentSecretResolver;
    let error = writer
        .verify(sink, &secrets, write.operation_id, write.plan_fingerprint)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not match the recorded contents"),
        "{error}"
    );
    let error = writer
        .write(sink, &secrets, query.execute_stream().await.unwrap(), write)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not match the recorded contents"),
        "{error}"
    );
}

async fn assert_cancelled_write_is_clean(
    writer: &dyn FiniteSinkFactory,
    mut sink: ProjectSinkBinding,
    write: &FiniteWriteContext<'_>,
    query: DataFrame,
    dir: &TempDir,
) {
    let target = dir.path().join("cancelled.parquet");
    sink.options
        .insert("path".into(), serde_json::json!(target));
    write.cancellation.cancel();
    let error = writer
        .write(
            &sink,
            &EnvironmentSecretResolver,
            query.execute_stream().await.unwrap(),
            write,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, calc_flow::CalcFlowError::Cancelled { .. }));
    assert!(!target.exists());
    assert!(std::fs::read_dir(dir.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".calc-flow-parquet-")
    }));
}

fn replace_published_rows(path: &std::path::Path) {
    let footer = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
    let metadata = footer
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .unwrap()
        .iter()
        .filter(|entry| entry.key.starts_with("calc-flow.batch.parquet."))
        .cloned()
        .collect::<Vec<_>>();
    drop(footer);
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values([8, 12]))],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    for entry in metadata {
        writer.append_key_value_metadata(entry);
    }
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

#[tokio::test]
async fn finite_parquet_prunes_groups_and_columns_before_validating_decode_budget() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("input.parquet");
    fixture(&input, true);
    let mut source = source(&input);
    source
        .options
        .insert("max_batch_bytes".into(), 65_536.into());
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "file", "2.0.0").unwrap();
    let reader = registry
        .snapshot()
        .resolve_finite_source(&identity)
        .unwrap();
    let context = SessionContext::new();
    context
        .register_table(
            "input",
            reader
                .open(&source, &EnvironmentSecretResolver)
                .await
                .unwrap()
                .provider,
        )
        .unwrap();

    for (query, rows) in [
        ("select id from input", 16),
        ("select unused from input where id >= 4", 12),
    ] {
        let output = context.sql(query).await.unwrap().collect().await.unwrap();
        assert_eq!(
            output.iter().map(RecordBatch::num_rows).sum::<usize>(),
            rows
        );
    }
    let error = context
        .sql("select unused from input")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("row group 0 exceeds max_batch_bytes"),
        "{error}"
    );
}
