use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{
        ArrayRef, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt64Array,
    },
    compute::concat_batches,
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
    util::display::{ArrayFormatter, FormatOptions},
};
use tokio_util::sync::CancellationToken;

use crate::{Batch, BatchMetadata, DataFusionConfig, DataFusionParallelismMode, DataFusionRuntime};

fn sorted_rows(batch: &RecordBatch) -> Vec<Vec<String>> {
    let fmts: Vec<_> = batch
        .columns()
        .iter()
        .map(|c| ArrayFormatter::try_new(c.as_ref(), &FormatOptions::default()).unwrap())
        .collect();
    let mut rows: Vec<Vec<String>> = (0..batch.num_rows())
        .map(|r| fmts.iter().map(|f| f.value(r).to_string()).collect())
        .collect();
    rows.sort();
    rows
}

async fn run_sql(
    sql: &str,
    input: &Batch,
    partitions: usize,
    allow_native: bool,
) -> (String, RecordBatch) {
    let config = DataFusionConfig {
        target_partitions: partitions,
        parallelism_mode: DataFusionParallelismMode::Fixed,
        min_rows_per_partition: 1,
        batch_size: 8_192,
        ..DataFusionConfig::default()
    };
    let runtime = DataFusionRuntime::with_batch_templates(config, Arc::default(), allow_native)
        .expect("runtime");
    let tables = BTreeMap::from([("input".to_owned(), input.clone())]);
    let out = runtime.sql(sql, &tables, None).await.expect("sql");
    let plan = runtime.metrics().pop().unwrap().physical_plan;
    let payload = out.table_payload().unwrap();
    let merged = concat_batches(payload.schema(), payload.batches()).unwrap();
    (plan, merged)
}

async fn assert_native_matches_datafusion(sql: &str, input: &Batch, partitions: usize) {
    let (native_plan, actual) = run_sql(sql, input, partitions, true).await;
    let (ref_plan, expected) = run_sql(sql, input, 1, false).await;
    assert!(
        native_plan.contains("CalcFlowNativeGroupByExec"),
        "expected CalcFlowNativeGroupByExec for `{sql}`, got:\n{native_plan}"
    );
    assert!(!ref_plan.contains("CalcFlowNativeGroupByExec"));
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(sorted_rows(&actual), sorted_rows(&expected));
}

fn make_ts_array(unit: TimeUnit, raw: Vec<Option<i64>>, tz: Option<&str>) -> ArrayRef {
    let tz_arc = tz.map(Arc::<str>::from);
    match unit {
        TimeUnit::Second => {
            Arc::new(TimestampSecondArray::from(raw).with_timezone_opt(tz_arc)) as ArrayRef
        }
        TimeUnit::Millisecond => {
            Arc::new(TimestampMillisecondArray::from(raw).with_timezone_opt(tz_arc)) as ArrayRef
        }
        TimeUnit::Microsecond => {
            Arc::new(TimestampMicrosecondArray::from(raw).with_timezone_opt(tz_arc)) as ArrayRef
        }
        TimeUnit::Nanosecond => {
            Arc::new(TimestampNanosecondArray::from(raw).with_timezone_opt(tz_arc)) as ArrayRef
        }
    }
}

const fn unit_step_15s(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 15,
        TimeUnit::Millisecond => 15_000,
        TimeUnit::Microsecond => 15_000_000,
        TimeUnit::Nanosecond => 15_000_000_000,
    }
}

fn monotonic_symbols(rows: usize) -> StringArray {
    StringArray::from_iter_values((0..rows).map(|i| {
        if i % 10 < 5 {
            format!("S{}", i % 5)
        } else {
            format!("LONG_ENTITY_{:02}", i % 10)
        }
    }))
}

fn build_monotonic_batch(rows: usize, unit: TimeUnit, with_nulls: bool) -> Batch {
    let step = unit_step_15s(unit);
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("ts", DataType::Timestamp(unit, None), false),
        Field::new("val_f", DataType::Float64, with_nulls),
        Field::new("val_i", DataType::Int64, with_nulls),
    ]));
    let ts_vals: Vec<Option<i64>> = (0..rows)
        .map(|i| Some(i64::try_from(i / 10).unwrap() * step))
        .collect();
    let val_f: Float64Array = (0..rows)
        .map(|i| {
            (!(with_nulls && (i % 10 == 9 || i % 7 == 0)))
                .then(|| f64::from(u32::try_from(i % 53).unwrap()) * 0.25)
        })
        .collect();
    let val_i: Int64Array = (0..rows)
        .map(|i| {
            (!(with_nulls && (i % 10 == 9 || i % 5 == 0)))
                .then(|| i64::try_from(i % 97).unwrap() - 40)
        })
        .collect();
    let rec = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(monotonic_symbols(rows)) as ArrayRef,
            make_ts_array(unit, ts_vals, None),
            Arc::new(val_f),
            Arc::new(val_i),
        ],
    )
    .unwrap();
    let slices = (0..rows)
        .step_by(8_000)
        .map(|start| rec.slice(start, 8_000.min(rows - start)))
        .collect();
    Batch::table(slices, BatchMetadata::default()).unwrap()
}

fn build_wide_batch(rows: usize, distinct_keys: usize) -> Batch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("grp_i64", DataType::Int64, true),
        Field::new("grp_u64", DataType::UInt64, true),
        Field::new("seq", DataType::UInt64, false),
        Field::new("val_f", DataType::Float64, true),
        Field::new("val_i", DataType::Int64, true),
    ]));
    let symbols: StringArray = (0..rows)
        .map(|i| (!i.is_multiple_of(31)).then(|| format!("SYM_{:04}", i % distinct_keys)))
        .collect();
    // Deliberately non-monotonic timestamps to force the wide hash path.
    let ts_vals: Vec<Option<i64>> = (0..rows)
        .map(|i| {
            (!i.is_multiple_of(29)).then(|| i64::try_from((rows - i) % 120).unwrap() * 60_000_000)
        })
        .collect();
    let signed_keys: Int64Array = (0..rows)
        .map(|i| (!i.is_multiple_of(23)).then(|| i64::try_from(i % distinct_keys).unwrap() - 50))
        .collect();
    let unsigned_keys: UInt64Array = (0..rows)
        .map(|i| (!i.is_multiple_of(19)).then(|| u64::try_from(i % distinct_keys).unwrap()))
        .collect();
    let seq = UInt64Array::from_iter_values((0..rows).map(|i| u64::try_from(i).unwrap()));
    let val_f: Float64Array = (0..rows)
        .map(|i| {
            if i % distinct_keys == distinct_keys - 1 || i.is_multiple_of(11) {
                None
            } else {
                Some(f64::from(u32::try_from(i % 71).unwrap()) * 0.5)
            }
        })
        .collect();
    let val_i: Int64Array = (0..rows)
        .map(|i| {
            if i % distinct_keys == distinct_keys - 1 || i.is_multiple_of(13) {
                None
            } else {
                Some(i64::try_from(i % 89).unwrap() - 30)
            }
        })
        .collect();
    let rec = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(symbols) as ArrayRef,
            make_ts_array(TimeUnit::Microsecond, ts_vals, None),
            Arc::new(signed_keys),
            Arc::new(unsigned_keys),
            Arc::new(seq),
            Arc::new(val_f),
            Arc::new(val_i),
        ],
    )
    .unwrap();
    let slices = (0..rows)
        .step_by(8_000)
        .map(|start| rec.slice(start, 8_000.min(rows - start)))
        .collect();
    Batch::table(slices, BatchMetadata::default()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn monotonic_date_bin_single_sum_parallel_and_units_match_datafusion() {
    let us_batch = build_monotonic_batch(40_000, TimeUnit::Microsecond, false);
    for sql in [
        "SELECT symbol, date_bin(INTERVAL '1 minute', ts) AS bin, SUM(val_f) AS s \
         FROM input GROUP BY symbol, date_bin(INTERVAL '1 minute', ts)",
        "SELECT date_bin(INTERVAL '1 minute', ts) AS bin, symbol, SUM(val_f) AS s \
         FROM input GROUP BY date_bin(INTERVAL '1 minute', ts), symbol",
        "SELECT symbol, date_bin(INTERVAL '1 day', ts) AS bin, SUM(val_f) AS s \
         FROM input GROUP BY symbol, date_bin(INTERVAL '1 day', ts)",
    ] {
        assert_native_matches_datafusion(sql, &us_batch, 4).await;
    }
    assert_native_matches_datafusion(
        "SELECT symbol, date_bin(INTERVAL '1 minute', ts) AS bin, SUM(val_f) AS s \
         FROM input GROUP BY symbol, date_bin(INTERVAL '1 minute', ts)",
        &us_batch,
        1,
    )
    .await;

    for unit in [
        TimeUnit::Second,
        TimeUnit::Millisecond,
        TimeUnit::Nanosecond,
    ] {
        let batch = build_monotonic_batch(2_000, unit, false);
        let sql = "SELECT symbol, date_bin(INTERVAL '1 minute', ts) AS bin, SUM(val_f) AS s \
                   FROM input GROUP BY symbol, date_bin(INTERVAL '1 minute', ts)";
        assert_native_matches_datafusion(sql, &batch, 2).await;
    }
    let ns_batch = build_monotonic_batch(2_000, TimeUnit::Nanosecond, false);
    assert_native_matches_datafusion(
        "SELECT date_bin(INTERVAL '1 minute', ts, '1970-01-01 00:00:00') AS bin, symbol, SUM(val_f) AS s \
         FROM input GROUP BY date_bin(INTERVAL '1 minute', ts, '1970-01-01 00:00:00'), symbol",
        &ns_batch,
        2,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn monotonic_date_bin_general_multi_agg_parallel_matches_datafusion() {
    let batch = build_monotonic_batch(40_000, TimeUnit::Microsecond, true);
    let sql = "SELECT symbol, date_bin(INTERVAL '1 minute', ts) AS bin, \
               COUNT(*) AS c_all, COUNT(val_f) AS c_f, SUM(val_f) AS s_f, \
               MIN(val_f) AS min_f, MAX(val_f) AS max_f, AVG(val_f) AS avg_f, \
               SUM(val_i) AS s_i, MIN(val_i) AS min_i, MAX(val_i) AS max_i, AVG(val_i) AS avg_i \
               FROM input GROUP BY symbol, date_bin(INTERVAL '1 minute', ts)";
    assert_native_matches_datafusion(sql, &batch, 4).await;
    assert_native_matches_datafusion(sql, &batch, 1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wide_hash_group_by_parallel_merge_all_aggs_filters_and_null_keys() {
    let batch = build_wide_batch(40_000, 32);
    for sql in [
        "SELECT symbol, date_bin(INTERVAL '1 minute', ts) AS bin, \
         COUNT(*) AS c_all, COUNT(val_f) AS c_f, COUNT(seq) AS c_nn, \
         SUM(val_f) AS s_f, MIN(val_f) AS min_f, MAX(val_f) AS max_f, AVG(val_f) AS avg_f, \
         SUM(val_i) AS s_i, MIN(val_i) AS min_i, MAX(val_i) AS max_i, AVG(val_i) AS avg_i \
         FROM input WHERE seq % 2 = 0 \
         GROUP BY symbol, date_bin(INTERVAL '1 minute', ts)",
        "SELECT symbol, ts, COUNT(*) AS c_all, SUM(val_f) AS s_f FROM input GROUP BY symbol, ts",
        "SELECT grp_i64, grp_u64, SUM(val_f) AS s_f, AVG(val_i) AS avg_i \
         FROM input GROUP BY grp_i64, grp_u64",
        "SELECT ts, SUM(val_f) AS s_f FROM input GROUP BY ts",
        "SELECT sym, SUM(v) AS total FROM \
         (SELECT symbol AS sym, val_f AS v FROM input WHERE seq % 3 = 0) \
         GROUP BY sym",
    ] {
        assert_native_matches_datafusion(sql, &batch, 4).await;
    }

    // High-cardinality (> 4096 distinct keys) merged across 4 parallel lanes.
    let high_card = build_wide_batch(40_000, 5_000);
    assert_native_matches_datafusion(
        "SELECT symbol, SUM(val_f) AS s_f, COUNT(*) AS c FROM input GROUP BY symbol",
        &high_card,
        4,
    )
    .await;
    assert_native_matches_datafusion(
        "SELECT grp_i64, SUM(val_i) AS s_i FROM input GROUP BY grp_i64",
        &high_card,
        4,
    )
    .await;
}

#[test]
fn execute_multi_group_by_honors_cancellation_and_scalar_origin() {
    use datafusion::common::ScalarValue;
    let batch = build_monotonic_batch(200, TimeUnit::Microsecond, false);
    let spec = super::MultiGroupBySpec {
        keys: vec![
            super::KeyExpr::Utf8(0),
            super::KeyExpr::DateBin {
                col: 1,
                unit: TimeUnit::Microsecond,
                stride: 60_000_000,
                origin: 0,
                out_type: DataType::Timestamp(TimeUnit::Microsecond, None),
            },
        ],
        aggs: vec![super::super::AggOp::SumF64(2)],
        outputs: vec![
            super::MultiOutputSource::Key(0),
            super::MultiOutputSource::Key(1),
            super::MultiOutputSource::Agg(0),
        ],
        filter: None,
    };
    let stop = CancellationToken::new();
    stop.cancel();
    assert!(super::execute_multi_group_by(&spec, &batch, 2, &stop).is_none());

    // Exercise scalar_ts_in_unit conversions across all TimeUnits.
    assert_eq!(
        super::scalar_ts_in_unit(
            &ScalarValue::TimestampSecond(Some(10), None),
            TimeUnit::Microsecond
        ),
        Some(10_000_000)
    );
    assert_eq!(
        super::scalar_ts_in_unit(
            &ScalarValue::TimestampMillisecond(Some(25), None),
            TimeUnit::Nanosecond
        ),
        Some(25_000_000)
    );
    assert_eq!(
        super::scalar_ts_in_unit(
            &ScalarValue::TimestampNanosecond(Some(500), None),
            TimeUnit::Microsecond
        ),
        None
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p11_s42_periodic_date_bin_window_sum_matches_datafusion_across_batch_boundaries() {
    use std::sync::atomic::Ordering;

    let entities = 64_usize;
    let ticks = 4_096_usize; // 4 * 65_536 rows (>= 256_000 parallel monotonic check); 10-tick bins straddle boundaries.
    let rows = entities * ticks;
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("val_f", DataType::Float64, false),
    ]));
    let syms: StringArray = (0..rows)
        .map(|i| Some(format!("S{:05}", i % entities)))
        .collect();
    let ts: Vec<Option<i64>> = (0..rows)
        .map(|i| Some(i64::try_from(i / entities).unwrap() * 1_000_000))
        .collect();
    let vals = Float64Array::from_iter_values(
        (0..rows).map(|i| 100.0 + f64::from(u32::try_from(i % 251).unwrap()) * 0.25),
    );
    let rec = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(syms) as ArrayRef,
            make_ts_array(TimeUnit::Microsecond, ts, Some("UTC")),
            Arc::new(vals) as ArrayRef,
        ],
    )
    .unwrap();
    let batch = Batch::table(
        (0..4).map(|k| rec.slice(k * 65_536, 65_536)).collect(),
        BatchMetadata::default(),
    )
    .unwrap();
    let sql = "SELECT symbol, arrow_cast(date_bin(INTERVAL '10 seconds', ts, \
               TIMESTAMP '1970-01-01 00:00:00'), 'Timestamp(Microsecond, Some(\"UTC\"))') \
               AS window_start, SUM(val_f) AS value FROM input GROUP BY symbol, window_start";
    for partitions in [4, 1] {
        super::PERIODIC_DATE_BIN_HITS.store(0, Ordering::Relaxed);
        assert_native_matches_datafusion(sql, &batch, partitions).await;
        assert!(
            super::PERIODIC_DATE_BIN_HITS.load(Ordering::Relaxed) >= partitions,
            "expected periodic lanes with {partitions} partitions"
        );
    }

    // Same concatenated bytes, different offsets. Only the first two ticks repeat.
    let shifted = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["a", "bc", "a", "bc", "ab", "c"])),
            make_ts_array(
                TimeUnit::Microsecond,
                vec![Some(0), Some(0), Some(1), Some(1), Some(2), Some(2)],
                Some("UTC"),
            ),
            Arc::new(Float64Array::from(vec![1., 2., 3., 4., 5., 6.])),
        ],
    )
    .unwrap();
    let shifted = Batch::table(vec![shifted], BatchMetadata::default()).unwrap();
    assert_native_matches_datafusion(sql, &shifted, 1).await;

    // Ragged partial final tick (100_000 % 64 == 32) must still match DataFusion cleanly.
    let ragged = Batch::table(vec![rec.slice(0, 100_000)], BatchMetadata::default()).unwrap();
    assert_native_matches_datafusion(sql, &ragged, 4).await;
}
