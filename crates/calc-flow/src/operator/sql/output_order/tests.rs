use super::*;
use crate::runtime::streaming::morsel_pool::{MorselPool, MorselPoolConfig};
use datafusion::arrow::{
    array::{ArrayRef, Int64Array, LargeStringArray, StringArray},
    compute::take_record_batch,
};

fn sort_work(
    records: &[RecordBatch],
    keys: &[(usize, SortOptions)],
    skip: usize,
    fetch: usize,
) -> SortWork {
    let runtime = crate::DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
    let schema = records[0].schema();
    let order = OutputOrder {
        keys: keys
            .iter()
            .map(|&(index, options)| Key {
                expression: Arc::new(super::super::Column::new(schema.field(index).name(), index)),
                options,
            })
            .collect(),
        skip,
        fetch: Some(fetch),
    };
    let credit = order
        .reserve_sort(records, &runtime.incremental_reservation("rank"), "rank")
        .unwrap();
    SortWork {
        schema,
        records: records.to_vec(),
        keys: order.keys,
        skip: order.skip,
        fetch: order.fetch,
        name: "rank".into(),
        credit,
    }
}

fn execute(work: SortWork) -> (RecordBatch, allocation_counter::AllocationInfo) {
    let pool = MorselPool::new(
        "rank",
        MorselPoolConfig {
            workers: 1,
            max_morsels: 2,
            max_rows: 100_000,
            max_bytes: 1 << 28,
            inline_rows: 100_000,
        },
    )
    .unwrap();
    let client = pool.client();
    let cost = MorselCost {
        rows: work.records.iter().map(RecordBatch::num_rows).sum(),
        scratch_bytes: 0,
        output_bytes: work.credit.size(),
    };
    let mut output = None;
    let usage = allocation_counter::measure(|| {
        output = Some(client.execute(work, cost, SortWork::run).unwrap());
    });
    let mut records = output.unwrap().records;
    assert_eq!(records.len(), 1);
    (records.pop().unwrap(), usage)
}

#[test]
fn topk_keeps_narrow_payloads_on_the_ordinary_path() {
    use datafusion::arrow::array::BooleanArray;
    let input = RecordBatch::try_from_iter([
        (
            "score",
            Arc::new(Int64Array::from_iter_values(0..100)) as ArrayRef,
        ),
        (
            "flag",
            Arc::new(BooleanArray::from(vec![true; 100])) as ArrayRef,
        ),
    ])
    .unwrap();
    let parts = [input.slice(0, 50), input.slice(50, 50)];
    let work = sort_work(&parts, &[(0, SortOptions::default())], 0, 10);
    assert_eq!(work.topk_key(), None);
}

#[test]
fn topk_does_not_copy_discarded_payloads() {
    let parts: Vec<_> = (0..4)
        .map(|part| {
            let keys = Int64Array::from_iter_values((0..8192).map(|i| i * 4 + part));
            let payload = StringArray::from_iter_values(
                keys.values().iter().map(|i| format!("symbol-{i:032}")),
            );
            RecordBatch::try_from_iter([
                ("score", Arc::new(keys) as ArrayRef),
                ("symbol", Arc::new(payload) as ArrayRef),
            ])
            .unwrap()
        })
        .collect();
    let options = SortOptions {
        descending: true,
        nulls_first: false,
    };
    let (record, usage) = execute(sort_work(&parts, &[(0, options)], 3, 16));
    assert_eq!(record.num_rows(), 16);
    let scores = record
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let labels = record
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for row in 0..16 {
        let key = 32764 - i64::try_from(row).unwrap();
        assert_eq!(scores.value(row), key);
        assert_eq!(labels.value(row), format!("symbol-{key:032}"));
    }
    eprintln!("Top-K allocations: {usage:?}");
    assert!(usage.bytes_max < 1024 * 1024, "{usage:?}");
}

#[test]
fn topk_preserves_nulls_and_ties_across_uneven_slices_and_empty_batches() {
    let ids = Int64Array::from_iter_values(0..100);
    let scores = (0..100)
        .map(|i| (!matches!(i, 0 | 17 | 65)).then_some(i % 7))
        .collect::<Int64Array>();
    let labels = LargeStringArray::from_iter_values((0..100).map(|i| format!("group-{i}")));
    let input = RecordBatch::try_from_iter([
        ("id", Arc::new(ids) as ArrayRef),
        ("score", Arc::new(scores) as ArrayRef),
        ("label", Arc::new(labels) as ArrayRef),
    ])
    .unwrap();
    let parts = [
        input.slice(0, 0),
        input.slice(0, 17),
        input.slice(17, 0),
        input.slice(17, 48),
        input.slice(65, 35),
        input.slice(100, 0),
    ];
    let options = SortOptions {
        descending: false,
        nulls_first: true,
    };
    let key = SortColumn {
        values: Arc::clone(input.column(1)),
        options: Some(options),
    };
    let indices = lexsort_to_indices(&[key], Some(10)).unwrap();
    let expected = take_record_batch(&input, &indices.slice(1, 9)).unwrap();
    let work = sort_work(&parts, &[(1, options)], 1, 9);
    assert_eq!(work.topk_key(), Some(1));
    assert_eq!(execute(work).0, expected);
}

#[test]
fn topk_keeps_take_semantics_for_bytes_behind_null_payloads() {
    let (offsets, values, _) = StringArray::from(vec!["value"; 20]).into_parts();
    let mut valid = vec![true; 20];
    valid[0] = false;
    let payload = StringArray::new(offsets, values, Some(valid.into()));
    let input = RecordBatch::try_from_iter([
        (
            "score",
            Arc::new(Int64Array::from_iter_values(0..20)) as ArrayRef,
        ),
        ("label", Arc::new(payload) as ArrayRef),
    ])
    .unwrap();
    let parts = [input.slice(0, 10), input.slice(10, 10)];
    let work = sort_work(&parts, &[(0, SortOptions::default())], 0, 2);
    assert_eq!(work.topk_key(), None);
    let (output, _) = execute(work);
    let labels = output
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(labels.is_null(0));
    assert_eq!(labels.value_offsets(), &[0, 0, 5]);
}

#[test]
fn topk_uses_secondary_sort_keys_on_the_full_sort_path() {
    let input = RecordBatch::try_from_iter([
        ("score", Arc::new(Int64Array::from(vec![0; 20])) as ArrayRef),
        (
            "id",
            Arc::new(Int64Array::from_iter_values(0..20)) as ArrayRef,
        ),
    ])
    .unwrap();
    let parts = [input.slice(0, 10), input.slice(10, 10)];
    let secondary = SortOptions {
        descending: true,
        nulls_first: false,
    };
    let work = sort_work(&parts, &[(0, SortOptions::default()), (1, secondary)], 0, 2);
    assert_eq!(work.topk_key(), None);
    let expected = take_record_batch(&input, &UInt32Array::from(vec![19, 18])).unwrap();
    assert_eq!(execute(work).0, expected);
}
