use super::*;

#[test]
fn test_asof_charge_shares_grouped_rows_across_output_columns() {
    let declaration = spec(10, 2048, 1 << 24);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 24));
    let mut state = state(&declaration, &pool);
    for (key, value) in [(0, "a"), (1, "bbb")] {
        admit(&mut state, 1, &record(&[(key, 0, 0, Some(value))])).unwrap();
    }
    for start in [0, 256] {
        let rows = (start..start + 256)
            .map(|row| (row % 4, 10, row, Some("x")))
            .collect::<Vec<_>>();
        admit(&mut state, 0, &record(&rows)).unwrap();
    }
    let selection = select(&state, None, true, 512);
    assert_eq!((selection.len(), selection.matched()), (512, 256));

    // Two 256-row left runs. Each right run supplies 128 matches, followed
    // in the charge by the validity bitmap and null data for 256 misses.
    let left_integer = 256 + 2 * (128 + 256 * 8 + 32);
    let left_string = 256 + 2 * (128 + 257 * 4 + 256 + 32);
    let right_integer = 256 + 2 * (128 + 128 * 8 + 16) + 64 + 256 * 8;
    let right_string = 256 + 2 * (128 + 129 * 4 + 16) + 128 + 384 + 64 + 257 * 4;
    let expected = 3 * (left_integer + right_integer) + left_string + right_string;
    let bytes = allocation_counter::measure(|| {
        assert_eq!(state.output_charge(&selection, None).unwrap(), expected);
    });
    let projection = [(1, 3), (0, 1), (1, 3)];
    assert_eq!(
        state.output_charge(&selection, Some(&projection)).unwrap(),
        2 * right_string + left_integer
    );
    assert_eq!(state.output_charge(&selection, Some(&[])).unwrap(), 0);
    for (field, message) in [
        ((2, 0), "projection side is invalid"),
        ((1, 4), "projection column is out of bounds"),
    ] {
        let error = state.output_charge(&selection, Some(&[field])).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    eprintln!("ASOF output reservation allocations: {bytes:?}; charge={expected}");
    assert!(bytes.bytes_total < 18 * 1024, "{bytes:?}");
}

#[test]
fn complete_run_charge_counts_exact_bytes_without_per_row_scratch() {
    const RUN_ROWS: usize = 1_025;
    let declaration = spec(0, 8_192, 1 << 24);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 25));
    let mut state = state(&declaration, &pool);
    for side in [0, 1] {
        for batch in 0..2 {
            let start = batch * RUN_ROWS;
            let rows = (start..start + RUN_ROWS)
                .map(|i| {
                    let time = i64::try_from(i).unwrap();
                    (time % 4, time, time, (i % 2 == batch).then_some("abc"))
                })
                .collect::<Vec<_>>();
            admit(&mut state, side, &record(&rows)).unwrap();
        }
    }
    let n = 2 * RUN_ROWS;
    let selection = select(&state, None, true, n);
    assert_eq!((selection.len(), selection.matched()), (n, n));
    let validity = RUN_ROWS.div_ceil(8);
    let integer = 256 + 2 * (128 + RUN_ROWS * 8 + validity);
    let text = 256 + 2 * (128 + (RUN_ROWS + 1) * 4 + validity) + 2 * RUN_ROWS.div_ceil(2) * 3;
    let measured = allocation_counter::measure(|| {
        assert_eq!(
            state.output_charge(&selection, None).unwrap(),
            2 * (3 * integer + text)
        );
        assert_eq!(
            state
                .output_charge(&selection, Some(&[(1, 3), (0, 2), (1, 3)]))
                .unwrap(),
            2 * text + integer
        );
    });
    assert!(
        measured.bytes_total <= 2_048,
        "allocated {} bytes for four complete input runs",
        measured.bytes_total
    );
}

#[test]
fn test_asof_partial_run_charge_respects_narrow_offset_limit() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    for start in [0, 9] {
        let rows: Vec<_> = (start..start + 9)
            .map(|time| (0, time, time, Some("text")))
            .collect();
        admit(&mut state, 0, &record(&rows)).unwrap();
    }
    let selection = select(&state, None, true, 17);
    let range_charge = |overhead| state.partial_run_charge(&selection.left, 3, overhead);
    let payload_charge = range_charge(0).expect("ordered partial runs with a Utf8 column");
    let limit = i32::MAX as usize;
    let overhead = limit - payload_charge;
    assert_eq!(range_charge(overhead), Some(limit));
    assert_eq!(range_charge(overhead + 1), None);
}

const PARTIAL_RUN_ROWS: usize = 1_025;
const PARTIAL_RUN_PREFIX: usize = 17;
const PARTIAL_RUN_SUFFIX: usize = 23;
const PARTIAL_RUN_END: usize = 2 * PARTIAL_RUN_ROWS - PARTIAL_RUN_SUFFIX;
const MASKED_PAYLOAD: &str = "physical bytes behind a null";

fn partial_run_valid(row: usize) -> bool {
    row % PARTIAL_RUN_ROWS % 4 != 1
}

fn partial_run_value(side: usize, row: usize) -> &'static str {
    if partial_run_valid(row) {
        [["L0", "left one"], ["right zero", "R1"]][side][row / PARTIAL_RUN_ROWS]
    } else {
        MASKED_PAYLOAD
    }
}

fn partial_run_rows(
    side: usize,
    rows: std::ops::Range<usize>,
) -> impl Iterator<Item = (i64, i64, i64, Option<&'static str>)> {
    rows.map(move |row| {
        let time = i64::try_from(row).unwrap();
        (time % 4, time, time, Some(partial_run_value(side, row)))
    })
}

fn partial_run_record(side: usize, run: usize) -> RecordBatch {
    use datafusion::arrow::buffer::NullBuffer;

    let start = run * PARTIAL_RUN_ROWS;
    let rows = start..start + PARTIAL_RUN_ROWS;
    let input = record(&partial_run_rows(side, rows.clone()).collect::<Vec<_>>());
    let mut columns = input.columns().to_vec();
    let values = columns[3].as_any().downcast_ref::<StringArray>().unwrap();
    columns[3] = Arc::new(StringArray::new(
        values.offsets().clone(),
        values.values().clone(),
        Some(NullBuffer::from(
            rows.map(partial_run_valid).collect::<Vec<_>>(),
        )),
    ));
    RecordBatch::try_new(input.schema(), columns).unwrap()
}

fn partial_output_text_bytes(state: &ColumnarState, selection: &Selection) -> usize {
    let retained_text = |side, run| {
        state
            .run(side, run)
            .payload_record()
            .unwrap()
            .column(3)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
    };
    [&selection.left, &selection.right]
        .into_iter()
        .enumerate()
        .map(|(side, sources)| {
            let first_values = retained_text(side, sources[0].run);
            assert!(first_values.is_null(PARTIAL_RUN_PREFIX));
            let null_bytes = if side == 0 { 0 } else { MASKED_PAYLOAD.len() };
            assert_eq!(first_values.value(PARTIAL_RUN_PREFIX).len(), null_bytes);
            sources
                .iter()
                .map(|row| retained_text(side, row.run).value(row.row as usize).len())
                .sum::<usize>()
        })
        .sum()
}

#[test]
fn test_asof_partial_runs_charge_and_materialize_without_per_row_indices() {
    use super::super::materialize::INDEXED_OUTPUT_ROWS;
    use crate::{Batch, BatchMetadata};
    use datafusion::execution::memory_pool::MemoryConsumer;

    let declaration = spec(0, 8_192, 1 << 24);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 24));
    let mut state = state(&declaration, &pool);
    for run in 0..2 {
        admit(&mut state, 0, &partial_run_record(0, run)).unwrap();
        state
            .admit(
                PreparedRecord::Assembled {
                    record: partial_run_record(1, run),
                    workspace: MemoryConsumer::new("partial ASOF test").register(&pool),
                },
                ValidatedInput {
                    index: 1,
                    watermark: None,
                    accepted: u64::try_from(PARTIAL_RUN_ROWS).unwrap(),
                },
                &mut || Ok(()),
            )
            .unwrap();
    }
    let prefix_time = i64::try_from(PARTIAL_RUN_PREFIX).unwrap();
    let end_time = i64::try_from(PARTIAL_RUN_END).unwrap();
    let prefix = select(&state, Some(prefix_time), false, usize::MAX);
    state.commit(&prefix).unwrap();
    let selection = select(&state, Some(end_time), false, usize::MAX);
    let rows = PARTIAL_RUN_PREFIX..PARTIAL_RUN_END;
    assert_eq!(
        (selection.len(), selection.matched()),
        (rows.len(), rows.len())
    );
    for sources in [&selection.left, &selection.right] {
        assert_eq!(sources[0].row as usize, PARTIAL_RUN_PREFIX);
        assert!(sources[0].run < sources.last().unwrap().run);
        assert_eq!(
            sources.last().unwrap().row as usize + 1,
            PARTIAL_RUN_ROWS - PARTIAL_RUN_SUFFIX
        );
    }

    let physical_bytes = partial_output_text_bytes(&state, &selection);
    let run_rows = [
        PARTIAL_RUN_ROWS - PARTIAL_RUN_PREFIX,
        PARTIAL_RUN_ROWS - PARTIAL_RUN_SUFFIX,
    ];
    let integer_charge = 256
        + run_rows
            .iter()
            .map(|len| 128 + len * 8 + len.div_ceil(8))
            .sum::<usize>();
    let text_charge = 256
        + run_rows
            .iter()
            .map(|len| 128 + (len + 1) * 4 + len.div_ceil(8))
            .sum::<usize>();
    let expected_charge = 2 * (3 * integer_charge + text_charge) + physical_bytes;
    let measured = allocation_counter::measure(|| {
        assert_eq!(
            state.output_charge(&selection, None).unwrap(),
            expected_charge
        );
    });

    let schema = output_schema(&declaration);
    INDEXED_OUTPUT_ROWS.set(0);
    let output = state.materialize(&selection, &schema, None).unwrap();
    let expected_columns = [0, 1]
        .into_iter()
        .flat_map(|side| {
            let values = partial_run_rows(side, rows.clone())
                .map(|(key, time, sequence, value)| {
                    (
                        key,
                        time,
                        sequence,
                        value.filter(|_| partial_run_valid(usize::try_from(time).unwrap())),
                    )
                })
                .collect::<Vec<_>>();
            record(&values).columns().to_vec()
        })
        .collect();
    let expected = RecordBatch::try_new(schema, expected_columns).unwrap();
    assert_eq!(output, expected);
    let visible_bytes =
        2 * (3 * rows.len() * 8 + (rows.len() + 1) * 4 + rows.len().div_ceil(8)) + physical_bytes;
    let batch = Batch::table(vec![output], BatchMetadata::default()).unwrap();
    assert_eq!(batch.estimated_bytes().unwrap(), visible_bytes);

    assert!(
        measured.bytes_total <= 2_048,
        "partial-run planning allocated {measured:?}"
    );
    assert_eq!(
        INDEXED_OUTPUT_ROWS.get(),
        0,
        "partial output used per-row indices"
    );
}

#[test]
fn test_asof_one_hit_per_run_keeps_indexed_output_and_exact_charge() {
    use super::super::materialize::INDEXED_OUTPUT_ROWS;

    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    let hits = (0..8).map(|run| 2 * run + 1).collect::<Vec<_>>();
    for &time in &hits {
        let right = record(&[(1, time - 1, time - 1, None), (1, time, time, Some("hit"))]);
        admit(&mut state, 1, &right).unwrap();
    }
    let left = record(
        &hits
            .iter()
            .map(|&time| (1, time, time, None))
            .collect::<Vec<_>>(),
    );
    admit(&mut state, 0, &left).unwrap();
    let selection = select(&state, None, true, usize::MAX);
    assert_eq!(selection.matched(), hits.len());
    assert!(selection.right.iter().all(|row| row.row == 1));
    assert!(
        selection
            .right
            .windows(2)
            .all(|pair| pair[0].run < pair[1].run)
    );

    let projection = [(1, 2), (1, 3)];
    let charge = 2 * 256 + hits.len() * ((128 + 8 + 1) + (128 + 8 + 3 + 1));
    assert_eq!(
        state.output_charge(&selection, Some(&projection)).unwrap(),
        charge
    );

    let schema = Arc::new(output_schema(&declaration).project(&[6, 7]).unwrap());
    let expected = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(hits.clone())),
            Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                "hit",
                hits.len(),
            ))),
        ],
    )
    .unwrap();
    INDEXED_OUTPUT_ROWS.set(0);
    let output = state
        .materialize(&selection, &schema, Some(&projection))
        .unwrap();
    assert_eq!(output, expected);
    assert_eq!(
        INDEXED_OUTPUT_ROWS.get(),
        hits.len(),
        "one hit per run must reuse indexed output"
    );
}
