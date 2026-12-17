use calc_flow::*;
use datafusion::arrow::{
    array::{Array, Int64Array},
    record_batch::RecordBatch,
};
use std::{
    io::{self, BufRead},
    sync::Arc,
    time::Instant,
};

fn batch(values: &[i64]) -> Batch {
    Batch::table(
        vec![
            RecordBatch::try_from_iter(vec![(
                "value",
                Arc::new(Int64Array::from(values.to_vec())) as Arc<dyn Array>,
            )])
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap()
}

fn operator() -> SnapshotSqlOperator {
    let schema = vec![
        batch(&[])
            .table_payload()
            .unwrap()
            .schema()
            .field(0)
            .clone(),
    ];
    SnapshotSqlOperator::new("snapshot", "SELECT * FROM p", vec!["p".into()], vec![])
        .unwrap()
        .with_ports(
            vec![Port::new("p", BatchKind::Table, true, Some(schema.clone())).unwrap()],
            Port::new("output", BatchKind::Table, true, Some(schema)).unwrap(),
        )
        .unwrap()
}

fn job() -> StreamJobContext {
    StreamJobContext::new(
        1,
        "snapshot-test",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    )
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let case = std::env::args().nth(1).unwrap();
    if matches!(case.as_str(), "fallback" | "active" | "filtered") {
        let query = if case == "filtered" {
            "SELECT value FROM p WHERE value >= 0 ORDER BY value NULLS FIRST LIMIT 5"
        } else {
            "SELECT value FROM p ORDER BY value NULLS FIRST LIMIT 5"
        };
        let op = SqlOperator::new("snapshot", query, vec!["p".into()], vec![]).unwrap();
        run(op, SqlOperator::probe_bytes, case == "active").await;
    } else {
        let mut op = operator();
        op.probe_config(case == "on");
        run(op, SnapshotSqlOperator::probe_bytes, false).await;
    }
}

async fn run<T: StreamOperator>(
    mut op: T,
    bytes: fn(&mut T) -> (usize, usize, usize),
    active: bool,
) {
    let job = job();
    let context = StreamOperatorContext::new(&job, "snapshot", None);
    let mut out = EdgeCollector::new(op.output_ports().to_vec());
    let inputs: Vec<_> = (0..257)
        .map(|v| {
            if active {
                let first = v * 100;
                let values = (first..first + 32).rev().collect::<Vec<_>>();
                let expected = (first..first + 5).collect::<Vec<_>>();
                (batch(&values), batch(&expected))
            } else {
                let input = batch(&[v]);
                (input.clone(), input)
            }
        })
        .collect();
    let mut index = 0;
    let mut commands = io::stdin().lock().lines();
    while let Some(line) = commands.next() {
        let command = line.unwrap();
        if command == "drop" {
            drop(op);
            println!("released");
            assert!(commands.next().is_none());
            return;
        }
        let count = command.parse::<usize>().unwrap();
        if count == 0 {
            let (len, capacity_bytes, plan_bytes) = bytes(&mut op);
            println!("{len} {capacity_bytes} {plan_bytes}");
            continue;
        }
        let start = Instant::now();
        let mut first = 0;
        for i in 0..count {
            let (input, expected) = &inputs[index % inputs.len()];
            op.process_data("p", input.clone(), &context, &mut out)
                .await
                .unwrap();
            let messages = out.drain("output");
            if i == 0 {
                first = start.elapsed().as_nanos();
            }
            assert_eq!(messages.len(), 1);
            let result = messages[0].as_data().unwrap();
            assert_eq!(
                result.table_payload().unwrap().batches(),
                expected.table_payload().unwrap().batches()
            );
            assert_eq!(result.metadata(), input.metadata());
            index += 1;
        }
        println!("{} {first}", start.elapsed().as_nanos());
    }
}
