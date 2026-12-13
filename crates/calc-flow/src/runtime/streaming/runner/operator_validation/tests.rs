use std::{sync::Arc, time::Duration};

use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};

use super::*;
use crate::{AsofJoinSide, AsofStateLimits, state::v4::V4Handle};

fn entry(lengths: &[(&str, u64)]) -> OperatorV4 {
    OperatorV4::Opaque {
        progress: BTreeMap::new(),
        output_frontier: None,
        state_fingerprint: String::new(),
        inline_metadata: BTreeMap::new(),
        blocks: lengths
            .iter()
            .map(|&(name, byte_len)| V4Handle {
                object_id: name.into(),
                owner: "node".into(),
                epoch: 1,
                byte_len,
                relative_path: String::new(),
                sha256: String::new(),
            })
            .collect(),
    }
}

#[test]
fn test_sql_skips_over_budget_load_and_counts_retained_segments_once() {
    let mut sql =
        SnapshotSqlOperator::new("node", "SELECT * FROM p", vec!["p".into()], vec![]).unwrap();
    let saved = entry(&[("control", 1024), ("control", 1024), ("relation-0", 2048)]);
    sql.set_state_budget(StateBudget::new(10, 4095).unwrap())
        .unwrap();
    let result = validate_sql(&mut sql, &saved, None, || panic!("over-budget read"));
    assert!(result.is_err());

    // Exactly the retained payloads and two segment charges fit. A runtime
    // override replaces the operator's lower budget, so decoding must run.
    let budget = StateBudget::new(10, 4096).unwrap();
    let result = validate_sql(&mut sql, &saved, Some(budget), || {
        Err(CalcFlowError::Cancelled {
            run_id: "load".into(),
        })
    });
    assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
}

fn asof(limit: u64) -> StreamAsofJoinOperator {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("seq", DataType::UInt64, false),
    ]));
    let side = |name: &str| {
        AsofJoinSide::new(
            vec!["key".into()],
            "ts".into(),
            vec!["seq".into()],
            name.into(),
        )
        .unwrap()
    };
    let spec = StreamAsofJoinSpec::new(
        side("left"),
        side("right"),
        Duration::from_secs(1),
        AsofStateLimits::new(10, limit).unwrap(),
    )
    .unwrap();
    StreamAsofJoinOperator::new("node", schema.clone(), schema, spec).unwrap()
}

#[test]
fn test_asof_reserves_before_load_and_refunds_on_cancellation() {
    let limit = 1 << 20;
    let mut operator = asof(limit);
    let oversized = entry(&[("control", limit)]);
    let result = validate_asof(&mut operator, &oversized, || panic!("over-budget read"));
    assert!(result.is_err());

    let probe = operator
        .reserve_checkpoint_preload([1])
        .unwrap()
        .new_empty();
    let saved = entry(&[("control", limit / 2)]);
    let half = usize::try_from(limit / 2).unwrap();
    let result = validate_asof(&mut operator, &saved, || {
        assert!(probe.try_grow(half).is_err());
        Err(CalcFlowError::Cancelled {
            run_id: "load".into(),
        })
    });
    assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
    probe.try_grow(half).unwrap();
}
