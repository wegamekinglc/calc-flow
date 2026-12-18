use super::*;

#[test]
fn canonical_cycles_skip_scalar_tie_checks_on_sliced_input() {
    let cycle = ["", "a", "ab", "é"];
    let times = TimestampMicrosecondArray::from_iter_values((0..2_056).map(|row| row / 4));
    let entities = StringArray::from_iter_values(cycle.into_iter().cycle().take(2_056));
    let sequences = UInt64Array::from(vec![0; 2_049]);
    let keys = Keys {
        times: &times.slice(4, 2_049),
        entities: &entities.slice(4, 2_049),
        sequences: &sequences,
    };
    ENTITY_READS.set(0);
    assert!(keys.is_canonical(Some(EventTime::from_micros(0))));
    assert!(
        ENTITY_READS.get() <= cycle.len(),
        "scalar entity reads = {}",
        ENTITY_READS.get()
    );
    assert!(!keys.is_canonical(Some(EventTime::from_micros(1))));
}

#[test]
fn changed_cycles_keep_timestamp_entity_and_sequence_order() {
    let cycle = [Some("a"), Some("bb"), Some("ccc"), Some("dddd")];
    let entities = cycle.into_iter().cycle().take(2_049).collect::<Vec<_>>();
    let times = (0..2_049).map(|row| row / 4).collect::<Vec<i64>>();
    let canonical = |times: Vec<i64>, entities: Vec<Option<&str>>, last_sequence: u64| {
        let mut sequences = vec![0; times.len()];
        sequences[2_047] = last_sequence;
        Keys {
            times: &TimestampMicrosecondArray::from(times),
            entities: &StringArray::from(entities),
            sequences: &UInt64Array::from(sequences),
        }
        .is_canonical(None)
    };
    let mut stalled = times.clone();
    stalled[2_048] = 511;
    assert!(!canonical(stalled, entities.clone(), 0));
    let mut reversed = times.clone();
    reversed[2_046] = 510;
    assert!(!canonical(reversed, entities.clone(), 0));
    let mut offsets = entities.clone();
    offsets[2_046] = Some("cccdddd");
    offsets[2_047] = Some("");
    assert!(!canonical(times.clone(), offsets, 0));
    let mut changed = entities;
    changed[2_047] = Some("aaaa");
    assert!(!canonical(times.clone(), changed.clone(), 0));
    changed[2_047] = None;
    assert!(!canonical(times.clone(), changed.clone(), 0));
    changed[2_047] = Some("ccc");
    assert!(!canonical(times.clone(), changed.clone(), 0));
    assert!(canonical(times, changed, 1));
}
