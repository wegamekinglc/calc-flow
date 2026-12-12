use std::{sync::Arc, time::Instant};

use mysql_async::{Conn, Opts, prelude::Queryable};
use rustls::ClientConfig;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    DECODED_LIMIT, Measurement, RAW_LIMIT,
    inner::{CommitGate, MAX_CHANGES, TABLE},
    observe::{self, Observation},
};
use crate::{Change, Image, Outcome, Position, cut, require};

const SAMPLES: usize = 10;
const ROWS: usize = 8;
const XID_FRAME_BYTES: usize = 27;

struct Fixture {
    start: Position,
    end: Position,
    changes: Vec<Change>,
}

pub(super) async fn profile(
    opts: &Opts,
    oracle: &Opts,
    tls: &Arc<ClientConfig>,
    writer: &mut Conn,
    ddl_cut: Position,
) -> Outcome<Value> {
    let fixture = seed_changes(writer, oracle).await?;
    let large = seed_over_budget(writer, oracle).await?;
    let controls = controls(opts, tls, &fixture, &large, &ddl_cut).await?;
    let idle = observe::idle_cancel(opts, tls, writer, &large.end).await?;
    let samples = samples(opts, tls, &fixture).await?;
    Ok(json!({
        "raw_limit":RAW_LIMIT, "decoded_limit":DECODED_LIMIT,
        "admitted_warmups":1, "row_change_limit":MAX_CHANGES,
        "controls":controls, "idle":idle, "samples":samples,
        "oracle_changes_sha256":digest(&fixture.changes)?,
        "oracle_cut":fixture.end.1,
    }))
}

async fn seed_changes(writer: &mut Conn, oracle: &Opts) -> Outcome<Fixture> {
    let start = start_transaction(writer).await?;
    let expected = write_iud(writer).await?;
    writer.query_drop("COMMIT").await?;
    let end = cut(writer).await?;
    verify_empty(writer).await?;
    verify_oracle(oracle, start, end, expected).await
}

async fn start_transaction(writer: &mut Conn) -> Outcome<Position> {
    writer
        .query_drop("SET SESSION binlog_transaction_compression=ON")
        .await?;
    let start = cut(writer).await?;
    writer.query_drop("START TRANSACTION").await?;
    Ok(start)
}

async fn write_iud(writer: &mut Conn) -> Outcome<Vec<Change>> {
    let inserted = rows(1, ROWS, "before");
    write_rows(writer, &inserted).await?;
    verify_rows(writer, &inserted).await?;
    writer
        .query_drop(format!(
            "UPDATE {TABLE} SET payload=CONCAT('updated-',payload) ORDER BY id"
        ))
        .await?;
    let updated = inserted
        .iter()
        .map(|(id, value)| (*id, format!("updated-{value}")))
        .collect::<Vec<_>>();
    verify_rows(writer, &updated).await?;
    writer
        .query_drop(format!("DELETE FROM {TABLE} ORDER BY id"))
        .await?;
    Ok(expected_iud(&inserted, &updated))
}

fn expected_iud(inserted: &[Image], updated: &[Image]) -> Vec<Change> {
    inserted
        .iter()
        .cloned()
        .map(|row| (None, Some(row)))
        .chain(
            inserted
                .iter()
                .cloned()
                .zip(updated.iter().cloned())
                .map(|(before, after)| (Some(before), Some(after))),
        )
        .chain(updated.iter().cloned().map(|row| (Some(row), None)))
        .collect()
}

async fn seed_over_budget(writer: &mut Conn, oracle: &Opts) -> Outcome<Fixture> {
    let start = start_transaction(writer).await?;
    let rows = rows(1000, MAX_CHANGES + 1, "budget");
    write_rows(writer, &rows).await?;
    writer.query_drop("COMMIT").await?;
    let end = cut(writer).await?;
    verify_rows(writer, &rows).await?;
    let expected = rows.into_iter().map(|row| (None, Some(row))).collect();
    verify_oracle(oracle, start, end, expected).await
}

fn rows(first: u64, count: usize, label: &str) -> Vec<Image> {
    (first..first + count as u64)
        .map(|id| (id, format!("{label}-{id}")))
        .collect()
}

async fn write_rows(writer: &mut Conn, rows: &[Image]) -> Outcome<()> {
    let statement = format!("INSERT INTO {TABLE} (id,payload) VALUES (?,?)");
    for row in rows {
        writer.exec_drop(&statement, row.clone()).await?;
    }
    Ok(())
}

async fn verify_rows(writer: &mut Conn, expected: &[Image]) -> Outcome<()> {
    let actual = read_rows(writer).await?;
    require(actual == expected, "oracle SQL row images differ")
}

async fn verify_empty(writer: &mut Conn) -> Outcome<()> {
    require(
        read_rows(writer).await?.is_empty(),
        "oracle SQL readback expected an empty table",
    )
}

async fn read_rows(writer: &mut Conn) -> Outcome<Vec<Image>> {
    Ok(writer
        .query(format!("SELECT id,payload FROM {TABLE} ORDER BY id"))
        .await?)
}

async fn verify_oracle(
    oracle: &Opts,
    start: Position,
    end: Position,
    expected: Vec<Change>,
) -> Outcome<Fixture> {
    require(
        crate::cut_advances_in_same_file(&start, &end),
        "fixture left the original binlog file",
    )?;
    // Use the eager library solely as a second, fixed local fixture oracle.
    let (commit, _) = crate::read_commit_for_table(oracle, &start, TABLE.as_bytes()).await?;
    require(
        commit.end == end.1 && commit.rows == expected && commit.compression.is_some(),
        "independent binlog driver rows, compressed mode, or XID cut differ",
    )?;
    Ok(Fixture {
        start,
        end,
        changes: expected,
    })
}

async fn controls(
    opts: &Opts,
    tls: &Arc<ClientConfig>,
    fixture: &Fixture,
    large: &Fixture,
    ddl_cut: &Position,
) -> Outcome<Value> {
    let (observed, _, _) =
        observe::measure(opts, tls, &fixture.start, Measurement::Changes).await?;
    prove_missing_xid(&observed, fixture)?;
    let (over_budget, _, _) =
        observe::measure(opts, tls, &large.start, Measurement::Changes).await?;
    prove_rejected(&over_budget, large)?;
    prove_ddl(opts, tls, ddl_cut).await?;
    Ok(
        json!({"missing_xid_unchanged":true,"replayed_after_drop":true,
        "row_budget_unchanged":true,"oversized_rows":large.changes.len(),
        "outer_ddl_rejected":true}),
    )
}

fn prove_missing_xid(observed: &Observation, fixture: &Fixture) -> Outcome<()> {
    let inner = inner_data(observed, fixture)?;
    let prefix_len = inner
        .len()
        .checked_sub(XID_FRAME_BYTES)
        .ok_or("missing fixture XID bytes")?;
    let cut_before_drop = {
        let mut gate = CommitGate::new(fixture.start.1);
        expect_rejected(&mut gate, &inner[..prefix_len], fixture.end.1, "before XID")?;
        gate.committed_cut()
    };
    require(
        cut_before_drop == fixture.start.1,
        "dropped transaction changed the previous cut",
    )?;
    let mut restored = CommitGate::new(cut_before_drop);
    let rebuilt = restored.commit(inner, fixture.end.1)?;
    require(
        rebuilt.changes == fixture.changes && rebuilt.cut == fixture.end.1,
        "same-cut replay differs",
    )
}

fn prove_rejected(observed: &Observation, fixture: &Fixture) -> Outcome<()> {
    let inner = inner_data(observed, fixture)?;
    let mut gate = CommitGate::new(fixture.start.1);
    expect_rejected(&mut gate, inner, fixture.end.1, "row change budget")?;
    require(
        gate.committed_cut() == fixture.start.1,
        "over-budget transaction changed the previous cut",
    )
}

fn expect_rejected(gate: &mut CommitGate, inner: &[u8], end: u64, reason: &str) -> Outcome<()> {
    match gate.commit(inner, end) {
        Err(error) if error.to_string().contains(reason) => Ok(()),
        Err(error) => Err(error),
        Ok(_) => Err("rejected transaction published changes".into()),
    }
}

async fn prove_ddl(opts: &Opts, tls: &Arc<ClientConfig>, cut: &Position) -> Outcome<()> {
    match observe::measure(opts, tls, cut, Measurement::Changes).await {
        Err(error)
            if error
                .to_string()
                .contains("unexpected event before transaction payload: 2") =>
        {
            Ok(())
        }
        Err(error) => Err(error),
        Ok(_) => Err("ordinary outer DDL was not rejected".into()),
    }
}

fn inner_data<'a>(observed: &'a Observation, fixture: &Fixture) -> Outcome<&'a [u8]> {
    require(
        u64::from(observed.end) == fixture.end.1 && !observed.over_limit,
        "transport differs from verified fixture",
    )?;
    Ok(observed
        .inner
        .as_deref()
        .ok_or("transport did not expose admitted inner bytes")?)
}

async fn samples(opts: &Opts, tls: &Arc<ClientConfig>, fixture: &Fixture) -> Outcome<Vec<Value>> {
    sample(opts, tls, fixture).await?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(sample(opts, tls, fixture).await?);
    }
    Ok(samples)
}

async fn sample(opts: &Opts, tls: &Arc<ClientConfig>, fixture: &Fixture) -> Outcome<Value> {
    let start = Instant::now();
    let (observed, _, auth) =
        observe::measure(opts, tls, &fixture.start, Measurement::Changes).await?;
    let mut gate = CommitGate::new(fixture.start.1);
    let inner = inner_data(&observed, fixture)?;
    let inner_start = Instant::now();
    let committed = gate.commit(inner, fixture.end.1)?;
    let inner_elapsed_ns = inner_start.elapsed().as_nanos();
    let elapsed_ns = start.elapsed().as_nanos();
    require(auth == "fast", "sample requires cached fast authentication")?;
    require(
        committed.changes == fixture.changes && committed.cut == fixture.end.1,
        "committed order, images, or end cut differ from independent oracle",
    )?;
    Ok(
        json!({"auth":auth,"inner_elapsed_ns":inner_elapsed_ns,"elapsed_ns":elapsed_ns,
        "decoded_bytes":inner.len(),"verified_changes":committed.changes.len(),
        "verified_sha256":digest(&committed.changes)?,"end":committed.cut}),
    )
}

fn digest(changes: &[Change]) -> Outcome<String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(changes)?)
    ))
}
