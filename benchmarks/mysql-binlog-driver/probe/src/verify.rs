use super::*;

async fn first_row_or_commit(reader: &mut BinlogStream) -> Outcome<bool> {
    loop {
        let event = next_event(reader).await?;
        match event.read_data()? {
            Some(EventData::RowsEvent(_)) => return Ok(true),
            Some(EventData::XidEvent(_)) => return Ok(false),
            _ => {}
        }
    }
}

async fn stage_interrupted_writes(writer: &mut Conn) -> Outcome<()> {
    writer.query_drop("START TRANSACTION").await?;
    writer
        .query_drop(
            "INSERT INTO calc_flow_binlog_driver_probe VALUES (18446744073709551615, 'before')",
        )
        .await?;
    writer
        .query_drop("UPDATE calc_flow_binlog_driver_probe SET payload = 'after'")
        .await?;
    writer
        .query_drop("DELETE FROM calc_flow_binlog_driver_probe")
        .await?;
    Ok(())
}

async fn require_uncommitted_cut(
    writer: &mut Conn,
    reader: &mut BinlogStream,
    start: &Position,
) -> Outcome<()> {
    require(
        timeout(IDLE_CHECK, first_row_or_commit(reader))
            .await
            .is_err(),
        "an open transaction became visible to the replica",
    )?;
    require(
        cut(writer).await? == *start,
        "server advanced its cut before COMMIT",
    )
}

async fn close_after_first_row(mut reader: BinlogStream) -> Outcome<()> {
    require(
        timeout(OPERATION_LIMIT, first_row_or_commit(&mut reader)).await??,
        "expected row event before XID",
    )?;
    Ok(reader.close().await?)
}

async fn interrupted_transaction(opts: &Opts, writer: &mut Conn) -> Outcome<Position> {
    let start = cut(writer).await?;
    let mut reader = stream(opts, &start).await?;
    stage_interrupted_writes(writer).await?;
    require_uncommitted_cut(writer, &mut reader, &start).await?;
    writer.query_drop("COMMIT").await?;
    close_after_first_row(reader).await?;
    Ok(start)
}

async fn replay_interrupted(opts: &Opts, writer: &mut Conn) -> Outcome<Position> {
    let start = interrupted_transaction(opts, writer).await?;
    let (commit, _) = timeout(OPERATION_LIMIT, read_commit(opts, &start)).await??;
    let before = (u64::MAX, "before".into());
    let after = (u64::MAX, "after".into());
    let expected = [
        (None, Some(before.clone())),
        (Some(before), Some(after.clone())),
        (Some(after), None),
    ];
    require(
        commit.rows == expected,
        "restart before XID did not replay all complete images",
    )?;
    let end = cut(writer).await?;
    require(
        end.1 == commit.end && cut_advances_in_same_file(&start, &end),
        "XID did not match independent server cut",
    )?;
    Ok(end)
}

async fn reject_ddl(reader: &mut BinlogStream) -> Outcome<String> {
    loop {
        let event = next_event(reader).await?;
        if let Some(EventData::QueryEvent(query)) = event.read_data()? {
            // The synthetic ALTER lies immediately after the selected transaction.
            // This gate rejects the query without admitting its binlog position.
            require(
                query.query_raw()
                    == b"ALTER TABLE calc_flow_binlog_driver_probe ADD COLUMN note INT",
                "the next query event did not match the isolated DDL fixture",
            )?;
            return Ok("rejected schema-changing query".into());
        }
    }
}

fn verify_later_commit(later: &Commit, committed: &Position, server_cut: &Position) -> Outcome<()> {
    let expected = [(None, Some((7, "later".into())))];
    require(
        later.rows == expected && later.end > committed.1,
        "committed restart included a previous transaction or skipped new rows",
    )?;
    require(
        server_cut.0 == committed.0 && server_cut.1 == later.end,
        "later XID cut mismatch",
    )
}

async fn replay_later_transaction(
    opts: &Opts,
    writer: &mut Conn,
    committed: &Position,
) -> Outcome<(BinlogStream, Position, usize)> {
    writer
        .query_drop("INSERT INTO calc_flow_binlog_driver_probe VALUES (7, 'later')")
        .await?;
    let mut reader = stream(opts, committed).await?;
    let later = timeout(OPERATION_LIMIT, collect_commit(&mut reader, TABLE)).await??;
    let server_cut = cut(writer).await?;
    verify_later_commit(&later, committed, &server_cut)?;
    Ok((reader, server_cut, later.rows.len()))
}

async fn verify_ddl(
    writer: &mut Conn,
    mut reader: BinlogStream,
    server_cut: &Position,
) -> Outcome<(String, Position)> {
    writer
        .query_drop("ALTER TABLE calc_flow_binlog_driver_probe ADD COLUMN note INT")
        .await?;
    let ddl = timeout(OPERATION_LIMIT, reject_ddl(&mut reader)).await??;
    let ddl_cut = cut(writer).await?;
    require(
        cut_advances_in_same_file(server_cut, &ddl_cut),
        "DDL fixture must remain beyond the last admitted transaction cut",
    )?;
    reader.close().await?;
    Ok((ddl, ddl_cut))
}

pub(super) async fn run(opts: &Opts, writer: &mut Conn) -> Outcome<Value> {
    let committed = replay_interrupted(opts, writer).await?;
    let (reader, server_cut, later_changes) =
        replay_later_transaction(opts, writer, &committed).await?;
    let (ddl, ddl_cut) = verify_ddl(writer, reader, &server_cut).await?;
    writer
        .query_drop("ALTER TABLE calc_flow_binlog_driver_probe DROP COLUMN note")
        .await?;
    writer
        .query_drop("DELETE FROM calc_flow_binlog_driver_probe")
        .await?;
    Ok(json!({
        "open_transaction_idle_ms": IDLE_CHECK.as_millis(),
        "restart_before_xid_verified_changes": 3,
        "first_committed_cut": committed,
        "restart_at_xid_verified_changes": later_changes,
        "next_committed_cut": server_cut,
        "ddl": ddl,
        "rejected_ddl_server_cut": ddl_cut,
    }))
}
