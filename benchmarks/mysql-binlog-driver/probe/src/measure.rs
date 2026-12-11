use super::*;

const ROWS: usize = 256;
const SAMPLES: usize = 10;
const MODES: [&str; 2] = ["plain", "compressed"];
const SELECT_ROWS: &str = "SELECT id, payload FROM calc_flow_binlog_driver_probe ORDER BY id";

struct Fixture {
    name: &'static str,
    start: Position,
    end: Position,
    images: Vec<Change>,
}

async fn configure_compression(writer: &mut Conn, enabled: bool) -> Outcome<()> {
    let statement = if enabled {
        "SET SESSION binlog_transaction_compression = ON"
    } else {
        "SET SESSION binlog_transaction_compression = OFF"
    };
    writer.query_drop(statement).await?;
    let flags = writer.query_first::<(u8, u8), _>(
        "SELECT @@GLOBAL.binlog_transaction_compression, @@SESSION.binlog_transaction_compression",
    ).await?;
    require(
        flags == Some((0, u8::from(enabled))),
        "unexpected fixture compression settings",
    )
}

async fn capture_fixture_images(writer: &mut Conn) -> Outcome<Vec<Change>> {
    writer.query_drop(
        "INSERT INTO calc_flow_binlog_driver_probe (id, payload)
         WITH RECURSIVE sequence (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM sequence WHERE n < 256)
         SELECT n, REPEAT('before', 8) FROM sequence",
    ).await?;
    let inserted: Vec<Image> = writer.query(SELECT_ROWS).await?;
    writer
        .query_drop("UPDATE calc_flow_binlog_driver_probe SET payload = REPEAT('after', 8)")
        .await?;
    let updated: Vec<Image> = writer.query(SELECT_ROWS).await?;
    writer
        .query_drop("DELETE FROM calc_flow_binlog_driver_probe")
        .await?;
    let table: Vec<Image> = writer.query(SELECT_ROWS).await?;
    require(
        (inserted.len(), updated.len(), table.len()) == (ROWS, ROWS, 0),
        "SQL fixture row counts differ from expected",
    )?;
    Ok(expected_changes(&inserted, &updated))
}

async fn write_fixture(writer: &mut Conn, name: &'static str) -> Outcome<Fixture> {
    configure_compression(writer, name == "compressed").await?;
    let start = cut(writer).await?;
    writer.query_drop("START TRANSACTION").await?;
    let images = capture_fixture_images(writer).await?;
    writer.query_drop("COMMIT").await?;
    let end = cut(writer).await?;
    require(
        cut_advances_in_same_file(&start, &end),
        "fixture must stay in one binlog file",
    )?;
    Ok(Fixture {
        name,
        start,
        end,
        images,
    })
}

fn expected_changes(inserted: &[Image], updated: &[Image]) -> Vec<Change> {
    inserted
        .iter()
        .cloned()
        .map(|image| (None, Some(image)))
        .chain(
            inserted
                .iter()
                .cloned()
                .zip(updated.iter().cloned())
                .map(|(before, after)| (Some(before), Some(after))),
        )
        .chain(updated.iter().cloned().map(|image| (Some(image), None)))
        .collect()
}

fn verify_observation(fixture: &Fixture, commit: &Commit) -> Outcome<()> {
    require(
        commit.end == fixture.end.1,
        "replay ended at an unexpected cut",
    )?;
    // Maintain DML statement ordering while allowing within-statement row order
    // to vary with the server's access plan.
    require(
        commit.rows.len() == fixture.images.len(),
        "wrong replay row count",
    )?;
    for (actual, expected) in commit
        .rows
        .chunks_exact(ROWS)
        .zip(fixture.images.chunks_exact(ROWS))
    {
        let mut by_primary_key: Vec<_> = actual.iter().collect();
        by_primary_key.sort_unstable();
        require(
            by_primary_key.into_iter().eq(expected),
            "binlog images differ from SQL values",
        )?;
    }
    match (&commit.compression, fixture.name) {
        (Some(payload), "compressed") => require(
            payload.decoded_bytes > u64::from(payload.frame_bytes)
                && payload.decoded_bytes <= 128 * 1024,
            "compressed fixture must expand within its known synthetic size",
        ),
        (None, "plain") => Ok(()),
        _ => Err("binlog compression mode differs from fixture".into()),
    }
}

fn sample_json(fixture: &Fixture, commit: &Commit, elapsed_ns: u128) -> Value {
    let compression = commit.compression.as_ref().map(|value| {
        json!({
            "compressed_frame_bytes": value.frame_bytes,
            "advertised_decoded_bytes": value.decoded_bytes,
        })
    });
    json!({
        "elapsed_ns": elapsed_ns,
        "verified_changes": commit.rows.len(),
        "file_position_delta": fixture.end.1 - fixture.start.1,
        "compression": compression,
    })
}

async fn replay(opts: &Opts, fixture: &Fixture) -> Outcome<Value> {
    let (commit, elapsed_ns) =
        timeout(OPERATION_LIMIT, read_commit(opts, &fixture.start)).await??;
    verify_observation(fixture, &commit)?;
    Ok(sample_json(fixture, &commit, elapsed_ns))
}

pub(super) async fn run(opts: &Opts, writer: &mut Conn) -> Outcome<Value> {
    let fixtures = [
        write_fixture(writer, MODES[0]).await?,
        write_fixture(writer, MODES[1]).await?,
    ];
    for fixture in &fixtures {
        replay(opts, fixture).await?;
    }
    let mut samples = [Vec::with_capacity(SAMPLES), Vec::with_capacity(SAMPLES)];
    for round in 0..SAMPLES {
        for index in [round % MODES.len(), (round + 1) % MODES.len()] {
            samples[index].push(replay(opts, &fixtures[index]).await?);
        }
    }
    Ok(json!({
        "warmups_per_case": 1,
        "rows_per_operation": ROWS,
        "cases": [
            {"mode": fixtures[0].name, "samples": samples[0]},
            {"mode": fixtures[1].name, "samples": samples[1]},
        ],
    }))
}
