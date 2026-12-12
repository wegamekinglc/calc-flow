use std::{path::Path, sync::Arc, time::Duration};

use mysql_async::{Conn, Opts, OptsBuilder, Row, SslOpts, prelude::Queryable};
use rustls::{CertificateError, ClientConfig, RootCertStore, pki_types::ServerName};
use serde_json::{Value, json};
use tokio::time::{Instant, sleep, timeout};

use super::{
    DECODED_LIMIT, Measurement, RAW_LIMIT, changes_profile,
    connect::{self, Connection},
    decompress,
    event::{self, Frame},
    zstd_profile::{self, Expansion},
};
use crate::{Image, OPERATION_LIMIT, Outcome, Position, cut, require};

const TABLE: &str = "calc_flow_bounded_binlog_probe";
const SAMPLES: usize = 10;
const SMALL: (u64, usize, usize) = (1, 16, 1024);
const LARGE: (u64, usize, usize) = (1000, 128, 4096);
const SETUP_LIMIT: Duration = Duration::from_secs(90);

pub(crate) async fn execute(opts: &Opts, ca_path: &Path, mode: Measurement) -> Outcome<Value> {
    let config = Arc::new(connect::tls(&std::fs::read(ca_path)?)?);
    timeout(SETUP_LIMIT, run(opts, ca_path, config, mode)).await?
}

async fn run(
    opts: &Opts,
    ca_path: &Path,
    config: Arc<ClientConfig>,
    mode: Measurement,
) -> Outcome<Value> {
    let initial_auth = confirm_tls(opts, &config).await?;
    let oracle = oracle_opts(opts, ca_path);
    let mut writer = timeout(OPERATION_LIMIT, Conn::new(oracle.clone())).await??;
    let server = server_name(&mut writer).await?;
    let proofs = run_fixture(opts, &oracle, &config, &mut writer, mode).await?;
    writer.disconnect().await?;
    Ok(
        json!({"server":server,"tls":{"wrong_identity_rejected":true,"untrusted_ca_rejected":true,"first_authentication":initial_auth},"bounded":proofs}),
    )
}

async fn run_fixture(
    opts: &Opts,
    oracle: &Opts,
    config: &Arc<ClientConfig>,
    writer: &mut Conn,
    mode: Measurement,
) -> Outcome<Value> {
    let before_ddl = if mode == Measurement::Changes {
        Some(cut(writer).await?)
    } else {
        None
    };
    writer.query_drop(format!("CREATE TABLE {TABLE} (id BIGINT UNSIGNED PRIMARY KEY, payload TEXT NOT NULL) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci")).await?;
    let checked = match before_ddl {
        Some(cut) => changes_profile::profile(opts, oracle, config, writer, cut).await,
        None => profile(opts, oracle, config, writer, mode).await,
    };
    let cleanup = writer.query_drop(format!("DROP TABLE {TABLE}")).await;
    let proofs = checked?;
    cleanup?;
    Ok(proofs)
}

async fn confirm_tls(opts: &Opts, config: &Arc<ClientConfig>) -> Outcome<&'static str> {
    confirm_wrong_name(opts, config).await?;
    confirm_untrusted_issuer(opts).await?;
    // Authenticate before the SQL oracle can prime the server password cache.
    let fresh = open(opts, config).await?;
    require(
        fresh.auth == "full",
        "fresh fixture user did not require full authentication",
    )?;
    Ok(fresh.auth)
}

fn oracle_opts(opts: &Opts, ca_path: &Path) -> Opts {
    let ssl = SslOpts::default()
        .with_disable_built_in_roots(true)
        .with_root_certs(vec![ca_path.to_path_buf().into()]);
    Opts::from(OptsBuilder::from_opts(opts.clone()).ssl_opts(ssl))
}

async fn server_name(writer: &mut Conn) -> Outcome<String> {
    Ok(writer
        .query_first("SELECT VERSION()")
        .await?
        .ok_or("missing server version")?)
}

async fn confirm_wrong_name(opts: &Opts, config: &Arc<ClientConfig>) -> Outcome<()> {
    let identity = ServerName::try_from("invalid.fixture.test")?;
    let rejected = timeout(
        OPERATION_LIMIT,
        Connection::open(opts, Arc::clone(config), identity),
    )
    .await?;
    require(
        matches!(
            certificate_error(&rejected),
            Some(
                CertificateError::NotValidForName | CertificateError::NotValidForNameContext { .. }
            )
        ),
        "wrong TLS name did not fail certificate verification",
    )
}

async fn confirm_untrusted_issuer(opts: &Opts) -> Outcome<()> {
    let empty = Arc::new(connect::verified_tls(RootCertStore::empty())?);
    let rejected = open(opts, &empty).await;
    require(
        matches!(
            certificate_error(&rejected),
            Some(CertificateError::UnknownIssuer)
        ),
        "untrusted TLS issuer did not fail certificate verification",
    )
}

fn certificate_error(result: &Outcome<Connection>) -> Option<&CertificateError> {
    let error = result.as_ref().err()?.downcast_ref::<std::io::Error>()?;
    match error.get_ref()?.downcast_ref::<rustls::Error>()? {
        rustls::Error::InvalidCertificate(reason) => Some(reason),
        _ => None,
    }
}

async fn open(opts: &Opts, config: &Arc<ClientConfig>) -> Outcome<Connection> {
    timeout(
        OPERATION_LIMIT,
        Connection::open(opts, Arc::clone(config), ServerName::try_from("127.0.0.1")?),
    )
    .await?
}

struct Fixture {
    start: Position,
    end: Position,
    rows: usize,
    wire_bytes: usize,
    decoded_bytes: u64,
}

async fn seed(
    writer: &mut Conn,
    oracle: &Opts,
    (first, rows, width): (u64, usize, usize),
) -> Outcome<Fixture> {
    writer
        .query_drop("SET SESSION binlog_transaction_compression=ON")
        .await?;
    let expected = (0..rows)
        .map(|index| (first + index as u64, "p".repeat(width)))
        .collect::<Vec<_>>();
    let start = cut(writer).await?;
    write_rows(writer, &expected).await?;
    let end = cut(writer).await?;
    verify_sql(writer, &expected, first, &start, &end).await?;
    verify_oracle(oracle, start, end, expected).await
}

async fn write_rows(writer: &mut Conn, rows: &[Image]) -> Outcome<()> {
    writer.query_drop("START TRANSACTION").await?;
    let statement = format!("INSERT INTO {TABLE} (id,payload) VALUES (?,?)");
    for row in rows {
        writer.exec_drop(&statement, row.clone()).await?;
    }
    writer.query_drop("COMMIT").await?;
    Ok(())
}

async fn verify_sql(
    writer: &mut Conn,
    expected: &[Image],
    first: u64,
    start: &Position,
    end: &Position,
) -> Outcome<()> {
    require(
        end.0 == start.0 && end.1 > start.1,
        "fixture crossed its binlog file cut",
    )?;
    let actual: Vec<Image> = writer
        .exec(
            format!("SELECT id,payload FROM {TABLE} WHERE id>=? ORDER BY id"),
            (first,),
        )
        .await?;
    require(
        actual == expected,
        "independent committed SQL readback differs",
    )
}

async fn verify_oracle(
    oracle: &Opts,
    start: Position,
    end: Position,
    expected: Vec<Image>,
) -> Outcome<Fixture> {
    // The independent eager reader sees only our fixed-size SQL fixture.
    // The raw diagnostic uses a separate connection and never invokes it.
    let (commit, _) = crate::read_commit_for_table(oracle, &start, TABLE.as_bytes()).await?;
    let proof = commit
        .compression
        .as_ref()
        .ok_or("MySQL did not compress the fixture")?;
    let rows = expected.len();
    let changes = expected
        .into_iter()
        .map(|image| (None, Some(image)))
        .collect::<Vec<_>>();
    require(
        commit.end == end.1 && commit.rows == changes,
        "independent binlog row oracle or commit cut differs",
    )?;
    Ok(Fixture {
        start,
        end,
        rows,
        wire_bytes: proof.frame_bytes as usize,
        decoded_bytes: proof.decoded_bytes,
    })
}

async fn profile(
    opts: &Opts,
    oracle: &Opts,
    tls: &Arc<ClientConfig>,
    writer: &mut Conn,
    mode: Measurement,
) -> Outcome<Value> {
    let small = seed(writer, oracle, SMALL).await?;
    let large = seed(writer, oracle, LARGE).await?;
    let oracle_digest = expansion_oracle(oracle, &small, mode).await?;
    let rejected = sample(opts, tls, &large, true, mode, None).await?;
    let idle = idle_cancel(opts, tls, writer, &large.end).await?;
    let samples = record_samples(opts, tls, &small, mode, oracle_digest.as_deref()).await?;
    Ok(
        json!({"raw_limit":RAW_LIMIT,"decoded_limit":DECODED_LIMIT,"admitted_warmups":1,
        "rejected":rejected,"idle":idle,"samples":samples,"oracle_decoded_sha256":oracle_digest}),
    )
}

async fn record_samples(
    opts: &Opts,
    tls: &Arc<ClientConfig>,
    fixture: &Fixture,
    mode: Measurement,
    oracle_digest: Option<&str>,
) -> Outcome<Vec<Value>> {
    sample(opts, tls, fixture, false, mode, oracle_digest).await?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(sample(opts, tls, fixture, false, mode, oracle_digest).await?);
    }
    Ok(samples)
}

async fn expansion_oracle(
    oracle: &Opts,
    fixture: &Fixture,
    mode: Measurement,
) -> Outcome<Option<String>> {
    if mode == Measurement::Raw {
        return Ok(None);
    }
    timeout(
        OPERATION_LIMIT,
        zstd_profile::oracle(oracle, &fixture.start, fixture.decoded_bytes),
    )
    .await?
    .map(Some)
}

async fn sample(
    opts: &Opts,
    tls: &Arc<ClientConfig>,
    fixture: &Fixture,
    reject: bool,
    mode: Measurement,
    oracle_digest: Option<&str>,
) -> Outcome<Value> {
    let (observed, elapsed, auth) = measure(opts, tls, &fixture.start, mode).await?;
    observed.verify_expansion(oracle_digest, fixture.decoded_bytes)?;
    if !reject {
        require(
            auth == "fast",
            "admitted benchmark replay must use cached fast authentication",
        )?;
    }
    require(
        observed.over_limit == reject,
        "raw probe did not apply the declared decode budget",
    )?;
    require(
        observed.matches_fixture(fixture),
        "frame differs from independent oracle or commit cut",
    )?;
    Ok(
        json!({"elapsed_ns":elapsed,"verified_rows":fixture.rows,"event_bytes":observed.wire_bytes,
        "decoded_bytes":observed.decoded_bytes,"decoded_limit_rejection":observed.over_limit,
        "auth":auth,"payload_crc32":observed.payload_crc32,"end":observed.end,
        "zstd":observed.expansion.as_ref().map(Expansion::evidence)}),
    )
}

pub(super) async fn measure(
    opts: &Opts,
    tls: &Arc<ClientConfig>,
    cut: &Position,
    mode: Measurement,
) -> Outcome<(Observation, u128, &'static str)> {
    let begin = Instant::now();
    let mut connection = open(opts, tls).await?;
    timeout(OPERATION_LIMIT, connection.start(cut)).await??;
    let observed = timeout(OPERATION_LIMIT, transaction(&mut connection, cut, mode)).await??;
    Ok((observed, begin.elapsed().as_nanos(), connection.auth))
}

pub(super) struct Observation {
    wire_bytes: usize,
    decoded_bytes: u64,
    pub(super) end: u32,
    pub(super) over_limit: bool,
    pub(super) inner: Option<Vec<u8>>,
    payload_crc32: Option<u32>,
    expansion: Option<Expansion>,
}

impl Observation {
    fn verify_expansion(&self, oracle: Option<&str>, decoded: u64) -> Outcome<()> {
        match (&self.expansion, oracle) {
            (Some(expansion), Some(expected)) => expansion.verify(expected, decoded),
            (None, None) => Ok(()),
            _ => Err("unexpected expansion or missing independent byte oracle".into()),
        }
    }

    fn matches_fixture(&self, fixture: &Fixture) -> bool {
        u64::from(self.end) == fixture.end.1
            && self.wire_bytes == fixture.wire_bytes
            && self.decoded_bytes == fixture.decoded_bytes
    }
}

async fn transaction(
    connection: &mut Connection,
    cut: &Position,
    mode: Measurement,
) -> Outcome<Observation> {
    preamble(connection, cut).await?;
    let mut position = cut.1;
    for _ in 0..8 {
        let bytes = connection.next_packet().await?;
        if let Some(observed) = admit(event::frame(&bytes)?, &mut position, mode)? {
            return Ok(observed);
        }
    }
    Err("transaction payload did not arrive within the fixed event count".into())
}

fn admit(frame: Frame<'_>, position: &mut u64, mode: Measurement) -> Outcome<Option<Observation>> {
    match frame.kind {
        27 => Ok(None),
        33 | 34 => {
            advance_position(position, &frame)?;
            Ok(None)
        }
        event::TRANSACTION_PAYLOAD => {
            advance_position(position, &frame)?;
            inspect(frame, mode).map(Some)
        }
        _ => Err(format!(
            "unexpected event before transaction payload: {}",
            frame.kind
        )
        .into()),
    }
}

fn advance_position(position: &mut u64, frame: &Frame<'_>) -> Outcome<()> {
    require(
        position.checked_add(frame.wire_bytes as u64) == Some(u64::from(frame.end)),
        "binlog event end position does not match its physical byte count",
    )?;
    *position = u64::from(frame.end);
    Ok(())
}

fn inspect(frame: Frame<'_>, mode: Measurement) -> Outcome<Observation> {
    let payload = event::payload(frame.body)?;
    let over_limit = payload.decoded > DECODED_LIMIT;
    Ok(Observation {
        wire_bytes: frame.wire_bytes,
        decoded_bytes: payload.decoded,
        end: frame.end,
        over_limit,
        inner: if !over_limit && mode == Measurement::Changes {
            Some(decompress::decode(
                payload.raw,
                payload.decoded,
                usize::try_from(DECODED_LIMIT)?,
                zstd_profile::MAX_WINDOW_LOG,
            )?)
        } else {
            None
        },
        payload_crc32: (!over_limit).then(|| crc32fast::hash(payload.raw)),
        expansion: (!over_limit && mode == Measurement::Zstd)
            .then(|| zstd_profile::expand(&payload))
            .transpose()?,
    })
}

async fn preamble(connection: &mut Connection, cut: &Position) -> Outcome<()> {
    let bytes = connection.next_packet().await?;
    check_rotate(event::frame(&bytes)?, cut)?;
    let bytes = connection.next_packet().await?;
    check_fde(event::frame(&bytes)?)
}

fn check_rotate(rotate: Frame<'_>, cut: &Position) -> Outcome<()> {
    require(
        rotate.kind == event::ROTATE,
        "expected initial synthetic rotate",
    )?;
    let (position, name) = rotate
        .body
        .split_first_chunk::<8>()
        .ok_or("truncated rotate event")?;
    require(
        u64::from_le_bytes(*position) == cut.1 && name == cut.0.as_bytes(),
        "initial rotate differs from requested file and position",
    )
}

fn check_fde(fde: Frame<'_>) -> Outcome<()> {
    require(
        fde.kind == event::FORMAT_DESCRIPTION
            && fde.body.get(..2) == Some(&[4, 0])
            && fde.body.get(56) == Some(&19)
            && fde.body.last() == Some(&1),
        "expected v4 19-byte-header CRC32 format descriptor",
    )
}

pub(super) async fn idle_cancel(
    opts: &Opts,
    tls: &Arc<ClientConfig>,
    writer: &mut Conn,
    end: &Position,
) -> Outcome<Value> {
    let mut connection = open(opts, tls).await?;
    let id = connection.id;
    timeout(OPERATION_LIMIT, start_idle(&mut connection, end)).await??;
    confirm_idle(&mut connection, writer, id).await?;
    drop(connection);
    let elapsed = timeout(Duration::from_secs(3), wait_for_disconnect(writer, id)).await??;
    Ok(
        json!({"pending_read_cancelled":true,"server_connection_gone":true,"close_observed_ns":elapsed}),
    )
}

async fn start_idle(connection: &mut Connection, end: &Position) -> Outcome<()> {
    connection.start(end).await?;
    preamble(connection, end).await
}

async fn confirm_idle(connection: &mut Connection, writer: &mut Conn, id: u32) -> Outcome<()> {
    require(
        listed(writer, id).await?,
        "idle dump was not visible in process list",
    )?;
    let wait = timeout(Duration::from_millis(30), connection.next_packet()).await;
    require(wait.is_err(), "idle read did not remain pending")
}

async fn wait_for_disconnect(writer: &mut Conn, id: u32) -> Outcome<u128> {
    let dropped = Instant::now();
    while listed(writer, id).await? {
        sleep(Duration::from_millis(10)).await;
    }
    Ok(dropped.elapsed().as_nanos())
}

async fn listed(writer: &mut Conn, id: u32) -> Outcome<bool> {
    let list: Vec<Row> = writer.query("SHOW PROCESSLIST").await?;
    Ok(list.iter().any(|row| row.get::<u32, _>("Id") == Some(id)))
}
