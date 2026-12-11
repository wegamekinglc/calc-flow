use std::sync::Arc;

use mysql_async::Opts;
use mysql_common::{
    constants::{CapabilityFlags as Flags, StatusFlags},
    io::ParseBuf,
    packets::{
        AuthPlugin, ComBinlogDump, ComRegisterSlave, HandshakePacket, HandshakeResponse, SslRequest,
    },
    proto::{MyDeserialize, MySerialize},
};
use rustls::{
    ClientConfig, RootCertStore,
    pki_types::{CertificateDer, ServerName, pem::PemObject},
};
use tokio::net::TcpStream;
use tokio_rustls::{TlsConnector, client::TlsStream};

use super::{RAW_LIMIT, wire::Wire};
use crate::{Outcome, Position, require};

const CONTROL_LIMIT: usize = 8192;
const SERVER_ID: u32 = 62438;
const CAPABILITIES: Flags = Flags::CLIENT_PROTOCOL_41
    .union(Flags::CLIENT_SSL)
    .union(Flags::CLIENT_SECURE_CONNECTION)
    .union(Flags::CLIENT_PLUGIN_AUTH);

pub(super) fn tls(ca: &[u8]) -> Outcome<ClientConfig> {
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from_pem_slice(ca)?)?;
    verified_tls(roots)
}

#[expect(
    deprecated,
    reason = "use the pinned driver's Ring provider for the TLS probe"
)]
pub(super) fn verified_tls(roots: RootCertStore) -> Outcome<ClientConfig> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    Ok(ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth())
}

pub(super) struct Connection {
    stream: TlsStream<TcpStream>,
    wire: Wire,
    pub(super) id: u32,
    pub(super) auth: &'static str,
}

impl Connection {
    pub(super) async fn open(
        opts: &Opts,
        config: Arc<ClientConfig>,
        identity: ServerName<'static>,
    ) -> Outcome<Self> {
        let user = credential(opts.user())?;
        let password = credential(opts.pass())?;
        let (mut stream, mut wire, nonce, id) = start_tls(opts, config, identity).await?;
        let response = handshake(&nonce, user, password);
        wire.write(&mut stream, &response).await?;
        let auth = finish_auth(&mut wire, &mut stream, password).await?;
        Ok(Self {
            stream,
            wire,
            id,
            auth,
        })
    }

    pub(super) async fn start(&mut self, cut: &Position) -> Outcome<()> {
        let dump = dump_command(cut)?;
        self.command_ack(b"\x03SET @master_binlog_checksum='CRC32'")
            .await?;
        self.command_ack(b"\x03SET @master_heartbeat_period=250000000")
            .await?;
        self.command_ack(&encode(&ComRegisterSlave::new(SERVER_ID)))
            .await?;
        self.wire.reset_sequence();
        self.wire.write(&mut self.stream, &dump).await?;
        Ok(())
    }

    async fn command_ack(&mut self, command: &[u8]) -> Outcome<()> {
        self.wire.reset_sequence();
        self.wire.write(&mut self.stream, command).await?;
        next_ok(&mut self.wire, &mut self.stream).await
    }

    pub(super) async fn next_packet(&mut self) -> Outcome<Vec<u8>> {
        Ok(self.wire.read(&mut self.stream, RAW_LIMIT as usize).await?)
    }
}

async fn start_tls(
    opts: &Opts,
    config: Arc<ClientConfig>,
    identity: ServerName<'static>,
) -> Outcome<(TlsStream<TcpStream>, Wire, Vec<u8>, u32)> {
    let mut plain = TcpStream::connect((opts.ip_or_hostname(), opts.tcp_port())).await?;
    plain.set_nodelay(true)?;
    let mut wire = Wire::default();
    let hello = wire.read(&mut plain, CONTROL_LIMIT).await?;
    let (nonce, id) = greeting(&hello)?;
    let request = SslRequest::new(CAPABILITIES, RAW_LIMIT, 45);
    wire.write(&mut plain, &encode(&request)).await?;
    let stream = TlsConnector::from(config).connect(identity, plain).await?;
    Ok((stream, wire, nonce, id))
}

fn dump_command((file, pos): &Position) -> Outcome<Vec<u8>> {
    require(
        !file.is_empty() && file.len() <= 128 && file.bytes().all(valid_file_byte),
        "invalid binlog file name",
    )?;
    let pos = u32::try_from(*pos)?;
    require(pos >= 4, "invalid binlog position")?;
    Ok(encode(
        &ComBinlogDump::new(SERVER_ID)
            .with_pos(pos)
            .with_filename(file.as_bytes()),
    ))
}

fn valid_file_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
}

fn credential(input: Option<&str>) -> Outcome<&str> {
    let value = input.ok_or("missing disposable MySQL credential")?;
    require(
        !value.is_empty() && value.len() <= 128 && !value.contains('\0'),
        "invalid disposable credential",
    )?;
    Ok(value)
}

fn greeting(bytes: &[u8]) -> Outcome<(Vec<u8>, u32)> {
    validate_greeting(bytes)?;
    let hello = HandshakePacket::deserialize((), &mut ParseBuf(bytes))?;
    require(
        hello.capabilities().contains(CAPABILITIES),
        "server did not offer verified TLS and plugin authentication",
    )?;
    require(
        hello.auth_plugin_name_ref() == Some(b"caching_sha2_password"),
        "server authentication plugin is outside probe scope",
    )?;
    Ok((hello.nonce(), hello.connection_id()))
}

fn validate_greeting(bytes: &[u8]) -> Outcome<()> {
    // Check the authentication length before calling the library parser, whose
    // length arithmetic assumes the standard 21-byte plugin-data field.
    let Some((&10, rest)) = bytes.split_first() else {
        return Err("expected MySQL protocol v10 greeting".into());
    };
    let separator = rest
        .iter()
        .position(|byte| *byte == 0)
        .ok_or("unterminated MySQL version")?;
    let tail = rest
        .get(separator + 1..)
        .ok_or("truncated MySQL greeting")?;
    require(
        rest[..separator].starts_with(b"8.4.")
            && tail.get(20) == Some(&21)
            && tail.get(43) == Some(&0),
        "requires MySQL 8.4 with a standard authentication nonce",
    )
}

fn encode(value: &impl MySerialize) -> Vec<u8> {
    let mut bytes = Vec::new();
    value.serialize(&mut bytes);
    bytes
}

fn handshake(nonce: &[u8], user: &str, password: &str) -> Vec<u8> {
    let plugin = AuthPlugin::CachingSha2Password;
    let auth = plugin.gen_data(Some(password), nonce);
    encode(&HandshakeResponse::new(
        auth.as_deref(),
        (8, 4, 0),
        Some(user.as_bytes()),
        None::<&[u8]>,
        Some(plugin),
        CAPABILITIES,
        None,
        RAW_LIMIT,
    ))
}

async fn finish_auth(
    wire: &mut Wire,
    stream: &mut TlsStream<TcpStream>,
    password: &str,
) -> Outcome<&'static str> {
    let reply = wire.read(stream, CONTROL_LIMIT).await?;
    let auth = match reply.as_slice() {
        [1, 3] => "fast",
        [1, 4] => {
            send_tls_password(wire, stream, password).await?;
            "full"
        }
        [0, ..] => {
            check_ok(&reply)?;
            return Ok("immediate");
        }
        _ => {
            return Err(
                "unsupported or rejected caching_sha2_password authentication reply".into(),
            );
        }
    };
    next_ok(wire, stream).await?;
    Ok(auth)
}

async fn send_tls_password(
    wire: &mut Wire,
    stream: &mut TlsStream<TcpStream>,
    password: &str,
) -> Outcome<()> {
    let mut clear = password.as_bytes().to_vec();
    clear.push(0);
    wire.write(stream, &clear).await?;
    Ok(())
}

async fn next_ok(wire: &mut Wire, stream: &mut TlsStream<TcpStream>) -> Outcome<()> {
    check_ok(&wire.read(stream, CONTROL_LIMIT).await?)
}

fn check_ok(reply: &[u8]) -> Outcome<()> {
    let [0, 0, 0, status_lo, status_hi, 0, 0, ..] = reply else {
        return Err("MySQL command did not return a successful protocol-41 acknowledgement".into());
    };
    let flags = StatusFlags::from_bits_truncate(u16::from_le_bytes([*status_lo, *status_hi]));
    require(
        !flags.contains(StatusFlags::SERVER_MORE_RESULTS_EXISTS),
        "unexpected extra MySQL result",
    )
}
