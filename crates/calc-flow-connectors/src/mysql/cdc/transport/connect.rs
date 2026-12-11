use std::sync::Arc;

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

use super::{CONTROL_LIMIT, FeedOptions, ProtocolResult, identity, wire::Wire};

const MAX_CA_BYTES: usize = 64 * 1024;
const CAPABILITIES: Flags = Flags::CLIENT_PROTOCOL_41
    .union(Flags::CLIENT_CONNECT_WITH_DB)
    .union(Flags::CLIENT_SSL)
    .union(Flags::CLIENT_SECURE_CONNECTION)
    .union(Flags::CLIENT_PLUGIN_AUTH);

pub(super) struct Connection {
    stream: TlsStream<TcpStream>,
    wire: Wire,
}

impl Connection {
    pub(super) async fn open(options: &FeedOptions<'_>) -> ProtocolResult<Self> {
        validate_auth(options)?;
        let (mut conn, nonce) = start_tls(options).await?;
        let response = handshake(&nonce, options)?;
        conn.write(&response).await?;
        conn.authenticate(options.password).await?;
        identity::verify(&mut conn, options.expected_uuid).await?;
        Ok(conn)
    }

    pub(super) async fn start_dump(&mut self, options: &FeedOptions<'_>) -> ProtocolResult<()> {
        let offset =
            u32::try_from(options.offset).map_err(|_| "invalid MySQL binlog file offset")?;
        let dump = encode(
            &ComBinlogDump::new(options.server_id)
                .with_pos(offset)
                .with_filename(options.file.as_bytes()),
        );
        self.command_ack(b"\x03SET @master_binlog_checksum='CRC32'")
            .await?;
        self.command_ack(b"\x03SET @master_heartbeat_period=250000000")
            .await?;
        self.command_ack(&encode(&ComRegisterSlave::new(options.server_id)))
            .await?;
        self.command(&dump).await
    }

    pub(super) async fn command(&mut self, command: &[u8]) -> ProtocolResult<()> {
        self.wire.reset_sequence();
        self.write(command).await
    }

    async fn command_ack(&mut self, command: &[u8]) -> ProtocolResult<()> {
        self.command(command).await?;
        check_ok(&self.control_packet().await?)
    }

    async fn write(&mut self, payload: &[u8]) -> ProtocolResult<()> {
        self.wire
            .write(&mut self.stream, payload)
            .await
            .map_err(|_| "MySQL replication packet write failed")
    }

    pub(super) async fn control_packet(&mut self) -> ProtocolResult<Vec<u8>> {
        self.next_packet(CONTROL_LIMIT).await
    }

    pub(super) async fn next_packet(&mut self, limit: usize) -> ProtocolResult<Vec<u8>> {
        self.wire
            .read(&mut self.stream, limit)
            .await
            .map_err(|error| match error.kind() {
                std::io::ErrorKind::InvalidData => "invalid or oversized MySQL replication packet",
                std::io::ErrorKind::UnexpectedEof => "MySQL replication packet ended unexpectedly",
                _ => "MySQL replication packet read failed",
            })
    }

    async fn authenticate(&mut self, password: &str) -> ProtocolResult<()> {
        let reply = self.control_packet().await?;
        match reply.as_slice() {
            [1, 3] => {}
            [1, 4] => self.send_tls_password(password).await?,
            [0, ..] => return check_ok(&reply),
            _ => return Err("unsupported or rejected MySQL caching_sha2_password authentication"),
        }
        check_ok(&self.control_packet().await?)
    }

    async fn send_tls_password(&mut self, password: &str) -> ProtocolResult<()> {
        let mut clear = password.as_bytes().to_vec();
        clear.push(0);
        let result = self.write(&clear).await;
        clear.fill(0);
        result
    }
}

fn tls(ca: &[u8]) -> ProtocolResult<ClientConfig> {
    let roots = trusted_roots(ca)?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    Ok(ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|_| "could not configure verified MySQL replication TLS")?
        .with_root_certificates(roots)
        .with_no_client_auth())
}

fn trusted_roots(ca: &[u8]) -> ProtocolResult<RootCertStore> {
    if ca.is_empty() || ca.len() > MAX_CA_BYTES {
        return Err("MySQL replication CA bundle must contain at most 64 KiB of PEM");
    }
    let mut roots = RootCertStore::empty();
    for certificate in CertificateDer::pem_slice_iter(ca) {
        roots
            .add(certificate.map_err(|_| "invalid MySQL replication CA PEM")?)
            .map_err(|_| "invalid MySQL replication CA certificate")?;
    }
    if roots.is_empty() {
        return Err("MySQL replication CA bundle has no certificates");
    }
    Ok(roots)
}

async fn start_tls(options: &FeedOptions<'_>) -> ProtocolResult<(Connection, Vec<u8>)> {
    let host = options.host;
    let identity = ServerName::try_from(host.to_owned())
        .map_err(|_| "invalid MySQL replication TLS server name")?;
    let config = Arc::new(tls(options.ca_pem)?);
    let (mut plain, mut wire, nonce) = initial_greeting(host, options.port).await?;
    let request = SslRequest::new(CAPABILITIES, packet_limit(options)?, 45);
    wire.write(&mut plain, &encode(&request))
        .await
        .map_err(|_| "MySQL replication TLS request failed")?;
    let stream = TlsConnector::from(config)
        .connect(identity, plain)
        .await
        .map_err(|_| "MySQL replication TLS server validation or handshake failed")?;
    Ok((Connection { stream, wire }, nonce))
}

async fn initial_greeting(host: &str, port: u16) -> ProtocolResult<(TcpStream, Wire, Vec<u8>)> {
    let mut plain = TcpStream::connect((host, port))
        .await
        .map_err(|_| "MySQL replication TCP connection failed")?;
    plain
        .set_nodelay(true)
        .map_err(|_| "could not configure MySQL replication TCP connection")?;
    let mut wire = Wire::default();
    let hello = wire
        .read(&mut plain, CONTROL_LIMIT)
        .await
        .map_err(|_| "could not read bounded MySQL replication greeting")?;
    Ok((plain, wire, greeting(&hello)?))
}

fn validate_auth(options: &FeedOptions<'_>) -> ProtocolResult<()> {
    validate_credential(options.user, 128)?;
    validate_credential(options.password, 4096)?;
    validate_credential(options.database, 64)
}

fn validate_credential(input: &str, maximum: usize) -> ProtocolResult<()> {
    if input.is_empty() || input.len() > maximum || input.contains('\0') {
        return Err("invalid MySQL replication credential or database");
    }
    Ok(())
}

fn greeting(bytes: &[u8]) -> ProtocolResult<Vec<u8>> {
    validate_greeting(bytes)?;
    let hello = HandshakePacket::deserialize((), &mut ParseBuf(bytes))
        .map_err(|_| "invalid MySQL replication greeting")?;
    if !hello.capabilities().contains(CAPABILITIES) {
        return Err("MySQL replication requires verified TLS and plugin authentication");
    }
    if hello.auth_plugin_name_ref() != Some(b"caching_sha2_password") {
        return Err("MySQL replication requires caching_sha2_password authentication");
    }
    Ok(hello.nonce())
}

fn validate_greeting(bytes: &[u8]) -> ProtocolResult<()> {
    // The library parser assumes a standard 21-byte authentication-data width.
    let Some((&10, rest)) = bytes.split_first() else {
        return Err("expected MySQL replication protocol v10");
    };
    let separator = rest
        .iter()
        .position(|byte| *byte == 0)
        .ok_or("unterminated MySQL server version")?;
    let tail = &rest[separator + 1..];
    if !rest[..separator].starts_with(b"8.4.")
        || tail.get(20) != Some(&21)
        || tail.get(43) != Some(&0)
    {
        return Err("MySQL replication requires 8.4 with a standard authentication nonce");
    }
    Ok(())
}

fn encode(value: &impl MySerialize) -> Vec<u8> {
    let mut bytes = Vec::new();
    value.serialize(&mut bytes);
    bytes
}

fn handshake(nonce: &[u8], options: &FeedOptions<'_>) -> ProtocolResult<Vec<u8>> {
    let plugin = AuthPlugin::CachingSha2Password;
    let auth = plugin.gen_data(Some(options.password), nonce);
    Ok(encode(&HandshakeResponse::new(
        auth.as_deref(),
        (8, 4, 0),
        Some(options.user.as_bytes()),
        Some(options.database.as_bytes()),
        Some(plugin),
        CAPABILITIES,
        None,
        packet_limit(options)?,
    )))
}

fn packet_limit(options: &FeedOptions<'_>) -> ProtocolResult<u32> {
    u32::try_from((options.max_event_bytes + 1).max(CONTROL_LIMIT))
        .map_err(|_| "invalid MySQL replication packet limit")
}

fn check_ok(reply: &[u8]) -> ProtocolResult<()> {
    let [0, 0, 0, status_lo, status_hi, 0, 0, ..] = reply else {
        return Err("MySQL command did not return a successful protocol-41 acknowledgement");
    };
    let flags = StatusFlags::from_bits_truncate(u16::from_le_bytes([*status_lo, *status_hi]));
    if flags.contains(StatusFlags::SERVER_MORE_RESULTS_EXISTS) {
        return Err("unexpected extra MySQL replication command result");
    }
    Ok(())
}
