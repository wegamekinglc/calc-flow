use std::io;
use std::mem;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

const MAX_PHYSICAL_PACKET: usize = 0xff_ffff;

#[derive(Default)]
pub(super) struct Wire {
    sequence: u8,
    header: [u8; 4],
    header_read: usize,
    body: Vec<u8>,
    body_read: usize,
    failed: bool,
}

impl Wire {
    pub(super) fn reset_sequence(&mut self) {
        self.sequence = 0;
    }

    pub(super) async fn read(
        &mut self,
        stream: &mut (impl AsyncRead + Unpin),
        limit: usize,
    ) -> io::Result<Vec<u8>> {
        if self.failed {
            return Err(invalid("MySQL packet stream is terminal"));
        }
        let result = self.advance(stream, limit).await;
        self.failed = result.is_err();
        result
    }

    async fn advance(
        &mut self,
        stream: &mut (impl AsyncRead + Unpin),
        limit: usize,
    ) -> io::Result<Vec<u8>> {
        fill(stream, &mut self.header, &mut self.header_read).await?;
        let size = payload_length(self.header, self.sequence, limit)?;
        self.body.resize(size, 0);
        fill(stream, &mut self.body, &mut self.body_read).await?;
        self.sequence = self.sequence.wrapping_add(1);
        self.header_read = 0;
        self.body_read = 0;
        Ok(mem::take(&mut self.body))
    }

    pub(super) async fn write(
        &mut self,
        stream: &mut (impl AsyncWrite + Unpin),
        payload: &[u8],
    ) -> io::Result<()> {
        if payload.is_empty() || payload.len() >= MAX_PHYSICAL_PACKET {
            return Err(invalid("invalid outbound MySQL packet size"));
        }
        let count =
            u32::try_from(payload.len()).map_err(|_| invalid("invalid outbound packet size"))?;
        let [a, b, c, _] = count.to_le_bytes();
        stream.write_all(&[a, b, c, self.sequence]).await?;
        stream.write_all(payload).await?;
        stream.flush().await?;
        self.sequence = self.sequence.wrapping_add(1);
        Ok(())
    }
}

fn payload_length([a, b, c, sequence]: [u8; 4], expected: u8, limit: usize) -> io::Result<usize> {
    let size = u32::from_le_bytes([a, b, c, 0]) as usize;
    if sequence != expected {
        return Err(invalid("unexpected MySQL packet sequence"));
    }
    if size == 0 || size == MAX_PHYSICAL_PACKET || size > limit {
        return Err(invalid(
            "MySQL physical packet exceeds admission or uses continuation",
        ));
    }
    Ok(size)
}

async fn fill(
    stream: &mut (impl AsyncRead + Unpin),
    target: &mut [u8],
    filled: &mut usize,
) -> io::Result<()> {
    while *filled < target.len() {
        // read is cancellation safe; bytes returned in this poll immediately
        // update the owned offset before any further await.
        let got = stream.read(&mut target[*filled..]).await?;
        if got == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated MySQL packet",
            ));
        }
        *filled += got;
    }
    Ok(())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::{AsyncWriteExt, duplex};
    use tokio::time::timeout;

    #[tokio::test]
    async fn test_oversized_header_is_rejected_before_the_body_is_available() {
        let (mut client, mut server) = duplex(32);
        server.write_all(&[1, 1, 0, 0]).await.unwrap();
        let mut wire = Wire::default();
        let rejected = timeout(Duration::from_millis(100), wire.read(&mut client, 256))
            .await
            .expect("header alone must determine admission")
            .unwrap_err();
        assert_eq!(rejected.kind(), io::ErrorKind::InvalidData);
        assert_eq!(wire.body.capacity(), 0);
    }

    #[tokio::test]
    async fn test_cancelled_partial_read_resumes_the_same_physical_packet() {
        let (mut client, mut server) = duplex(32);
        server.write_all(&[3, 0]).await.unwrap();
        let mut wire = Wire::default();
        assert!(
            timeout(Duration::from_millis(10), wire.read(&mut client, 8))
                .await
                .is_err()
        );
        server.write_all(&[0, 0, b'a']).await.unwrap();
        assert!(
            timeout(Duration::from_millis(10), wire.read(&mut client, 8))
                .await
                .is_err()
        );
        server.write_all(b"bc").await.unwrap();
        assert_eq!(wire.read(&mut client, 8).await.unwrap(), b"abc");
        server.write_all(&[2, 0, 0, 1, b'd', b'e']).await.unwrap();
        assert_eq!(wire.read(&mut client, 8).await.unwrap(), b"de");
    }

    #[tokio::test]
    async fn test_wrong_sequence_and_continuation_sentinel_are_terminal() {
        for header in [[1, 0, 0, 7], [255, 255, 255, 0], [0, 0, 0, 0]] {
            let (mut client, mut server) = duplex(32);
            server.write_all(&header).await.unwrap();
            let mut wire = Wire::default();
            assert_eq!(
                wire.read(&mut client, 8).await.unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            assert_eq!(wire.body.capacity(), 0);
            assert!(wire.read(&mut client, 8).await.is_err());
        }
    }
}
