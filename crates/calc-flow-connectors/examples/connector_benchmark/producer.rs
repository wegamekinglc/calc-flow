use std::sync::Arc;
use std::time::Duration;

use super::{PARTITIONS, WORKERS};

#[derive(Clone)]
struct DeliveryCounter(Arc<std::sync::atomic::AtomicU64>);
impl rdkafka::ClientContext for DeliveryCounter {}
impl rdkafka::producer::ProducerContext for DeliveryCounter {
    type DeliveryOpaque = ();
    fn delivery(&self, report: &rdkafka::producer::DeliveryResult<'_>, (): ()) {
        report.as_ref().unwrap();
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) fn run() {
    use rdkafka::producer::{BaseProducer, Producer};
    use std::{
        sync::atomic::{AtomicU64, Ordering},
        time::Instant,
    };
    let topic = std::env::var("PROBE_TOPIC").unwrap();
    let first = super::env_num("FIRST_OFFSET");
    let rounds = super::env_num("MAX_ROUNDS");
    let seconds = super::env_num("PRODUCER_SECS") as u64;
    let pace: Option<f64> = std::env::var("PRODUCER_PACE")
        .ok()
        .map(|rate| rate.parse().unwrap());
    let delivered = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    std::thread::scope(|scope| {
        let producers: Vec<_> = (0..WORKERS).map(|worker| {
            let (topic, delivered) = (&topic, delivered.clone());
            scope.spawn(move || {
                let p: BaseProducer<DeliveryCounter> = rdkafka::ClientConfig::new()
                    .set("bootstrap.servers", super::bootstrap())
                    .set("acks", "all")
                    .set("enable.idempotence", "true")
                    .set("compression.type", "none")
                    .set("linger.ms", "8")
                    .set("batch.size", "262144")
                    .set("queue.buffering.max.messages", "200000")
                    .create_with_context(DeliveryCounter(delivered)).unwrap();
                let head = r#"{"id":100000000000,"ts":1730000000000,"price":12.5,"symbol":"TEST","pad":""#;
                let mut payload = [b'x'; 256];
                payload[..head.len()].copy_from_slice(head.as_bytes());
                payload[254..].copy_from_slice(b"\"}");
                let mut done = 0;
                for offset in first..first + rounds {
                    if offset % 256 == 0 && start.elapsed().as_secs() >= seconds {
                        break;
                    }
                    pace_offset(pace, offset, first, start);
                    for partition in (worker..PARTITIONS).step_by(WORKERS) {
                        let mut id = 100_000_000_000 + offset as u64 * PARTITIONS as u64 + partition as u64;
                        for digit in payload[6..18].iter_mut().rev() {
                            *digit = b'0' + (id % 10) as u8;
                            id /= 10;
                        }
                        enqueue(&p, topic, partition, &payload);
                    }
                    if offset % 64 == 0 {
                        p.poll(Duration::ZERO);
                    }
                    done += PARTITIONS / WORKERS;
                }
                p.flush(Duration::from_secs(30)).unwrap();
                done
            })
        }).collect();
        let mut last = 0;
        while producers.iter().any(|p| !p.is_finished()) {
            std::thread::sleep(Duration::from_secs(1));
            let count = delivered.load(Ordering::Relaxed);
            println!(
                "produce_sample,{:.3},{count},{}",
                start.elapsed().as_secs_f64(),
                count - last
            );
            last = count;
        }
        let sent: usize = producers.into_iter().map(|p| p.join().unwrap()).sum();
        assert_eq!(delivered.load(Ordering::Relaxed), sent as u64);
        println!("produce_final,{:.6},{sent}", start.elapsed().as_secs_f64());
    });
}

fn enqueue(
    producer: &rdkafka::producer::BaseProducer<DeliveryCounter>,
    topic: &str,
    partition: usize,
    payload: &[u8],
) {
    use rdkafka::error::{KafkaError, RDKafkaErrorCode};
    use rdkafka::producer::BaseRecord;
    let mut record = BaseRecord::<(), _>::to(topic)
        .partition(i32::try_from(partition).expect("benchmark partition fits i32"))
        .payload(payload);
    loop {
        match producer.send(record) {
            Ok(()) => break,
            Err((KafkaError::MessageProduction(RDKafkaErrorCode::QueueFull), retry)) => {
                record = retry;
                producer.poll(Duration::from_millis(1));
            }
            Err((error, _)) => panic!("{error}"),
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "fractional producer pacing uses a floating-point rate, not an ID or offset comparison"
)]
fn pace_offset(pace: Option<f64>, offset: usize, first: usize, start: std::time::Instant) {
    if let Some(rate) = pace
        && offset.is_multiple_of(256)
    {
        let due = Duration::from_secs_f64((offset - first) as f64 * PARTITIONS as f64 / rate);
        if let Some(wait) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(wait);
        }
    }
}
