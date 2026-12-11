use rdkafka::{
    ClientConfig, Message, Offset, TopicPartitionList,
    consumer::{BaseConsumer, Consumer},
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn parse_id(row: &[u8]) -> u64 {
    let row = row.trim_ascii();
    let body = row
        .strip_prefix(b"{")
        .and_then(|s| s.strip_suffix(b"}"))
        .expect("output object")
        .trim_ascii();
    let value = body
        .strip_prefix(b"\"id\"")
        .expect("sole projected id")
        .trim_ascii();
    std::str::from_utf8(value.strip_prefix(b":").unwrap().trim_ascii())
        .unwrap()
        .parse()
        .unwrap()
}

fn count_payload(payload: &[u8], bitmap: &[AtomicU64], max: usize) -> (u64, u64) {
    let mut verified = 0;
    let mut replay = 0;
    let mut count = 0;
    for row in payload.split(|byte| *byte == b'\n') {
        if row.trim_ascii().is_empty() {
            continue;
        }
        let id = parse_id(row);
        let id = usize::try_from(id.checked_sub(100_000_000_000).unwrap())
            .expect("benchmark ID fits bitmap index");
        assert!(id < max);
        let bit = 1 << (id % 64);
        if bitmap[id / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            verified += 1;
        } else {
            replay += 1;
        }
        count += 1;
    }
    assert!(count > 0);
    (verified, replay)
}

pub(super) fn run(args: &[String]) {
    let (broker, topic) = (&args[1], &args[2]);
    let max: usize = args[3].parse().unwrap();
    let stop = std::path::Path::new(&args[4]);
    let bitmap: Vec<_> = (0..max.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
    let counters: Vec<_> = (0..4)
        .map(|_| {
            (
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            )
        })
        .collect();
    std::thread::scope(|scope| {
        for (partition, (unique, duplicates, messages, bytes)) in counters.iter().enumerate() {
            let bitmap = &bitmap;
            scope.spawn(move || {
                let consumer: BaseConsumer = ClientConfig::new()
                    .set("bootstrap.servers", broker)
                    .set("group.id", format!("dal621-verify-{topic}"))
                    .set("enable.auto.commit", "false")
                    .set("fetch.queue.backoff.ms", "50")
                    .set("isolation.level", "read_committed")
                    .create()
                    .unwrap();
                let mut list = TopicPartitionList::new();
                list.add_partition_offset(
                    topic,
                    i32::try_from(partition).expect("benchmark partition fits i32"),
                    Offset::Offset(0),
                )
                .unwrap();
                consumer.assign(&list).unwrap();
                let mut polled = 0;
                loop {
                    if polled % 4096 == 0 && stop.exists() {
                        break;
                    }
                    polled += 1;
                    if let Some(received) = consumer.poll(Duration::from_millis(75)) {
                        let received = received.unwrap();
                        let payload = received.payload().unwrap();
                        let (verified, replay) = count_payload(payload, bitmap, max);
                        unique.fetch_add(verified, Ordering::Relaxed);
                        duplicates.fetch_add(replay, Ordering::Relaxed);
                        messages.fetch_add(1, Ordering::Relaxed);
                        bytes.fetch_add(payload.len() as u64, Ordering::Relaxed);
                    } else if stop.exists() {
                        break;
                    }
                }
            });
        }
        sample_until_stop(stop, &counters);
    });
    let offsets = contiguous_offsets(&bitmap, max);
    let mut total = [0; 4];
    for c in counters {
        total[0] += c.0.load(Ordering::Relaxed);
        total[1] += c.1.load(Ordering::Relaxed);
        total[2] += c.2.load(Ordering::Relaxed);
        total[3] += c.3.load(Ordering::Relaxed);
    }
    println!("verified_stop,{total:?},{offsets:?}");
}

fn contiguous_offsets(bitmap: &[AtomicU64], max: usize) -> [usize; super::PARTITIONS] {
    let mut offsets = [0usize; super::PARTITIONS];
    for (partition, offset) in offsets.iter_mut().enumerate() {
        for id in (partition..max).step_by(super::PARTITIONS) {
            if bitmap[id / 64].load(Ordering::Relaxed) & (1 << (id % 64)) == 0 {
                break;
            }
            *offset += 1;
        }
    }
    offsets
}

type PartitionCounters = (AtomicU64, AtomicU64, AtomicU64, AtomicU64);

fn sample_until_stop(stop: &std::path::Path, counters: &[PartitionCounters]) {
    while !stop.exists() {
        let mut counts = [0; 4];
        for counters in counters {
            counts[0] += counters.0.load(Ordering::Relaxed);
            counts[1] += counters.1.load(Ordering::Relaxed);
            counts[2] += counters.2.load(Ordering::Relaxed);
            counts[3] += counters.3.load(Ordering::Relaxed);
        }
        println!(
            "{},{},{},{},{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            counts[0],
            counts[1],
            counts[2],
            counts[3]
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}
