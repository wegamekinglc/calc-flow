//! The v3 streaming runtime building blocks.
//!
//! The two-field budget on [`edge_channel`] enforces three
//! independent admission predicates on every edge: queued envelopes and
//! charged rows each stay within `max_rows`, while charged bytes stay within
//! `max_bytes`.

mod channel;
#[allow(
    dead_code,
    reason = "checkpoint coordination exposes only the safe continuous facade"
)]
pub(crate) mod checkpoint;
mod checkpoint_runtime;
mod checkpoint_status;
mod context;
mod edge_queue;
#[cfg(test)]
pub(crate) mod entity_work;
pub(crate) mod failure;
#[cfg(test)]
pub(crate) mod gather_work;
mod inline_pipeline;
#[allow(
    dead_code,
    reason = "runtime completion is owned behind the safe continuous facade"
)]
pub(crate) mod job;
mod local_edge;
mod message;
#[allow(
    dead_code,
    reason = "internal metrics include fields excluded from the public status projection"
)]
mod metrics;
#[allow(
    dead_code,
    reason = "operator migration to the unified compute pool follows in P6"
)]
pub(crate) mod morsel_pool;
#[allow(
    dead_code,
    reason = "operator task internals are exercised through the continuous facade"
)]
mod operator_task;
#[allow(
    dead_code,
    reason = "progress coordination remains an internal continuous-runtime detail"
)]
pub(crate) mod progress;
#[allow(
    dead_code,
    reason = "projection includes crate-only helpers for lifecycle and manual-checkpoint errors"
)]
pub(crate) mod projection;
mod registry;
#[allow(
    dead_code,
    reason = "the internal runner is owned exclusively by the public one-shot facade"
)]
pub(crate) mod runner;
mod session;
#[allow(
    dead_code,
    reason = "ordinary sink tasks are exercised through public sink bindings"
)]
mod sink_task;
#[cfg(test)]
#[path = "../../../benches/support/streaming_soak.rs"]
mod soak;
#[allow(
    dead_code,
    reason = "source integration is exercised through public source bindings"
)]
pub(crate) mod source_task;
mod sql_recovery_work;
pub(crate) mod stop;
#[allow(
    dead_code,
    reason = "task supervision is an internal continuous-runtime detail"
)]
mod supervisor;
#[cfg(test)]
mod test_seams;

pub use channel::{ChannelMetrics, EdgeReceiver, EdgeSender, EnvelopeCost, edge_channel};
pub use context::StreamJobContext;
pub(crate) use context::StreamJobControl;
pub(in crate::runtime::streaming) use inline_pipeline::{InlinePipeline, SharedInlinePipeline};
pub(crate) use local_edge::OperatorEdgeSender;
pub use message::{StreamMessage, StreamMessageKind};
#[cfg(feature = "benchmark-internals")]
pub(crate) use operator_task::benchmark_replay;
pub use session::{SessionOutput, SessionWatermark, StreamSession, StreamSessionOptions};
pub(crate) use supervisor::TaskId;
