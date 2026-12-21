//! Read-only ingress facts. No dictionary, identity lease, or state is shared
//! with the producer. Only the operator consumes facts and publishes changes.

use tokio::sync::{Mutex, mpsc};

use super::{
    asof::admission::IngressFacts as AsofFacts,
    join::admission_masks::{JoinIngressItem, PureMasksChunk},
};
use crate::{CalcFlowError, Result};

pub(crate) enum Sender {
    #[cfg(test)]
    Join(mpsc::Sender<Result<PureMasksChunk>>),
    JoinStream(mpsc::Sender<Result<JoinIngressItem>>),
    Asof(mpsc::Sender<Result<AsofFacts>>),
}

impl Sender {
    pub(crate) async fn error(&self, error: CalcFlowError) {
        match self {
            #[cfg(test)]
            Self::Join(sender) => {
                let _ = sender.send(Err(error)).await;
            }
            Self::JoinStream(sender) => {
                let _ = sender.send(Err(error)).await;
            }
            Self::Asof(sender) => {
                let _ = sender.send(Err(error)).await;
            }
        }
    }
}

pub(crate) enum Preparation {
    #[cfg(test)]
    Join(Mutex<mpsc::Receiver<Result<PureMasksChunk>>>),
    JoinStream(Mutex<mpsc::Receiver<Result<JoinIngressItem>>>),
    Asof {
        receiver: Mutex<mpsc::Receiver<Result<AsofFacts>>>,
        facts: std::sync::OnceLock<AsofFacts>,
    },
}

impl Preparation {
    #[cfg(test)]
    pub(crate) fn join_channel() -> (Sender, Self) {
        // Producer, queue, and owner each hold at most one 16-mask pack.
        let (sender, receiver) = mpsc::channel(1);
        (Sender::Join(sender), Self::Join(Mutex::new(receiver)))
    }

    pub(crate) fn join_stream_channel() -> (Sender, Self) {
        let (sender, receiver) = mpsc::channel(4);
        (
            Sender::JoinStream(sender),
            Self::JoinStream(Mutex::new(receiver)),
        )
    }

    pub(crate) fn asof_channel() -> (Sender, Self) {
        let (sender, receiver) = mpsc::channel(1);
        (
            Sender::Asof(sender),
            Self::Asof {
                receiver: Mutex::new(receiver),
                facts: std::sync::OnceLock::new(),
            },
        )
    }

    pub(crate) fn is_join_stream(&self) -> bool {
        matches!(self, Self::JoinStream(_))
    }

    pub(crate) async fn join_stream(&self) -> Result<JoinIngressItem> {
        match self {
            Self::JoinStream(receiver) => receive(receiver).await,
            #[cfg(test)]
            Self::Join(_) => Err(kind_mismatch()),
            Self::Asof { .. } => Err(kind_mismatch()),
        }
    }

    pub(crate) async fn join_mask_chunk(&self) -> Result<PureMasksChunk> {
        match self {
            #[cfg(test)]
            Self::Join(receiver) => receive(receiver).await,
            Self::JoinStream(receiver) => match receive(receiver).await? {
                JoinIngressItem::Masks(chunk) => Ok(chunk),
                JoinIngressItem::CleanMicros(_) => Err(CalcFlowError::Internal {
                    message: "ingress admission producer mixed clean summary into mask stream"
                        .into(),
                }),
            },
            Self::Asof { .. } => Err(kind_mismatch()),
        }
    }

    pub(crate) async fn asof(&self) -> Result<AsofFacts> {
        match self {
            Self::Asof { receiver, facts } => {
                // Replay pressure can retry admission with the same context.
                // Immutable facts belong to the envelope, not to one attempt.
                if let Some(prepared) = facts.get() {
                    return Ok(*prepared);
                }
                let prepared = receive(receiver).await?;
                let _ = facts.set(prepared);
                Ok(prepared)
            }
            #[cfg(test)]
            Self::Join(_) => Err(kind_mismatch()),
            Self::JoinStream(_) => Err(kind_mismatch()),
        }
    }
}

async fn receive<T>(receiver: &Mutex<mpsc::Receiver<Result<T>>>) -> Result<T> {
    receiver.lock().await.recv().await.unwrap_or_else(|| {
        Err(CalcFlowError::Internal {
            message: "ingress admission producer closed before its facts arrived".into(),
        })
    })
}

fn kind_mismatch() -> CalcFlowError {
    CalcFlowError::Internal {
        message: "ingress admission facts do not match their operator".into(),
    }
}
