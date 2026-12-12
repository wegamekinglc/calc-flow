//! Factories for a single finite batch run.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::{catalog::TableProvider, physical_plan::SendableRecordBatchStream};
use serde::Serialize;

use crate::{
    CalcFlowError, CancellationToken, ConnectorDescriptor, ProjectSinkBinding,
    ProjectSourceBinding, Result, SecretResolver,
};

/// The provider and snapshot evidence produced by one source open.
pub struct OpenedFiniteSource {
    /// `DataFusion` provider owned by this run.
    pub provider: Arc<dyn TableProvider>,
    /// Optional connector-defined identity of the opened input contents.
    pub snapshot: Option<String>,
}

/// Validates and opens a source for one finite scan.
#[async_trait]
pub trait FiniteSourceFactory: Send + Sync {
    /// Whether every successful open identifies the local input snapshot.
    fn provides_local_snapshot(&self) -> bool {
        false
    }

    /// Describes the registered connector and its options.
    fn descriptor(&self) -> &ConnectorDescriptor;

    /// Validates plain project data without opening the source.
    ///
    /// # Errors
    /// Returns a configuration error for an invalid source binding.
    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()>;

    /// Opens a provider scoped to one run.
    ///
    /// # Errors
    /// Returns an error for invalid configuration or source acquisition.
    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource>;
}

/// Validates and publishes the output of one finite run.
#[async_trait]
pub trait FiniteSinkFactory: Send + Sync {
    /// Whether publication requires an input snapshot from a local file.
    fn requires_local_snapshot(&self) -> bool {
        false
    }

    /// Describes the registered connector and its options.
    fn descriptor(&self) -> &ConnectorDescriptor;

    /// Validates plain project data without opening the sink.
    ///
    /// # Errors
    /// Returns a configuration error for an invalid sink binding.
    fn validate(&self, binding: &ProjectSinkBinding) -> Result<()>;

    /// Consumes the result and returns a receipt after publication.
    ///
    /// # Errors
    /// Returns an error for cancellation, an invalid result, or publication failure.
    async fn write(
        &self,
        binding: &ProjectSinkBinding,
        secrets: &dyn SecretResolver,
        stream: SendableRecordBatchStream,
        context: &FiniteWriteContext<'_>,
    ) -> Result<FiniteWriteReceipt>;

    /// Verifies a previously published result without starting a new scan.
    ///
    /// # Errors
    /// Returns an error when verification is unsupported or cannot establish a match.
    async fn verify(
        &self,
        _binding: &ProjectSinkBinding,
        _secrets: &dyn SecretResolver,
        _operation_id: &str,
        _plan_fingerprint: &str,
    ) -> Result<FiniteWriteReceipt> {
        Err(CalcFlowError::InvalidArgument {
            field: "sink".into(),
            message: "the connector does not support publication verification".into(),
        })
    }
}

/// Identity, source binding, and cancellation for one finite publication.
pub struct FiniteWriteContext<'a> {
    /// Caller-supplied publication identity.
    pub operation_id: &'a str,
    /// Canonical fingerprint of the bound project.
    pub plan_fingerprint: &'a str,
    /// Data-only binding of the input read by this run.
    pub source: &'a ProjectSourceBinding,
    /// Snapshot identity obtained from the provider used to run the query.
    pub source_snapshot: Option<&'a str>,
    /// Cancellation of the pending write.
    pub cancellation: &'a CancellationToken,
    /// Monotonic deadline for beginning publication.
    pub deadline: Option<tokio::time::Instant>,
}

/// Receipt for the externally published output of a finite run.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FiniteWriteReceipt {
    /// Caller-supplied publication identity.
    pub operation_id: String,
    /// Physical name of the graph output.
    pub binding: String,
    /// Connector-specific published target.
    pub target: String,
    /// Number of rows visible at the target.
    pub rows: u64,
    /// Size of the published output.
    pub bytes: u64,
    /// Connector-specific digest of the logical output.
    pub content_digest: String,
}
