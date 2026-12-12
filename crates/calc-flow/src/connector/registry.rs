//! The trusted connector registry and its plan-scoped immutable snapshot.
//!
//! Registration happens in trusted process-local code; compilation captures
//! a [`ConnectorRegistrySnapshot`] that later registrations cannot affect.
//! Projects select connectors by data-only identity, and factories resolve
//! exclusively through the snapshot.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;

use crate::connector::capability::{
    ConnectorDescriptor, ConnectorIdentity, ConnectorKind, FormatDescriptor, FormatIdentity,
    validate_connector_options,
};
use crate::connector::finite::{FiniteSinkFactory, FiniteSourceFactory};
use crate::connector::secret::SecretResolver;
use crate::continuous::{StreamSink, StreamSource, TransactionalStreamSink};
use crate::json::JsonMap;
use crate::{CalcFlowError, CompiledProjectSource, Result};

/// Opens source connectors for one registered identity.
#[async_trait]
pub trait ConnectorSourceFactory: Send + Sync {
    /// Formats and options for this direction, scoped from the shared registration.
    fn read_descriptor(&self) -> ConnectorDescriptor {
        self.descriptor().clone()
    }

    /// The data-only descriptor this factory registers.
    fn descriptor(&self) -> &ConnectorDescriptor;

    /// Returns whether a bound project source needs managed checkpoint storage.
    ///
    /// Factories opting in must provide an acknowledgement handle on their
    /// opened source. The project runner checks this requirement without I/O.
    fn requires_managed_checkpoints(&self, _options: &JsonMap) -> bool {
        false
    }

    /// Validates direction-specific options without opening external resources.
    ///
    /// # Errors
    ///
    /// Returns a safe configuration error before any connector side effect.
    fn validate(&self, options: &JsonMap) -> Result<()> {
        validate_connector_options(self.descriptor(), options)
    }

    /// Validates source configuration that depends on the project binding.
    ///
    /// `may_coalesce` indicates that input batching can change without
    /// changing the graph's relational or watermark semantics.
    ///
    /// # Errors
    /// Returns a configuration error without opening external resources.
    fn validate_project_source(
        &self,
        binding: &crate::ProjectSourceBinding,
        _may_coalesce: bool,
    ) -> Result<()> {
        self.validate(&binding.options)
    }

    /// Proves a fixed finite cut for this stream binding without I/O.
    ///
    /// For example, a factory can validate an immutable object version and
    /// return [`crate::SourceBoundedness::Bounded`]. Finite batch support,
    /// replay and a possible future EOF do not prove a fixed stream cut.
    /// The opened source must confirm any concrete declaration.
    ///
    /// # Errors
    /// Returns a configuration error if the binding cannot be validated.
    fn project_source_boundedness(
        &self,
        _binding: &crate::ProjectSourceBinding,
    ) -> Result<crate::SourceBoundedness> {
        Ok(crate::SourceBoundedness::Unknown)
    }

    /// Validates a reachable project's requested delivery for the source options.
    ///
    /// # Errors
    /// Returns a configuration error when the source mode cannot support the
    /// requested delivery guarantee.
    fn validate_source_delivery(
        &self,
        _options: &JsonMap,
        _requested: crate::DeliveryGuarantee,
    ) -> Result<()> {
        Ok(())
    }

    /// Derives source capability axes for the validated option set.
    ///
    /// # Errors
    ///
    /// Returns the same side-effect-free configuration errors as
    /// [`Self::validate`].
    fn capabilities(&self, options: &JsonMap) -> Result<crate::ConnectorCapabilities> {
        self.validate(options)?;
        Ok(self.descriptor().capabilities)
    }

    /// Opens one source connector.
    ///
    /// # Errors
    ///
    /// Returns a safe error that carries the connector identity and
    /// operation, preferably as [`crate::connector::ConnectorError`]; it must
    /// not include secret values, credentialed URLs, raw frames, or query
    /// bodies.
    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>>;

    /// Opens a source with access to its declared project schema.
    ///
    /// # Errors
    /// Returns a safe configuration or connector-open error.
    async fn open_project_source(
        &self,
        binding: &crate::ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        self.open(&binding.options, secrets).await
    }

    /// Opens a source from a validated project with its ingress capabilities.
    ///
    /// # Errors
    /// Returns a safe configuration or connector-open error.
    async fn open_compiled_project_source(
        &self,
        project: CompiledProjectSource<'_>,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        self.open_project_source(project.binding(), secrets).await
    }
}

/// Opens sink connectors for one registered identity.
#[async_trait]
pub trait ConnectorSinkFactory: Send + Sync {
    /// Formats and options for this direction, scoped from the shared registration.
    fn write_descriptor(&self) -> ConnectorDescriptor {
        self.descriptor().clone()
    }

    /// The data-only descriptor this factory registers.
    fn descriptor(&self) -> &ConnectorDescriptor;

    /// Validates direction-specific options without opening external resources.
    ///
    /// # Errors
    ///
    /// Returns a safe configuration error before any connector side effect.
    fn validate(&self, options: &JsonMap) -> Result<()> {
        validate_connector_options(self.descriptor(), options)
    }

    /// Derives sink capability axes for the validated option set.
    ///
    /// Connectors with mode-specific delivery semantics override this method;
    /// the descriptor remains the discoverable upper bound for the connector
    /// identity as a whole.
    ///
    /// # Errors
    ///
    /// Returns the same side-effect-free configuration errors as
    /// [`Self::validate`].
    fn capabilities(&self, options: &JsonMap) -> Result<crate::ConnectorCapabilities> {
        self.validate(options)?;
        Ok(self.descriptor().capabilities)
    }

    /// Opens one ordinary sink connector.
    ///
    /// # Errors
    ///
    /// Returns a safe error that carries the connector identity and
    /// operation, preferably as [`crate::connector::ConnectorError`]; it must
    /// not include secret values, credentialed URLs, raw frames, or query
    /// bodies.
    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>>;

    /// Opens one transactional sink connector when the implementation
    /// provides it.
    ///
    /// The default returns `None` for sinks whose descriptor already rules
    /// out exactly-once during delivery derivation.
    ///
    /// # Errors
    ///
    /// Returns a safe error when the transactional implementation fails to
    /// open.
    async fn open_transactional(
        &self,
        _options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Option<Box<dyn TransactionalStreamSink>>> {
        Ok(None)
    }
}

/// Trusted factories bound to one registered connector.
#[derive(Clone, Default)]
pub struct ConnectorFactories {
    /// Factory for the source direction, when registered.
    pub source: Option<Arc<dyn ConnectorSourceFactory>>,
    /// Factory for the sink direction, when registered.
    pub sink: Option<Arc<dyn ConnectorSinkFactory>>,
}

impl ConnectorFactories {
    /// Binds only a source factory.
    pub fn source_only(source: Arc<dyn ConnectorSourceFactory>) -> Self {
        Self {
            source: Some(source),
            sink: None,
        }
    }

    /// Binds only a sink factory.
    pub fn sink_only(sink: Arc<dyn ConnectorSinkFactory>) -> Self {
        Self {
            source: None,
            sink: Some(sink),
        }
    }

    /// Binds both directions.
    pub fn both(
        source: Arc<dyn ConnectorSourceFactory>,
        sink: Arc<dyn ConnectorSinkFactory>,
    ) -> Self {
        Self {
            source: Some(source),
            sink: Some(sink),
        }
    }
}

struct RegisteredConnector {
    source: Option<Arc<dyn ConnectorSourceFactory>>,
    sink: Option<Arc<dyn ConnectorSinkFactory>>,
}

/// Requires the declared kind to carry exactly its matching factories.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] naming the expected shape
/// when a factory is missing or an extra direction is supplied.
fn validate_factory_shape(kind: ConnectorKind, factories: &ConnectorFactories) -> Result<()> {
    let (wants_source, wants_sink, guidance) = match kind {
        ConnectorKind::Source => (
            true,
            false,
            "source-kind connector registers exactly one source factory",
        ),
        ConnectorKind::Sink => (
            false,
            true,
            "sink-kind connector registers exactly one sink factory",
        ),
        ConnectorKind::Both => (
            true,
            true,
            "both-kind connector registers source and sink factories",
        ),
    };
    if (factories.source.is_some(), factories.sink.is_some()) != (wants_source, wants_sink) {
        return Err(CalcFlowError::InvalidArgument {
            field: "factories".into(),
            message: guidance.into(),
        });
    }
    Ok(())
}

/// Requires every supplied factory to carry the registered identity.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] naming the offending
/// direction when a factory descriptor disagrees with the registration.
fn validate_factory_identities(
    descriptor: &ConnectorDescriptor,
    factories: &ConnectorFactories,
) -> Result<()> {
    for (direction, factory_identity) in [
        (
            "source",
            factories
                .source
                .as_deref()
                .map(|factory| &factory.descriptor().identity),
        ),
        (
            "sink",
            factories
                .sink
                .as_deref()
                .map(|factory| &factory.descriptor().identity),
        ),
    ] {
        if factory_identity.is_some_and(|identity| identity != &descriptor.identity) {
            return Err(CalcFlowError::InvalidArgument {
                field: "factories".into(),
                message: format!(
                    "{direction} factory descriptor identity does not match the registration"
                ),
            });
        }
    }
    Ok(())
}

/// The mutable trusted registry connectors register into.
#[derive(Default)]
pub struct ConnectorRegistry {
    connectors: BTreeMap<ConnectorIdentity, RegisteredConnector>,
    finite_sources: BTreeMap<ConnectorIdentity, Arc<dyn FiniteSourceFactory>>,
    finite_sinks: BTreeMap<ConnectorIdentity, Arc<dyn FiniteSinkFactory>>,
    formats: BTreeMap<FormatIdentity, FormatDescriptor>,
    registered_secret_resolver: Option<Arc<dyn SecretResolver>>,
}

impl std::fmt::Debug for ConnectorRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConnectorRegistry")
            .field(
                "connectors",
                &self
                    .connectors
                    .keys()
                    .map(|identity| {
                        format!(
                            "{}/{}/{}",
                            identity.provider, identity.name, identity.version
                        )
                    })
                    .collect::<Vec<String>>(),
            )
            .field("finite_sources", &self.finite_sources.keys())
            .field("finite_sinks", &self.finite_sinks.keys())
            .field(
                "formats",
                &self
                    .formats
                    .keys()
                    .map(|identity| format!("{}/{}", identity.name, identity.version))
                    .collect::<Vec<String>>(),
            )
            .field(
                "registered_secret_resolver",
                &self.registered_secret_resolver.is_some(),
            )
            .finish()
    }
}

impl ConnectorRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers one connector with its trusted factories.
    ///
    /// Registration is atomic: an occupied `(provider, name)` slot —
    /// including the same identity or a different version label — a
    /// kind/factory shape mismatch, or a factory descriptor disagreeing
    /// with the registered identity leaves the registry unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Conflict`] when the connector slot is
    /// already occupied and [`CalcFlowError::InvalidArgument`] when the
    /// declared kind does not carry exactly its matching factories or a
    /// factory carries a different identity.
    pub fn register_connector(
        &mut self,
        descriptor: ConnectorDescriptor,
        factories: ConnectorFactories,
    ) -> Result<()> {
        if let Some(occupied) = self.occupied_connector_slot(&descriptor.identity) {
            return Err(CalcFlowError::Conflict {
                resource: "connector".into(),
                key: occupied,
            });
        }
        self.validate_finite_slot(&descriptor.identity)?;
        validate_factory_shape(descriptor.kind, &factories)?;
        validate_factory_identities(&descriptor, &factories)?;
        self.connectors.insert(
            descriptor.identity,
            RegisteredConnector {
                source: factories.source,
                sink: factories.sink,
            },
        );
        Ok(())
    }

    fn occupied_connector_slot(&self, identity: &ConnectorIdentity) -> Option<String> {
        self.connectors
            .keys()
            .find(|registered| {
                registered.provider == identity.provider && registered.name == identity.name
            })
            .map(ConnectorIdentity::to_string)
    }

    /// Registers a finite source for one connector identity.
    ///
    /// A matching stream factory may be registered independently.
    /// # Errors
    /// Returns a conflict when this direction is registered or another version
    /// occupies the connector slot, or an invalid argument for a sink descriptor.
    pub fn register_finite_source(&mut self, factory: Arc<dyn FiniteSourceFactory>) -> Result<()> {
        let descriptor = factory.descriptor();
        let identity = &descriptor.identity;
        if descriptor.kind == ConnectorKind::Sink {
            return Err(invalid_finite_direction("source"));
        }
        self.validate_finite_slot(identity)?;
        if self.finite_sources.contains_key(identity) {
            return Err(finite_conflict("finite source connector", identity));
        }
        self.finite_sources.insert(identity.clone(), factory);
        Ok(())
    }

    /// Registers a finite sink for one connector identity.
    ///
    /// A matching stream factory may be registered independently.
    /// # Errors
    /// Returns a conflict when this direction is registered or another version
    /// occupies the connector slot, or an invalid argument for a source descriptor.
    pub fn register_finite_sink(&mut self, factory: Arc<dyn FiniteSinkFactory>) -> Result<()> {
        let descriptor = factory.descriptor();
        let identity = &descriptor.identity;
        if descriptor.kind == ConnectorKind::Source {
            return Err(invalid_finite_direction("sink"));
        }
        self.validate_finite_slot(identity)?;
        if self.finite_sinks.contains_key(identity) {
            return Err(finite_conflict("finite sink connector", identity));
        }
        self.finite_sinks.insert(identity.clone(), factory);
        Ok(())
    }

    fn validate_finite_slot(&self, identity: &ConnectorIdentity) -> Result<()> {
        let occupied = self
            .connectors
            .keys()
            .chain(self.finite_sources.keys())
            .chain(self.finite_sinks.keys())
            .find(|registered| {
                registered.provider == identity.provider
                    && registered.name == identity.name
                    && registered.version != identity.version
            });
        if let Some(occupied) = occupied {
            return Err(finite_conflict("connector", occupied));
        }
        Ok(())
    }

    /// Registers one format codec descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Conflict`] for a duplicate identity.
    pub fn register_format(&mut self, descriptor: FormatDescriptor) -> Result<()> {
        if self.formats.contains_key(&descriptor.identity) {
            let identity = &descriptor.identity;
            return Err(CalcFlowError::Conflict {
                resource: "format".into(),
                key: format!("{}/{}", identity.name, identity.version),
            });
        }
        self.formats.insert(descriptor.identity.clone(), descriptor);
        Ok(())
    }

    /// Registers the trusted resolver used by `registered` secret references.
    ///
    /// The resolver itself is captured by registry snapshots and never enters
    /// project serialization or fingerprints.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Conflict`] when a resolver is already
    /// registered.
    pub fn register_secret_resolver(&mut self, resolver: Arc<dyn SecretResolver>) -> Result<()> {
        if self.registered_secret_resolver.is_some() {
            return Err(CalcFlowError::Conflict {
                resource: "secret resolver".into(),
                key: "registered".into(),
            });
        }
        self.registered_secret_resolver = Some(resolver);
        Ok(())
    }

    /// Captures the immutable plan-scoped snapshot.
    pub fn snapshot(&self) -> ConnectorRegistrySnapshot {
        ConnectorRegistrySnapshot {
            connectors: Arc::new(
                self.connectors
                    .iter()
                    .map(|(identity, registered)| {
                        (
                            identity.clone(),
                            SnapshotConnector {
                                source: registered.source.clone(),
                                sink: registered.sink.clone(),
                            },
                        )
                    })
                    .collect(),
            ),
            finite_sources: Arc::new(self.finite_sources.clone()),
            finite_sinks: Arc::new(self.finite_sinks.clone()),
            formats: Arc::new(self.formats.clone()),
            registered_secret_resolver: self.registered_secret_resolver.clone(),
        }
    }
}

fn invalid_finite_direction(direction: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "connector.kind".into(),
        message: format!("finite {direction} factory requires a matching descriptor direction"),
    }
}

fn finite_conflict(resource: &str, identity: &ConnectorIdentity) -> CalcFlowError {
    CalcFlowError::Conflict {
        resource: resource.into(),
        key: identity.to_string(),
    }
}

struct SnapshotConnector {
    source: Option<Arc<dyn ConnectorSourceFactory>>,
    sink: Option<Arc<dyn ConnectorSinkFactory>>,
}

type SnapshotConnectorMap = Arc<BTreeMap<ConnectorIdentity, SnapshotConnector>>;

/// The immutable registry view a compiled plan captures.
///
/// Registrations made after capture are invisible to the snapshot.
#[derive(Clone)]
pub struct ConnectorRegistrySnapshot {
    connectors: SnapshotConnectorMap,
    finite_sources: Arc<BTreeMap<ConnectorIdentity, Arc<dyn FiniteSourceFactory>>>,
    finite_sinks: Arc<BTreeMap<ConnectorIdentity, Arc<dyn FiniteSinkFactory>>>,
    formats: Arc<BTreeMap<FormatIdentity, FormatDescriptor>>,
    registered_secret_resolver: Option<Arc<dyn SecretResolver>>,
}

impl ConnectorRegistrySnapshot {
    pub(crate) fn registered_secret_resolver(&self) -> Option<Arc<dyn SecretResolver>> {
        self.registered_secret_resolver.clone()
    }

    /// Resolves the source factory for one identity.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::NotFound`] naming the identity when no
    /// registered source matches, before any construction side effect.
    pub fn resolve_source(
        &self,
        identity: &ConnectorIdentity,
    ) -> Result<Arc<dyn ConnectorSourceFactory>> {
        self.connectors
            .get(identity)
            .and_then(|connector| connector.source.clone())
            .ok_or_else(|| CalcFlowError::NotFound {
                resource: "connector".into(),
                key: format!(
                    "{}/{}/{}",
                    identity.provider, identity.name, identity.version
                ),
            })
    }

    /// Resolves the sink factory for one identity.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::NotFound`] naming the identity when no
    /// registered sink matches, before any construction side effect.
    pub fn resolve_sink(
        &self,
        identity: &ConnectorIdentity,
    ) -> Result<Arc<dyn ConnectorSinkFactory>> {
        self.connectors
            .get(identity)
            .and_then(|connector| connector.sink.clone())
            .ok_or_else(|| CalcFlowError::NotFound {
                resource: "connector".into(),
                key: format!(
                    "{}/{}/{}",
                    identity.provider, identity.name, identity.version
                ),
            })
    }

    /// Resolves one registered finite source without opening it.
    /// # Errors
    /// Returns a not-found error when this identity lacks a finite source.
    pub fn resolve_finite_source(
        &self,
        identity: &ConnectorIdentity,
    ) -> Result<Arc<dyn FiniteSourceFactory>> {
        self.finite_sources
            .get(identity)
            .cloned()
            .ok_or_else(|| CalcFlowError::NotFound {
                resource: "finite source connector".into(),
                key: identity.to_string(),
            })
    }

    /// Resolves one registered finite sink without opening it.
    /// # Errors
    /// Returns a not-found error when this identity lacks a finite sink.
    pub fn resolve_finite_sink(
        &self,
        identity: &ConnectorIdentity,
    ) -> Result<Arc<dyn FiniteSinkFactory>> {
        self.finite_sinks
            .get(identity)
            .cloned()
            .ok_or_else(|| CalcFlowError::NotFound {
                resource: "finite sink connector".into(),
                key: identity.to_string(),
            })
    }

    /// Lists identities with finite factories in deterministic order.
    pub fn finite_identities(&self) -> Vec<ConnectorIdentity> {
        self.finite_sources
            .keys()
            .chain(self.finite_sinks.keys())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Resolves one format descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::NotFound`] naming the identity when the
    /// format was not registered.
    pub fn resolve_format(&self, identity: &FormatIdentity) -> Result<FormatDescriptor> {
        self.formats
            .get(identity)
            .cloned()
            .ok_or_else(|| CalcFlowError::NotFound {
                resource: "format".into(),
                key: format!("{}/{}", identity.name, identity.version),
            })
    }

    /// Lists registered connector identities in deterministic order.
    pub fn identities(&self) -> Vec<ConnectorIdentity> {
        self.connectors.keys().cloned().collect()
    }

    /// Lists registered format identities in deterministic order.
    pub fn format_identities(&self) -> Vec<FormatIdentity> {
        self.formats.keys().cloned().collect()
    }
}
