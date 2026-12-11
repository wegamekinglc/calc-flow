use std::collections::BTreeSet;

use arrow::datatypes::SchemaRef;
use calc_flow::{
    JsonMap, ProjectSourceBinding, Result, SecretReference, SecretResolver, SecretResolverKind,
};
use object_store::RetryConfig;
use object_store::aws::{AmazonS3, AmazonS3Builder, S3ConditionalPut};
use object_store::path::Path;
use url::{Host, Url};

use super::{failure, invalid, transport::PinnedHttp};
use crate::arrow_schema::schema_from_spec;
use crate::batch_parquet::{
    DEFAULT_BATCH_BYTES, DEFAULT_BATCH_ROWS, MAX_BYTE_LIMIT, MAX_ROW_LIMIT, bounded_option,
};
use crate::options::required_str;

pub(super) const REQUIRED_SECRETS: [&str; 2] = ["access_key_id", "secret_access_key"];
pub(super) const SESSION_TOKEN: &str = "session_token";
pub(super) const OPTIONS: [(&str, &str); 7] = [
    ("bucket", "string"),
    ("key", "string"),
    ("version_id", "string"),
    ("region", "string"),
    ("endpoint", "string"),
    ("max_batch_rows", "u64"),
    ("max_batch_bytes", "u64"),
];

pub(super) struct Options {
    pub(super) schema: SchemaRef,
    pub(super) object: Locator,
    pub(super) batch_rows: usize,
    pub(super) batch_bytes: usize,
}

pub(super) struct Locator {
    origin: Origin,
    pub(super) key: Path,
    pub(super) version: String,
}

pub(super) struct Origin {
    bucket: String,
    region: String,
    endpoint: Option<Url>,
}

impl Options {
    pub(super) fn parse(binding: &ProjectSourceBinding) -> Result<Self> {
        validate_options(binding)?;
        let fields = &binding.options;
        validate_schema(binding)?;
        Ok(Self {
            schema: schema_from_spec(&binding.schema)?,
            object: Locator::parse(fields)?,
            batch_rows: bounded_option(
                fields,
                "max_batch_rows",
                DEFAULT_BATCH_ROWS,
                MAX_ROW_LIMIT,
            )?,
            batch_bytes: bounded_option(
                fields,
                "max_batch_bytes",
                DEFAULT_BATCH_BYTES,
                MAX_BYTE_LIMIT,
            )?,
        })
    }
}

fn validate_options(binding: &ProjectSourceBinding) -> Result<()> {
    if !binding
        .format
        .as_ref()
        .is_some_and(|format| format.name == "parquet" && format.version == "1")
    {
        return Err(invalid("format", "S3 bindings require parquet/1"));
    }
    let fields = &binding.options;
    if let Some(name) = fields
        .keys()
        .find(|name| !OPTIONS.iter().any(|(allowed, _)| name == allowed))
    {
        return Err(invalid(name, "unsupported S3 option"));
    }
    Ok(())
}

fn validate_schema(binding: &ProjectSourceBinding) -> Result<()> {
    if binding.schema.is_empty() {
        return Err(invalid(
            "schema",
            "S3 Parquet requires a declared input schema",
        ));
    }
    let unique = binding
        .schema
        .iter()
        .map(|field| &field.name)
        .collect::<BTreeSet<_>>();
    if unique.len() != binding.schema.len() {
        return Err(invalid("schema", "schema field names must be unique"));
    }
    Ok(())
}

impl Locator {
    fn parse(options: &JsonMap) -> Result<Self> {
        Ok(Self {
            origin: Origin::parse(options)?,
            key: key(options)?,
            version: version(options)?.into(),
        })
    }

    pub(super) fn origin(&self) -> (&str, &str, Option<&str>) {
        self.origin.identity()
    }

    pub(super) fn client(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<AmazonS3> {
        self.origin
            .client(secrets, binding.secrets.contains_key(SESSION_TOKEN))
    }
}

impl Origin {
    pub(super) fn parse(options: &JsonMap) -> Result<Self> {
        let endpoint = options
            .get("endpoint")
            .map(|_| endpoint(options))
            .transpose()?;
        Ok(Self {
            bucket: bucket(options)?.into(),
            endpoint,
            region: region(options)?.into(),
        })
    }

    pub(super) fn identity(&self) -> (&str, &str, Option<&str>) {
        (
            &self.bucket,
            &self.region,
            self.endpoint.as_ref().map(Url::as_str),
        )
    }

    pub(super) fn client(
        &self,
        secrets: &dyn SecretResolver,
        session_token: bool,
    ) -> Result<AmazonS3> {
        let (builder, transport) = self.builder(secrets, session_token)?;
        builder
            .with_http_connector(transport)
            .build()
            .map_err(|_| failure("open", "could not configure the S3 client"))
    }

    pub(super) fn builder(
        &self,
        secrets: &dyn SecretResolver,
        session_token: bool,
    ) -> Result<(AmazonS3Builder, PinnedHttp)> {
        let [access, secret] = REQUIRED_SECRETS;
        let allow_http = self
            .endpoint
            .as_ref()
            .is_some_and(|url| url.scheme() == "http");
        let mut builder = AmazonS3Builder::new()
            .with_bucket_name(&self.bucket)
            .with_region(&self.region)
            .with_access_key_id(credential(secrets, access)?)
            .with_secret_access_key(credential(secrets, secret)?)
            // A resumed HTTP body bypasses our version and length checks.
            .with_retry(RetryConfig {
                max_retries: 0,
                ..RetryConfig::default()
            })
            .with_conditional_put(S3ConditionalPut::ETagMatch)
            .with_allow_http(allow_http);
        if session_token {
            builder = builder.with_token(credential(secrets, SESSION_TOKEN)?);
        }
        if let Some(endpoint) = &self.endpoint {
            builder = builder.with_endpoint(endpoint.as_str());
        }
        Ok((builder, PinnedHttp::new(allow_http)?))
    }
}

fn region(options: &JsonMap) -> Result<&str> {
    let region = if options.contains_key("region") {
        required_str(options, "region")?
    } else {
        "us-east-1"
    };
    if region.is_empty()
        || !region
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(invalid("region", "expected an S3 region name"));
    }
    Ok(region)
}

fn credential(secrets: &dyn SecretResolver, slot: &str) -> Result<String> {
    let reference = SecretReference::new(SecretResolverKind::Registered, slot)?;
    let secret = secrets.resolve(&reference).map_err(|_| {
        failure(
            "open",
            format!("could not resolve S3 credential slot {slot}"),
        )
    })?;
    let value = std::str::from_utf8(secret.expose())
        .map_err(|_| failure("open", format!("S3 credential slot {slot} requires UTF-8")))?;
    if value.is_empty() {
        return Err(failure(
            "open",
            format!("S3 credential slot {slot} is empty"),
        ));
    }
    Ok(value.into())
}

fn bucket(options: &JsonMap) -> Result<&str> {
    let value = required_str(options, "bucket")?;
    if !(3..=63).contains(&value.len()) || !valid_bucket(value) {
        return Err(invalid("bucket", "expected an S3 bucket name"));
    }
    Ok(value)
}

fn valid_bucket(value: &str) -> bool {
    value.split('.').all(|part| {
        let base = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
        part.bytes().next().is_some_and(base)
            && part.bytes().last().is_some_and(base)
            && part.bytes().all(|byte| base(byte) || byte == b'-')
    })
}

fn key(options: &JsonMap) -> Result<Path> {
    let key = required_str(options, "key")?;
    let invalid_key = || {
        invalid(
            "key",
            "expected one exact S3 object key of at most 1024 bytes",
        )
    };
    let path = Path::parse(key).map_err(|_| invalid_key())?;
    if key.is_empty() || key.len() > 1024 || path.as_ref() != key {
        return Err(invalid_key());
    }
    Ok(path)
}

fn version(options: &JsonMap) -> Result<&str> {
    let id = required_str(options, "version_id")?;
    if id.is_empty() || id.len() > 1024 || id == "null" || id.chars().any(char::is_whitespace) {
        return Err(invalid(
            "version_id",
            "expected a non-null immutable S3 version ID",
        ));
    }
    Ok(id)
}

fn endpoint(options: &JsonMap) -> Result<Url> {
    let invalid_endpoint = || {
        invalid(
            "endpoint",
            "expected an HTTPS origin or a loopback HTTP origin",
        )
    };
    let value = Url::parse(required_str(options, "endpoint")?).map_err(|_| invalid_endpoint())?;
    if !valid_origin(&value) || !secure_origin(&value) {
        return Err(invalid_endpoint());
    }
    Ok(value)
}

fn valid_origin(url: &Url) -> bool {
    url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && url.fragment().is_none()
}

fn secure_origin(url: &Url) -> bool {
    match (url.scheme(), url.host()) {
        ("https", _) | ("http", Some(Host::Domain("localhost"))) => true,
        ("http", Some(Host::Ipv4(ip))) => ip.is_loopback(),
        ("http", Some(Host::Ipv6(ip))) => ip.is_loopback(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use calc_flow::{CalcFlowError, SecretHandle};

    use super::*;

    struct FailingResolver;

    impl SecretResolver for FailingResolver {
        fn resolve(&self, _reference: &SecretReference) -> Result<SecretHandle> {
            Err(CalcFlowError::InvalidArgument {
                field: "provider".into(),
                message: "opaque resolver payload".into(),
            })
        }
    }

    #[test]
    fn test_credential_resolution_reports_only_the_connector_slot() {
        let error = credential(&FailingResolver, "secret_access_key")
            .unwrap_err()
            .to_string();
        assert!(error.contains("could not resolve S3 credential slot secret_access_key"));
        assert!(!error.contains("opaque resolver payload"));
    }
}
