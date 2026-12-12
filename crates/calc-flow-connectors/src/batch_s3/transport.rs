mod multipart;

pub(super) use multipart::CompletionScope;

use std::time::Duration;

use async_trait::async_trait;
use calc_flow::Result;
use object_store::{
    ClientOptions,
    client::{
        HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService,
    },
};

use super::failure;

const TRANSPORT_BACKOFF: Duration = Duration::from_millis(50);

#[derive(Clone, Debug)]
pub(super) struct PinnedHttp {
    client: reqwest::Client,
    completion: Option<CompletionScope>,
}

impl PinnedHttp {
    pub(super) fn new(allow_http: bool) -> Result<Self> {
        reqwest::Client::builder()
            .https_only(!allow_http)
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .no_gzip()
            .no_brotli()
            .no_deflate()
            .no_zstd()
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map(|client| Self {
                client,
                completion: None,
            })
            .map_err(|_| failure("open", "could not configure the S3 HTTP client"))
    }

    pub(super) fn scoped_completion(mut self, scope: CompletionScope) -> Self {
        self.completion = Some(scope);
        self
    }
}

impl HttpConnector for PinnedHttp {
    fn connect(&self, _options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(self.clone()))
    }
}

#[async_trait]
impl HttpService for PinnedHttp {
    async fn call(&self, request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        if let Some(scope) = &self.completion {
            scope.check(&request)?;
        }
        if request.method().is_safe() {
            self.read(request).await
        } else {
            self.mutate(request).await
        }
    }
}

impl PinnedHttp {
    async fn mutate(&self, request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        let xml = multipart::has_xml_response(&request);
        let abort = multipart::is_abort(&request);
        let response = self.client.call(request).await?;
        if abort && response.status() == reqwest::StatusCode::NOT_FOUND {
            return multipart::settled_abort(response).await;
        }
        let response = status_or_body(response);
        if xml {
            multipart::bound_xml(response).await
        } else {
            Ok(response)
        }
    }

    async fn read(&self, request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        // The reqwest service returns as soon as headers arrive, so retry
        // only here, before object_store processes the status or body.
        let response = match self.client.call(request.clone()).await {
            Err(error) if retryable_transport(error.kind()) => {
                tokio::time::sleep(TRANSPORT_BACKOFF).await;
                self.client.call(request).await
            }
            response => response,
        }?;
        Ok(status_or_body(response))
    }
}

fn status_or_body(response: HttpResponse) -> HttpResponse {
    if response.status().is_success() {
        return response;
    }
    // The SDK would eagerly collect an unsuccessful response body. The
    // connector needs only its status, even when the body is incomplete.
    response.map(|_| bytes::Bytes::new().into())
}

fn retryable_transport(kind: HttpErrorKind) -> bool {
    matches!(
        kind,
        HttpErrorKind::Request
            | HttpErrorKind::Connect
            | HttpErrorKind::Interrupted
            | HttpErrorKind::Timeout
    )
}
