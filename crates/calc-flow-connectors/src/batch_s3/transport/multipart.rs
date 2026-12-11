use std::{borrow::Cow, io};

use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use object_store::{
    client::{HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpResponseBody},
    path::Path,
};
use reqwest::{
    Method, StatusCode,
    header::{AUTHORIZATION, IF_NONE_MATCH},
};
use serde::Deserialize;
use url::form_urlencoded;

const MAX_CONTROL_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug)]
pub(in crate::batch_s3) struct CompletionScope {
    path: String,
    upload_id: String,
}

impl CompletionScope {
    pub(in crate::batch_s3) fn new(bucket: &str, key: &Path, upload_id: &str) -> Self {
        Self {
            path: format!("{bucket}/{}", key.as_ref()),
            upload_id: upload_id.to_owned(),
        }
    }

    pub(super) fn check(&self, request: &HttpRequest) -> Result<(), HttpError> {
        let upload = control_query(request, &Method::POST, "uploadId");
        let target = Path::from_url_path(request.uri().path());
        if upload.as_deref() != Some(self.upload_id.as_str())
            || !target.is_ok_and(|path| path.as_ref() == self.path)
            || !signed_create_precondition(request)
        {
            return Err(protocol_error(
                "S3 completion does not match its signed create-only upload",
            ));
        }
        Ok(())
    }
}

fn signed_create_precondition(request: &HttpRequest) -> bool {
    let signed = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|header| header.to_str().ok())
        .and_then(|value| value.split_once("SignedHeaders="))
        .and_then(|(_, value)| value.split(',').next());
    request
        .headers()
        .get(IF_NONE_MATCH)
        .is_some_and(|value| value == "*")
        && signed.is_some_and(|headers| headers.split(';').any(|name| name == "if-none-match"))
}

fn control_query<'a>(request: &'a HttpRequest, method: &Method, key: &str) -> Option<Cow<'a, str>> {
    if request.method() != method {
        return None;
    }
    let mut pairs = form_urlencoded::parse(request.uri().query()?.as_bytes());
    let (name, value) = pairs.next()?;
    (name == key && pairs.next().is_none()).then_some(value)
}

pub(super) fn has_xml_response(request: &HttpRequest) -> bool {
    control_query(request, &Method::POST, "uploads").is_some()
        || control_query(request, &Method::POST, "uploadId").is_some()
}

pub(super) async fn bound_xml(response: HttpResponse) -> Result<HttpResponse, HttpError> {
    if !response.status().is_success() {
        return Ok(response);
    }
    let (parts, body) = response.into_parts();
    Ok(HttpResponse::from_parts(
        parts,
        collect_control(body).await?.into(),
    ))
}

pub(super) fn is_abort(request: &HttpRequest) -> bool {
    control_query(request, &Method::DELETE, "uploadId").is_some_and(|id| !id.is_empty())
}

pub(super) async fn settled_abort(response: HttpResponse) -> Result<HttpResponse, HttpError> {
    let (parts, body) = response.into_parts();
    let body = collect_control(body).await?;
    if no_such_upload(&body) {
        // The service explicitly confirms that this upload ID is gone.
        // Report cleanup success without treating any other 404 as settled.
        let mut settled = HttpResponse::new(Bytes::new().into());
        *settled.status_mut() = StatusCode::NO_CONTENT;
        Ok(settled)
    } else {
        Ok(HttpResponse::from_parts(parts, Bytes::new().into()))
    }
}

#[derive(Deserialize)]
struct AbortError {
    #[serde(rename = "Code")]
    code: String,
}

fn no_such_upload(bytes: &[u8]) -> bool {
    let mut reader = quick_xml::Reader::from_reader(bytes);
    reader.config_mut().trim_text(true);
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Decl(_) | quick_xml::events::Event::Comment(_)) => {}
            Ok(quick_xml::events::Event::Start(root)) if root.local_name().as_ref() == b"Error" => {
                break;
            }
            _ => return false,
        }
    }
    let mut deserializer = quick_xml::de::Deserializer::from_reader(bytes);
    AbortError::deserialize(&mut deserializer)
        .is_ok_and(|error| error.code == "NoSuchUpload" && deserializer.is_empty())
}

async fn collect_control(body: HttpResponseBody) -> Result<Bytes, HttpError> {
    let mut stream = body.bytes_stream();
    let mut output = BytesMut::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if chunk.len() > MAX_CONTROL_BYTES - output.len() {
            return Err(protocol_error(
                "S3 multipart control response exceeds 64 KiB",
            ));
        }
        output.extend_from_slice(&chunk);
    }
    Ok(output.freeze())
}

fn protocol_error(message: &'static str) -> HttpError {
    HttpError::new(HttpErrorKind::Decode, io::Error::other(message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::client::HttpRequestBody;

    fn request(method: Method, target: &str, signed: &str) -> HttpRequest {
        let mut request = HttpRequest::new(HttpRequestBody::empty());
        *request.uri_mut() = target.parse().unwrap();
        *request.method_mut() = method;
        request
            .headers_mut()
            .insert(IF_NONE_MATCH, "*".parse().unwrap());
        let authorization = format!(
            "AWS4-HMAC-SHA256 Credential=fixture, SignedHeaders={signed}, Signature=fixture"
        );
        request
            .headers_mut()
            .insert(AUTHORIZATION, authorization.parse().unwrap());
        request
    }

    #[test]
    fn test_completion_scope_requires_exact_path_upload_and_signed_condition() {
        let scope = CompletionScope::new("bucket", &Path::from("prefix/file.parquet"), "id+test");
        let target = "http://localhost/bucket/prefix/file.parquet?uploadId=id%2Btest";
        let signed = "host;if-none-match;x-amz-date";
        assert!(scope.check(&request(Method::POST, target, signed)).is_ok());
        for wrong in [
            "http://localhost/bucket/prefix/other.parquet?uploadId=id%2Btest",
            "http://localhost/other/prefix/file.parquet?uploadId=id%2Btest",
            "http://localhost/bucket/prefix/file.parquet?uploadId=other",
            "http://localhost/bucket/prefix/file.parquet?uploadId=id%2Btest&partNumber=2",
        ] {
            assert!(scope.check(&request(Method::POST, wrong, signed)).is_err());
        }
        assert!(
            scope
                .check(&request(Method::POST, target, "host;x-amz-date"))
                .is_err()
        );
        assert!(
            scope
                .check(&request(Method::DELETE, target, signed))
                .is_err()
        );
    }

    #[test]
    fn test_only_the_s3_error_code_proves_a_missing_upload() {
        assert!(no_such_upload(br#"<?xml version="1.0"?><Error><Code>NoSuchUpload</Code><Message>gone</Message></Error>"#));
        for body in [
            b"" as &[u8],
            b"<Error><Code>NoSuchBucket</Code></Error>",
            b"<Other><Code>NoSuchUpload</Code></Other>",
            b"<Error><Message><![CDATA[<Code>NoSuchUpload</Code>]]></Message></Error>",
            b"<Error><Code>NoSuchBucket</Code><Code>NoSuchUpload</Code></Error>",
            b"<Error><Code>NoSuchUpload</Code></Error><Other/>",
        ] {
            assert!(!no_such_upload(body));
        }
    }

    #[tokio::test]
    async fn test_multipart_xml_reader_rejects_an_oversized_body() {
        let response = HttpResponse::new(vec![0u8; MAX_CONTROL_BYTES + 1].into());
        let result = bound_xml(response).await.unwrap_err();
        assert_eq!(result.kind(), HttpErrorKind::Decode);
    }
}
