#[allow(dead_code)]
#[path = "../support/paired.rs"]
mod paired;

#[tokio::main]
async fn main() -> paired::ExampleResult {
    paired::stream(paired::tumbling_window()?).await
}
