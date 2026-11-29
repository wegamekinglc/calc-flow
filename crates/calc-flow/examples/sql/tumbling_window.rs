#[allow(dead_code)]
#[path = "../support/paired.rs"]
mod paired;

#[tokio::main]
async fn main() -> paired::ExampleResult {
    paired::batch(paired::tumbling_window()?).await
}
