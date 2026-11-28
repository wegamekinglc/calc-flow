//! Python 01: order expressions, filtering, and two named outputs.
mod support;
use calc_flow::{
    Batch, ColumnExpr, CompileMode, CompileOptions, ExecutionOptions, InputOptions, NamedExpr,
    Program, Result, RunResult, TableExpr, UdfRegistry, arrow::datatypes::DataType, lit,
    table_input,
};
use std::collections::BTreeMap;
use support::{ExampleResult, i64_values, ints, strings, table};

fn gross_amount(source: &TableExpr) -> Result<ColumnExpr> {
    Ok(source.column("quantity")? * source.column("unit_price")?)
}

fn with_order_amounts(source: &TableExpr) -> Result<TableExpr> {
    let gross = gross_amount(source)?;
    let fee = gross.clone().cast(DataType::Float64)? / lit(10.0_f64)?;
    source.with_columns(vec![gross.alias("gross")?, fee.alias("fee")?])
}

fn select_order_value(source: &TableExpr, value: NamedExpr) -> Result<TableExpr> {
    source.select(vec![source.column("order_id")?.alias("order_id")?, value])
}

fn large_orders(source: &TableExpr) -> Result<TableExpr> {
    let enriched = with_order_amounts(source)?;
    let large = enriched.filter(enriched.column("gross")?.ge(lit(20_i64)?))?;
    select_order_value(&large, large.column("gross")?.alias("gross")?)
}

async fn execute(program: &Program, orders: Batch) -> Result<RunResult> {
    let udfs = UdfRegistry::new();
    let plan = program
        .compile_batch(&udfs.snapshot(), &CompileOptions::default())
        .await?;
    plan.execute(
        BTreeMap::from([("orders".into(), orders)]),
        ExecutionOptions::default(),
    )
    .await
}

async fn show_large_orders(source: &TableExpr, orders: Batch) -> ExampleResult {
    let filtered = Program::new(
        "large-orders",
        CompileMode::Batch,
        BTreeMap::from([("large".into(), large_orders(source)?)]),
    )?;
    let filtered_result = execute(&filtered, orders).await?;
    let large = std::slice::from_ref(&filtered_result.outputs["large"]);
    assert_eq!(i64_values(large, "gross"), [Some(30), Some(40)]);
    support::print(large)
}

fn order_outputs(source: &TableExpr) -> Result<Program> {
    let totals = select_order_value(source, gross_amount(source)?.alias("gross")?)?;
    let quantities = select_order_value(source, source.column("quantity")?.alias("quantity")?)?;
    Program::new(
        "order-outputs",
        CompileMode::Batch,
        BTreeMap::from([("totals".into(), totals), ("quantities".into(), quantities)]),
    )
}

async fn show_order_outputs(source: &TableExpr, orders: Batch) -> ExampleResult {
    let program = order_outputs(source)?;
    let result = execute(&program, orders).await?;
    assert_eq!(
        i64_values(std::slice::from_ref(&result.outputs["totals"]), "gross"),
        [Some(30), Some(12), Some(40)]
    );
    assert_eq!(
        i64_values(
            std::slice::from_ref(&result.outputs["quantities"]),
            "quantity",
        ),
        [Some(3), Some(1), Some(4)]
    );
    let output_names = ["totals", "quantities"];
    assert_eq!(result.outputs.len(), output_names.len());
    println!("named outputs: {output_names:?}");
    Ok(())
}

#[tokio::main]
async fn main() -> ExampleResult {
    let orders = table(vec![
        ("order_id", strings(&["A-100", "A-101", "A-102"])),
        ("quantity", ints(&[3, 1, 4])),
        ("unit_price", ints(&[10, 12, 10])),
    ]);
    let source = table_input(
        "orders",
        orders.table_payload()?.schema().clone(),
        InputOptions::default(),
    )?;
    show_large_orders(&source, orders.clone()).await?;
    show_order_outputs(&source, orders).await
}
