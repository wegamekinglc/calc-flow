# Single-lane projection follow-up

Compare main `1d1e6d549a9b35a470e9bdc9c52f8e35a389e894` with
`acd5dc0d5f0ce07362d780f2a8e8bc677e2d563a`. Reuse the original portable
release build of main. Allow 10–15 minutes separately for the new build,
using the same lockfile, LTO off and 16 codegen units.

Use the original ten million rows and the same three independent formulas.
Run the following cases in order without additional instrumentation.

1. Default `compute` exercises the single-lane decision that skips grouping
   when the formulas share only inputs.
2. Four-partition `compute` changes only `target_partitions` to check the
   retained parallel path through the same public API.
3. Compiled batch execution checks the original four-partition comparison
   after the evaluator refactoring, with diagnostics disabled as before.

Use the [original protocol](plan.md) with two fresh rounds per case, one
first call per worker and ten alternating AB/BA pairs per round. Check
schema, row order and exact result bits outside timing. Recompute each
paired verdict using the repository's 5% rule. Compare versions within a
case. Keep the original results separate. The three cases total 120 warm
calls and 12 first calls. Stop on unsuitable conditions or errors, with a
580-second soft limit and a 600-second total budget including startup,
fixtures, validation and cleanup. No retries or additional samples.

## Reproduction

Follow the [original build instructions](README.md#reproduction) in a clean
checkout. Set `out="$PWD/target/native-expr-recheck"` and use the candidate
revision above. Keep the main revision, isolated sites and environment
exports. Before the timeout command, prepare a private copy of the original
driver with this case list and a four-partition option.

```bash
cp "$art/recheck-plan.md" "$out/plan.md"
sed -e 's/HERE.parents\[3\]/HERE.parents[1]/' \
    -e 's|target/native-expr-pr|target/native-expr-recheck|' \
    -e 's/af023faf381550942a75c4e1c3dbae2ddeefc276/acd5dc0d5f0ce07362d780f2a8e8bc677e2d563a/' \
    -e 's/the five workloads/the three workloads/' \
    -e '/("chain", "shared"/,/("short", "projection"/c\
        ("compute", "outputs", 10_000_000),\
        ("compute_4", "outputs", 10_000_000),\
        ("batch", "outputs", 10_000_000),' \
    -e 's/api == "compute"/api != "batch"/' \
    -e 's/(5, 2, 10)/(3, 2, 10)/' "$art/measure.py" > "$out/measure.py"
sed -e '/^    if api == "compute":/i\
    if api == "compute_4":\
        runtime = cf.Runtime()\
        options = cf.RunOptions(datafusion=cf.DataFusionConfig(target_partitions=4))\
        return lambda: cf.compute(\
            table, build_outputs, runtime=runtime, options=options\
        ), expected' "$art/cases.py" > "$out/cases.py"
```

Run `timeout --kill-after=8s 600s "$PYO3_PYTHON" "$out/measure.py"`.
The driver writes to `target/native-expr-recheck/results`.
