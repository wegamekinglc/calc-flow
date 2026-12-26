# P0 and P1 pull request measurement plan

Compare main `1d1e6d549a9b35a470e9bdc9c52f8e35a389e894` with
`af023faf381550942a75c4e1c3dbae2ddeefc276` in the same portable release
profile. Reuse the locked PyO3 builds with LTO off and 16 codegen units.
The original build estimate was 12–20 minutes combined. The actual Cargo
times were 9m27s and 12m21s. No build is needed for this report.

The earlier run stopped during the third workload due to host memory
pressure. Preserve its results separately. For the requested complete PR
report, measure all five cases once in a fresh run. Never pool samples from
different runs. Keep the original inputs and sample counts.

1. **Chain** runs 500,000 rows from one Arrow batch through three compiled
   stages. P0 can prevent a full retry when projected slices share memory.
2. **Batch** uses a reused compiled plan with 10,000,000 rows and three
   arithmetic outputs to check P1 including allocation and conversion to Arrow.
3. **Compute** uses the same ten million rows and formulas through the public
   API with one Runtime per worker, including declaration and planning.
4. **SCE05** returns all 20 mixed expressions and sequence on 1,000,000 rows
   to check the benefit when only some outputs qualify for P1.
5. **Short** runs the existing 100,000-row projection from batch expression
   parity as a control for work outside the new grouping path.

Use the repository's paired workers pinned to four idle physical cores.
Each case has two independent rounds. Each worker makes one first call
before ten alternating AB/BA pairs per round. That gives 200 timed calls and
20 first calls overall. Use the maintained 5% per-case decision rule.
Report first calls, CPU time and process peak RSS separately. Check values,
types and ordering outside the measured region. Keep environment and module
identities, both rounds and all observations. No aggregate verdict.

Allow 600 seconds including startup, preparation, warmups, checks and
cleanup, with a soft stop at 580 seconds. Stop on errors or unsuitable
conditions. Do not retry or expand the sample count. Record memory pressure
and available memory for each case. Streaming and dynamic code generation
are outside this change.
