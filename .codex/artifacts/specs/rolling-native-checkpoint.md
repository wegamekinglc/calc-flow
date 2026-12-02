# Rolling native-page checkpoints

Source. Checkpoint development plan approved on 2026-12-02. Baseline
`main` at `31e9e59b`. This slice applies the existing
[checkpoint v4 state-table contract](checkpoint-v4.md#3-state-table-and-page-contract)
through the [managed Runner](../../../docs/introduction.md#choose-how-to-declare-and-execute-a-calculation).
The [Runner's publication and recovery contract](../../../docs/runtime-envelope.md#manifest-publication-and-recovery)
governs the job's epoch, sources and sinks.

## Problem and scope

Managed Rolling captures typed state through its layout-7 whole-table encoder
and wraps the result in a v4 opaque operator entry. Repeated checkpoints can
encode and write clean history again even though the table can freeze dirty
pages. The pilot connects one supported Rolling shape to the production
Runner's native page path.

- The pilot covers managed Rolling nodes with two separate Float64 mean
  outputs on one input column and fixed row windows, using the synchronous
  StateTable path with the error late policy. The `mean(5)` and
  `mean(20)` witness exercises the existing StateTable execution path.
  The fused mean-difference output continues to use its existing
  RowsTape lane state and opaque checkpoint writer. The pilot uses one plan-fixed key
  group, `0`, which can contain many entities. A graph may contain multiple
  independent pilot nodes and other checkpoint-capable nodes, including Join.
- The existing compilation and binding contract remains in force. Stateful
  arithmetic, ordering and finality, late handling, sink delivery, and state
  limits retain their current semantics. Other Rolling shapes keep their
  existing checkpoint writer. Direct operator snapshots, synchronous sessions,
  checkpoint-off execution, and the outer v4 and project-v3 formats retain
  their existing contracts.
- Admission follows the supported state shape and execution lifecycle. An
  admitted live state must keep its representation across empty, pending-only
  and finalizing cuts. Changing worker count or reaching EOF cannot select a
  different decoder. The synchronous adapter continues to execute the admitted
  StateTable plan. The existing managed owned-lane plans keep their current
  execution and restart behavior.

## Requirements

1. **Capture the entire operator cut.** At barrier alignment, capture the state
   committed by preceding callbacks. The page inventory and operator metadata
   jointly preserve the live entity dictionary, row-window history and numerical
   state, sequence counters, last typed identity, pending accepted rows, input
   watermark, late metrics, and ended state. Preserve exact Arrow schemas,
   validity and numeric value bits. An already accepted row above the current
   watermark must survive the cut in the pending state and become visible at the
   same subsequent watermark or EOF as in a continuous control. The snapshot
   includes the empty group root even before the first typed row is finalized.
   The barrier itself leaves progress unchanged.
2. **Write complete state once and reuse clean pages.** A first native cut
   writes a complete live inventory. A later cut writes new or changed data
   pages, carries the exact immutable handles of unchanged pages, and removes
   retired pages from its new inventory. Clean pages require neither data
   re-encoding nor a new object write. Changes to indexes and bounded control
   metadata may require new objects on an otherwise unchanged cut. This
   pilot writes pending Arrow objects at each cut. Report those bytes
   separately from finalized StateTable page reuse and index or manifest bytes.
   All roots and pages resolve only to the manifest's actual prepared
   operator ID and key group. Another operator's group `0` is a distinct
   namespace.
3. **Tie capture ownership to the production epoch.** Submit one acknowledged
   capture per node and epoch through the existing Runner coordinator. The
   capture and its reservation remain owned through asynchronous encoding and
   persistence, including a terminal capture whose operator task has returned.
   Once capture is admitted and acknowledged, the operator can forward the
   barrier without waiting for persistence. A later callback may modify live
   state while the frozen cut is immutable. At most one unsettled capture
   exists per node, and resolution is bound to that node and epoch. A new cut
   consumes or awaits that resolution under the existing lifecycle limits.
   Retain the already acknowledged cut when EOF readiness overtakes an
   in-flight barrier acknowledgement.
4. **Settle according to the publication outcome.** A definitely published
   manifest establishes the new page reference base even if a later Sink
   commit, Source confirmation or cleanup fails. A definite failure before
   publication leaves the previous durable base current. If the table remains
   live, its dirty set retains both uncommitted changes and intervening
   post-cut mutations. An ambiguous publication follows the existing
   `RecoveryRequired` path. Restart selects the surviving manifest before
   choosing any page base. Cancellation, budget rejection and job termination
   release frozen references, owned jobs and reservations through the existing
   task teardown. The terminal path can complete without a response from an
   exited operator task.
5. **Keep capture and restore bounded.** Account for frozen pages that can be
   retained after copy-on-write, pending rows, indexes, control metadata and
   bounded encoding or write buffers within the existing in-flight checkpoint
   budget. Insufficient budget aborts capture before acknowledgement or
   barrier forwarding. Restore validates lengths against limits before
   allocation, then verifies referenced bytes and decodes under the applicable
   state and scratch limits. The graph publishes restored progress and opens
   the data gate only after successful validation and installation.
   Rolling reserves a conservative allowance for pending Arrow backing
   buffers, buffered scalar rows, and control metadata before materializing
   the pending capture. It measures the frozen pages and index allowance and
   reserves the remaining bytes before acknowledgement. Both reservations
   follow the capture through persistence.
6. **Preserve compatible inputs and use an explicit page identity.** Retain the
   existing read path for previously supported v4 opaque Rolling state. A
   compatible layout-7 snapshot for the pilot recovers with its original plan
   and participant identities. Its first page-style cut writes a full base
   and requires no prior native handles. State in other supported layouts
   follows its existing reader and writer. Distinguish the page
   representation from the layout-7 whole-table transport in persisted
   metadata, and validate it
   alongside the existing operator, state schema, numeric and kernel
   identities. The decoder verifies the complete group and page inventory,
   ownership, exact schema, handle lengths and hashes, pending data and
   restored progress. Invalid combinations fail before partial installation.
   Keep the v3 recovery boundary. Document the older-binary rollback
   limitation after the first page-style manifest becomes durable.
7. **Use manifest reachability for retention.** A newer epoch can refer to an
   older object. Retention keeps every object reachable from a retained
   manifest, including pending state and native roots. It may remove
   superseded generations and abandoned writes only when they are unreachable.

## Integration points

- [Rolling capture](../../../crates/calc-flow/src/operator/rolling/checkpoint.rs)
  and the [slab](../../../crates/calc-flow/src/operator/rolling/kernel/slab.rs)
  define the current logical state cut. `encode_layout7_pending` in
  [Rolling](../../../crates/calc-flow/src/operator/rolling.rs) shows the pending
  state currently captured alongside history.
- [Compiled operator dispatch](../../../crates/calc-flow/src/pipeline/stream.rs)
  and the [sync adapter](../../../crates/calc-flow/src/runtime/streaming/operator_task/sync_adapter.rs)
  select the runtime execution path. The
  [operator task](../../../crates/calc-flow/src/runtime/streaming/operator_task.rs)
  owns aligned acknowledgement and the ended-operator command path.
- [StateTable freeze and resolution](../../../crates/calc-flow/src/state/table/core.rs)
  and the [table v4 codec](../../../crates/calc-flow/src/state/table/v4.rs)
  provide the state and codec seams. The prototype table codec uses a fixed
  owner in places and aggregates table entries by group when restoring. The
  production path requires explicit node scoping and must coexist with
  [native Join persistence](../../../crates/calc-flow/src/state/v4/native.rs).
- [Checkpoint settlement](../../../crates/calc-flow/src/runtime/streaming/runner/checkpoint_task.rs),
  [v4 snapshot loading](../../../crates/calc-flow/src/runtime/streaming/runner/checkpoint_v4.rs),
  and [ordinary and terminal startup](../../../crates/calc-flow/src/runtime/streaming/runner.rs)
  cover both restore paths. The current Table snapshot admission accepts
  uncredited reconstructed snapshots. Establish bounded Rolling page admission
  at or before load, before relying on installation-time validation.
  [Retention](../../../crates/calc-flow/src/runtime/streaming/runner/checkpoint_v4_retention.rs)
  follows partition index references.

## Acceptance

- [ ] Through the production Runner, a first checkpoint before any finalized
  input and a populated first checkpoint each contain a complete group-0
  inventory. Across unchanged, sparse and full change cuts, the new data
  object set matches the changed page set. Add clean state while holding the
  mutated pages fixed and verify that newly written data pages do not grow.
  Account for index and manifest bytes separately.
- [ ] With a controllable event-time Source, save at a cut with both finalized
  history and at least one accepted pending row. Continue and restore against a
  continuous control. Compare the suffix's output value bits and nulls, batch
  order and sequence, watermark and finality observations, and recovered
  cursor. The pending row appears once at its original finality boundary.
  Cover a pending-only cut and a terminal restart as separate scenarios.
- [ ] Restore an existing compatible v4 opaque fixture with pending input.
  After continuing, publish its first complete native inventory, publish a
  later incremental cut and restore it under retention of one manifest.
  Exercise two Rolling nodes with distinct inputs and a Join, all with
  overlapping group numbers. Each node retains and recovers only its own
  state, including cross-epoch page references.
- [ ] Delay persistence and mutate state after the barrier. Restore the
  published cut and compare it with the state at capture. Inject a definite
  pre-publication failure, an ambiguous publication and a post-publication
  settlement failure. Verify restart selects the correct durable cut in each
  case. Exercise EOF readiness during an outstanding capture, cancellation and
  a rejected reservation, with no leaked capture or premature acknowledgement.
- [ ] Reject wrong owners, missing group or page references, an incompatible
  page descriptor or pending schema, malformed progress and over-budget
  restore before opening connectors for input. Check the affected
  no-checkpoint, opaque and session paths, and verify project schema stability.
- [ ] Start with a focused failing Runner regression. Use focused Rust unit
  and integration checks for the affected paths and assign full regression and
  coverage to CI. Document the accepted representation and compatibility
  boundary. Use the existing
  [checkpoint evidence protocol](../../../benchmarks/checkpoint-v4/protocol.md#fixed-cases-and-budgets)
  if throughput is measured. Record matched release provenance, the
  pre-registered M3/M4 cases, phase and bytes evidence, and the protocol's
  verdict. The structural write check independently establishes page reuse.

## Implementation review

Reuse the production partition index and route Rolling page restore by the
prepared node ID and explicit representation marker. Validate page and pending
object lengths before loading. An opaque or absent predecessor requires a
complete native page inventory even if the restored table has no dirty pages.

Production publication must distinguish a definite failure before linking the
manifest from an unknown outcome after linking it. The latter must preserve
prepared sinks and prevent a live table from adopting or rolling back a page
base until recovery selects a manifest. Fix and test that prerequisite before
wiring Rolling freeze settlement.
