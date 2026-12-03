# Native checkpoint pages for compact SQL SUM

The managed Runner stores compact SQL snapshots as opaque operator blocks.
Compact layout 3 already represents keyed state with a full base and a bounded
group-change log. The Runner can reuse those immutable pieces across epochs
when it persists them as native pages.

## Pilot scope

Admit the append snapshot form of a compact keyed SUM over one direct,
non-null Int64 key and one direct, nullable Int64 operand. Use the prepared
keyed SUM admission and exclude input predicates, aggregate filters,
post-filters, ordering, and calculated operands from this pilot. Other SQL
shapes keep their existing checkpoint path. An admitted plan with no prepared
compact capture still writes an opaque entry.

Use one native partition with key group 0 for each admitted operator. Keep
layout 3, the control records, segment names and bytes, the numerical
semantics, and the plan fingerprint. A compatible opaque checkpoint restores
through the existing reader. Its first native cut contains a complete
inventory for that operator. The generic native Table contract covers the
new artifacts and the operator's prepared SQL plan governs restore.

## Capture and recovery

- Convert the eligible capture after the SQL checkpoint worker has
  prepared and installed its result and snapshot metadata has been
  versioned. Keep its existing budget, cancellation, and barrier handling.
- Assign stable physical roles to the full group-state segment, control
  segments, and frame positions. Bound the slot inventory by the existing log
  frame limit plus the fixed base and control roles, even after repeated
  compactions. Reconstruct the original logical segment names during restore.
  Reuse exact previous handles for unchanged base and log frames using their
  validated GroupLog generations. Hold the immutable segment through carry
  selection so unchanged pieces incur no new payload copy, encoding, hashing,
  or object write. Preserve the original SQL control bytes, including an
  entirely cached capture.
- Resolve prior handles only from the preceding durable manifest under the
  current operator ID. Select native recovery from the prepared SQL plan and
  reserve budget before loading object bytes. Validate the restored page roles
  and generations against the decoded layout-3 state before installation.
  Preserve both the native object digest and the SQL payload digest at their
  respective validation boundaries. Existing SQL recovery owns control, digest,
  quota, and aggregate semantics validation. Apply the same artifact and state
  checks to ordinary and terminal recovery.
- Include carried pages in retention, offline verification, and export.
  Keep epochs, cursor advancement, and sink delivery on the existing Runner
  publication protocol.

## Acceptance

1. Run an eligible grouped SUM through a real managed Runner with a gated
   replayable source. Check its expected Arrow results and durable nonterminal
   cut. The first manifest contains one Table partition and complete state.
   Before the implementation, this test reports the current opaque entry.
2. Seed at least four groups. Take a second cut without input and a third
   after one key changes while the log is below its compaction threshold.
   The full base and unaffected earlier frame handles stay byte-identical.
   The updated state is represented by a new log frame. Repeated compaction
   keeps the index bounded. Under retention of one manifest, referenced
   earlier objects remain readable.
3. Restore that cut through another Runner and compare the continued output
   against the uninterrupted query. Verify and export the checkpoint, then
   restore from the export under the same plan and isolated bindings.
4. Recover a compatible opaque layout-3 checkpoint of the same plan and
   publish its complete first native checkpoint. Reject a native inventory
   whose page identities and decoded GroupLog generations disagree.
5. Verify terminal recovery both before any compact capture and after input
   has installed compact state. Verify existing SQL recovery for layouts and
   query shapes outside admission. Run focused codec and Runner tests and
   leave cross-platform and combined coverage checks to CI.
