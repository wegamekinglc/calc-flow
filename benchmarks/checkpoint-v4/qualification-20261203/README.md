# Sustained checkpoint qualification

Both cases use the fixed paired rounds in the [checkpoint protocol](../protocol.md).
Each case contains 20 adjacent on/off pairs, with 5 seconds per measured arm.
The Linux measurements used four pinned CPU IDs, four Tokio workers, and a
local ext4 filesystem. The case reports record the distinct release builds.

## M3 at a 1 second interval

M3 passed its 90% gate. The pooled throughput ratio was 99.34% and the
95% interval was 97.06% to 100.00%. Every measured on arm completed four
nonterminal epochs. Acquisition consumed 225.119 seconds of the remaining
239 second case allocation. [Case report](m3.json)

## M4 at a 100 millisecond interval

M4 completed 20 pairs in 223.074 seconds within its 260 second allocation.
Every on arm completed 49 nonterminal epochs. The pooled throughput ratio was
72.13% and the 95% interval was 70.10% to 78.96%. Both round intervals cross
the 75% gate, so the verdict is inconclusive. The earlier interrupted sample
motivated the inline cancellation repair and was outside this qualification.

Checkpoint on uses the managed route and checkpoint off uses the admitted
inline route in this workload. The measured difference includes that route
change. The archived samples contain cumulative queue observations and a
manual request measured after the cutoff. The new cutoff recorder adds
checkpoint phase and byte observations for subsequent runs. [Case report](m4.json)

## Archive format

The compressed JSON files contain every measured pair and warmup. Local
executable and temporary directory paths were replaced in the publication
copies. The case reports link to those archives and carry the compressed
files' SHA-256. The digest inventory records the original acquisition hashes
and the archived JSON hashes. [Digest inventory](archive-digests.json)
