# Window-preserving upstream merge (2026-10-28)

Merge source: `614c73982d762365e20c7362adc6f9350e465218`.
Local preservation baseline: `1e1665e` on `codex/oscar-bf16-sink1024-recent2048`.

The user explicitly requires every sink1024/recent2048 modification to survive.
This branch therefore adopts upstream's universal single-repeat decode Cast
rollback, but does not claim upstream's whole-file 232b/34bc identities.
Historical upstream reports remain evidence for their own sources only.

The decoder is generated with `optimize=False` while retaining precise BF16
tiles, zero tails, accumulated window-run offsets, validated contiguous Hkv=1
DMA and all existing checks/fences. Applying the existing batch-Cast transform
to this decoder reproduces the complete pre-merge decoder SHA256. This checks
all bytes, not just the conflict hunk. C4/C16 retain pre-merge source identities.
Host window configuration, physical-page storage, allocation budgets, lifecycle,
MTP/prefix behavior, startup CPU parallelism and Python discovery are preserved.
No context-length-dependent version choice is added.

The upstream identity tests retain their historical hashes and use explicit
window-branch pins from the pre-merge commit for intentionally different files.
The new decoder pin is additionally checked by the inverse-transform proof.
Numerical acceptance contracts and tolerances are unchanged.

D.4 / archive #145/#164/#172: the change is bounded fused-FIA operand publication;
no full-history reconstruction is introduced; only the three Cast bindings and
unused helper inclusion are reverted; memory capacity, DMA ownership, FP32
state and error order remain unchanged. No speed bound or improvement is claimed.

Validation: generated-source equality and pre-merge decoder reconstruction pass.
CPU regressions: **397 passed, 8 skipped** (the skips are existing large FULL
host-route cases in `tests/test_runtime.py`). Coverage includes generation, Cast
rollback, C16 transforms, lifecycle, native/runtime, prefix caching, startup and
candidate serving. Fresh CANN compilation,
device execution, graph replay, model quality and performance are not established
by this merge. No device connection or benchmark is performed.
