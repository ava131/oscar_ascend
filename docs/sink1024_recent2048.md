# Sink 1024 / recent 2048

Source: jpl123/gpt_new_oscar_kimi, codex/oscar-bf16-attention, e2a1a97.
Archive #37–49/#127–129: preserve physical snapshot ownership and capacity guards.
Only configs/target.json changes production behavior; kernels and timers unchanged.

Verify selected candidate settings without NPU:

```bash
python3 - <<'PYCODE'
import json
from tools.serving_variants import variant_config
c = variant_config(json.load(open('configs/target.json')), 'candidate')
assert (c['sink_tokens'], c['recent_tokens']) == (1024, 2048)
print('candidate sink=1024 recent=2048')
PYCODE
```

The fixed entry remains `git pull --ff-only && bash scripts/install_serve.sh --variant candidate`.
It writes logs/<run>/effective-target.json. Verify sink_tokens=1024 and
recent_tokens=2048 in that run. tools.target_cli sets OSCAR_TARGET_CONFIG to
this file for the production runtime. Inspect /proc/<worker-pid>/environ for
the running worker's OSCAR_TARGET_CONFIG and read that file to exclude stale
runs. These plugin settings are not vLLM CLI flags. Restart is required.

## Known capacity blocker

Candidate propagation and local --plan pass, but this configuration is NOT
runtime-qualified. The documented TP4 Hkv=1 D=256 layout has 393216 bytes of
native padding. The new window plus MTP3 requires 3173400 bytes/page.
The existing guard correctly rejects it. Reproduce locally:

```bash
python3 - <<'PYCODE'
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout
page = HybridPageLayout(SlotLayout(256, metadata_bytes=4), 15360, 393216, 768,
                        native_page_size_bytes=801792)
SnapshotLayout(page, 1024, 2048, 3)
PYCODE
```

Expected: ValueError: exact prefix snapshots need 3173400 bytes/page;
native padding provides 393216.

Checking JSON proves selection, not runtime acceptance. With this geometry,
startup cannot succeed until exact-window storage is extended. Do not bypass
the guard. No NPU connection, performance run or model-quality validation
was performed.
