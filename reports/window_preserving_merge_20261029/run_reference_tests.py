"""Archive #163/#174: read-only, hash-verified missing native test inputs.

Only three absent snapshot reads are supplied from pinned upstream bytes in
memory. Existing references, production modules and test assertions are intact.
"""
import hashlib
import pathlib
import sys
import urllib.request
from unittest.mock import patch

import pytest

root = pathlib.Path.cwd()
sys.path.insert(0, str(root))
specs = {
    'references/vllm-ascend/vllm_ascend/patch/worker/patch_mamba_utils.py': (
        'https://raw.githubusercontent.com/vllm-project/vllm-ascend/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/vllm_ascend/patch/worker/patch_mamba_utils.py',
        'a8862c3509f698c05cdeba5aa408a28e506349eff97801b28161569b8e3c9778'),
    'references/vllm/vllm/v1/attention/backends/utils.py': (
        'https://raw.githubusercontent.com/vllm-project/vllm/0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665/vllm/v1/attention/backends/utils.py',
        'f4f2f106ad84aa77cdf0b09d6948878f4e74c56568309312ec47bd190cc710cd'),
    'references/vllm-ascend/tests/e2e/nightly/single_node/ops/singlecard_ops/test_recurrent_gated_delta_rule.py': (
        'https://raw.githubusercontent.com/vllm-project/vllm-ascend/5cb98caaadeff42b5b62b996e34bb2aaa29d20fd/tests/e2e/nightly/single_node/ops/singlecard_ops/test_recurrent_gated_delta_rule.py',
        'd4518a48311e612761cf06cee9dc2ce433218cfed39a6f7d2e8278017e8ebd75'),
}
sources = {}
for relative, (url, expected) in specs.items():
    path = root / relative
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    assert actual == expected, (relative, actual, expected)
    if not path.exists():
        sources[path] = data
    print(f'VERIFIED {relative} SHA256={actual}', flush=True)

read_text = pathlib.Path.read_text
read_bytes = pathlib.Path.read_bytes

def text(path, *args, **kwargs):
    if path in sources:
        return sources[path].decode('utf-8')
    return read_text(path, *args, **kwargs)

def binary(path, *args, **kwargs):
    if path in sources:
        return sources[path]
    return read_bytes(path, *args, **kwargs)

with patch.object(pathlib.Path, 'read_text', text), patch.object(pathlib.Path, 'read_bytes', binary):
    raise SystemExit(pytest.main(sys.argv[1:]))
