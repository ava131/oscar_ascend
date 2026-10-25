"""Archive #126/#145: host harness checks require a usable C++ toolchain.

The canary checks headers and linking, not NPU/CANN availability. Once selected,
compiler failures in the actual workload remain test failures.
"""
import shutil
import subprocess

import pytest


def working_cpp(tmp_path):
    source = tmp_path / 'compiler_canary.cpp'
    source.write_text('#include <cstddef>\n#include <vector>\nint main(){std::vector<int> v(1);return v[0];}\n')
    errors = []
    for name in ('g++', 'clang++', 'c++'):
        compiler = shutil.which(name)
        if compiler is None:
            continue
        result = subprocess.run([compiler, '-std=c++17', str(source), '-o',
                                 str(tmp_path / 'compiler_canary')],
                                capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            return compiler
        errors.append(f'{compiler}: {result.stderr[:300]}')
    pytest.skip('no usable host C++ compiler (no SDK/NPU claim): ' + '; '.join(errors))
