"""Archive #13-20/#126/#145/#148/#164: official partial-coordinate contract.

D.4 fixed-tile buffers and stream ownership remain; this is source/ABI
qualification, not device compilation, NPU completion, or model acceptance.
"""
from pathlib import Path
import hashlib
import re

import pytest

from tools import generate_official_attention as generated
from oscar_ascend.ops.contracts import SOURCE_CAPABILITIES
from oscar_ascend.ops.cv_dispatch import OFFICIAL_CV_MAP, OFFICIAL_CV_OPS, CLUSTER_CV_OPS

ROOT = Path(__file__).resolve().parents[1]


def function(source, name):
    start, end = generated.function_bounds(source, name)
    return source[start:end]


@pytest.mark.parametrize("family", ["decode", "cluster4", "cluster16"])
def test_generated_sources_keep_numerical_hot_path_and_old_mothers(family):
    original_name = f"attention_cv_aligned_{family}.cpp"
    original = ROOT / "csrc/kernels" / original_name
    assert hashlib.sha256(original.read_bytes()).hexdigest() == generated.PINS[original_name]
    path = ROOT / f"csrc/kernels/attention_cv_official_{family}.cpp"
    source = path.read_text()
    assert source == generated.outputs()[path]
    # Only the independently verified transforms below may differ. Reverse
    # their exact anchors before checking ALL numerical/ownership code.
    numerical_source = source
    if family == "decode":
        numerical_source = numerical_source.replace(
            "oscar_c16_cast::CastRne(rounded,scores,activeRows*kKvRows);",
            "oscar_bf16::CastRne(rounded,scores,activeRows*kKvRows);")
    if family == "cluster16":
        from tools import official_finite_transform as finite
        from tools import official_softmax_visibility_transform as visibility
        assert numerical_source.count(finite.NEW) == 1
        assert numerical_source.count(visibility.NEW) == 1
        numerical_source = numerical_source.replace(finite.NEW, finite.OLD)
        numerical_source = numerical_source.replace(visibility.NEW, visibility.OLD)
    for name in ("Softmax", "LoadQueries", "PublishRows", "PublishStatus", "PublishEmpty"):
        assert function(numerical_source, name) == function(generated.fixed_cut(original.read_text()), name)
    assert "Matmul(qOffset,0,rotOffset" not in source
    assert "MatmulResidentB(qOffset,rotOffset" not in source
    assert "LoadResidentB(0,true)" not in source
    assert "PublishNormalizedQueries" not in source
    if family == "decode":
        assert "kNormReady" not in source and "kRotReady" not in source
        cube = function(source, "HistoryCubeTask")
        vector = function(source, "HistoryVectorTask")
        assert cube.count("CrossCoreWaitFlag(kTaskDone)") == 1
        assert vector.count("CrossCoreSetFlag<2,PIPE_MTE3>(kTaskDone)") == 1
        assert vector.index("PublishRows(id)") < vector.index("CrossCoreSetFlag<2,PIPE_MTE3>(kTaskDone)")
    else:
        cube = function(source, "CubeCluster")
        vector = function(source, "VectorCluster")
        assert "CrossCoreWaitFlag(kVectorReady);\n      CrossCoreSetFlag<2,PIPE_FIX>(kCubeReady);" in cube
        assert "PublishRows(members[member].id);\n      CrossCoreSetFlag<2,PIPE_MTE3>(kVectorReady);\n      CrossCoreWaitFlag(kCubeReady);" in vector
        assert "#define OSCAR_STRIPED_D256_ONLY 1" in source
        assert f"#define attention_cv_fast_cluster4_launch attention_cv_official_{family}_launch" in source


def test_official_abi_names_aliases_and_registration_match_aligned():
    old = (ROOT / "csrc/aligned_attention_bindings.cpp").read_text()
    new = (ROOT / "csrc/official_attention_bindings.cpp").read_text()
    for name in OFFICIAL_CV_OPS:
        oldname = name.replace("_official_", "_aligned_")
        def declaration(source, opname):
            begin = source.index('m.def("' + opname + '(')
            end = source.index(' -> ()");', begin) + len(' -> ()");')
            return source[begin:end]
        assert declaration(new, name).replace(name, oldname) == declaration(old, oldname)
        assert name in SOURCE_CAPABILITIES
        assert name in (ROOT / "csrc/torch_bindings.cpp").read_text()
        assert name in (ROOT / "csrc/CMakeLists.txt").read_text()
        assert name in (ROOT / "oscar_ascend/ops/meta.py").read_text()
    assert len(OFFICIAL_CV_OPS) == 4
    assert set(OFFICIAL_CV_MAP.values()) == OFFICIAL_CV_OPS
    assert {name for name in OFFICIAL_CV_OPS if "cluster" in name} <= CLUSTER_CV_OPS
    assert "official_cluster16_control" not in new


def test_c1_completion_token_is_paired_after_output_publication():
    for family in ("decode", "cluster4", "cluster16"):
        source = (ROOT / f"csrc/kernels/attention_cv_official_{family}.cpp").read_text()
        cube = function(source, "CubeTask")
        vector = function(source, "VectorTask")
        assert "if(kind==0 && kvbegin<kvend) CrossCoreWaitFlag(kVectorReady);" in cube
        assert "PublishRows(id);\n    if(kind==0 && kvbegin<kvend)\n      CrossCoreSetFlag<2,PIPE_MTE3>(kVectorReady);" in vector


def test_all_generated_output_files_are_current():
    for path, expected in generated.outputs().items():
        assert path.read_text() == expected


def test_fixed_forward_precision_cut_and_full_history_candidates_are_consistent():
    source = (ROOT / "csrc/kernels/attention_official_tasks.cpp").read_text()
    assert "const int64_t cut=Max(Min(sink,context),context+1-recent);" in source
    assert "if(kind==0) {first=Min(sink,context);last=context;}" in source
    assert "if(kind==1) {first=0;last=Min(sink,context)+context-cut;}" in source
    assert "if(kind==2) {first=context;last=firstPos+count;}" in source
    # MTP logical-slot validation and every source's ownership/error fields
    # remain unchanged; only precision membership is shared across queries.
    for anchor in ("matches!=1 || position<0 || position>=lens.GetValue(r)",
                   "row.SetValue(10,metadataError)", "leader=slot.GetValue(0)<0"):
        assert anchor in source
    for family in ("decode", "cluster4", "cluster16"):
        reader = (ROOT / f"csrc/kernels/attention_cv_official_{family}.cpp").read_text()
        assert "Max64(Min64(g.sink,context),context+1-g.recent)" in reader
        assert "firstPosition+1-g.recent" not in reader
        assert "position+1-g.recent" not in reader
        assert "earliestPosition+1-g.recent" not in reader
        assert "Min64(tileEnd,position+1)" in reader  # current causal bound remains


def test_official_prepare_has_exact_original_schema_and_optional_mtp_contract():
    original = (ROOT / "csrc/attention_bindings.cpp").read_text()
    official = (ROOT / "csrc/official_attention_bindings.cpp").read_text()
    def schema(source, name):
        begin = source.index('m.def("' + name + '(')
        end = source.index(' -> ()");', begin) + len(' -> ()");')
        return source[begin:end]
    assert schema(official, "prepare_official_attention_tasks_out").replace(
        "prepare_official_attention_tasks_out", "prepare_attention_tasks_out") == schema(original, "prepare_attention_tasks_out")
    assert "prepare_official_attention_tasks_out" in SOURCE_CAPABILITIES


@pytest.mark.parametrize("family", ["decode", "cluster4", "cluster16"])
def test_precise_bf16_retention_keeps_checks_tails_and_dma_ownership(family):
    source = (ROOT / f"csrc/kernels/attention_cv_official_{family}.cpp").read_text()
    load = function(source, "LoadPrecise")
    runs = function(source, "LoadWindowRuns")
    publish = function(source, "PublishKv")
    assert load.index("Duplicate(exact.ReinterpretCast<uint16_t>()") < load.index("if(rows==0)return")
    assert "batch[(j+begin)*D]" in runs and "Cast(dst[j*D],batch[j*D]" in runs
    assert "if(tags.GetValue(row)!=inpage+row) {error=4;continue;}" in runs
    assert "if(!Finite(check.GetValue(0)))error=2;" in runs
    cast_namespace = "oscar_c16_cast" if family == "decode" else "oscar_bf16"
    assert f"if(kind==0){cast_namespace}::CastRne(rounded,src,kElements);" in publish
    assert "Fence<HardEvent::V_MTE3>();" in publish
    assert "Fence<HardEvent::MTE3_V>();" in publish
    # Only validated contiguous Hkv=1 window rows may share a single DMA burst.
    assert "static_cast<uint16_t>(g.hk==1?1:end-begin)" in runs
    assert "g.hk==1?(end-begin)*D*2:D*2" in runs
    assert "static_cast<uint32_t>((g.hk-1)*D*2)" in runs
    assert "Duplicate(dst,0.0F,kElements)" not in load
    original = (ROOT / f"csrc/kernels/attention_cv_aligned_{family}.cpp").read_text()
    # Existing FP32 finite reductions and scalar error overwrite order stay exact.
    for name in ("LoadPrecise", "LoadWindowRuns"):
        before = function(original,name)
        after = function(source,name)
        checks = lambda text: [line.strip() for line in text.splitlines()
                               if "ReduceSum(" in line or "error=" in line]
        assert checks(after)==checks(before)


def test_all_finite_bf16_patterns_roundtrip_without_an_additional_rounding():
    import torch
    bits=torch.arange(65536,dtype=torch.int32).to(torch.uint16)
    x=bits.view(torch.bfloat16)
    finite=torch.isfinite(x)
    rounded=x.float().bfloat16()
    assert torch.equal(rounded.view(torch.int16)[finite],x.view(torch.int16)[finite])
