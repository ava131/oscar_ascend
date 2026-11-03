"""Archive #175/#176: saved-evidence diagnosis must separate codes/metadata/layout.

CPU tests, including deliberately corrupted evidence and incomplete runs;
no acceptance threshold or original writer verdict is changed.
"""
import json
import os
from pathlib import Path

import pytest
import torch

from tools import inspect_accuracy_pipeline as inspect
from tools.official_reference import pack_kv


@pytest.fixture
def writer_case():
    generator = torch.Generator().manual_seed(175)
    kr = torch.randn(19, 1, 256, generator=generator).bfloat16()
    vr = torch.randn(19, 1, 256, generator=generator).bfloat16()
    raw = torch.full((64 + 4 * 2304 * 144,), 0xA5, dtype=torch.uint8)
    raw[64:].view(4, 2304, 144)[2, :19] = pack_kv(kr, vr, 0., 0.).squeeze(1)
    record = dict(case='L55H1_q1_clip_off_control_old', family='q1', block=2304, context=16)
    return dict(actual=raw.clone(), expected=raw, kr=kr, vr=vr), record


def test_one_ulp_metadata_is_not_mislabeled_as_layout_or_code_corruption(writer_case):
    payload, record = writer_case
    row = payload['actual'][64:].view(4, 2304, 144)[2, 0]
    metadata = row[128:].view(torch.float32)
    metadata[0] = torch.nextafter(metadata[0], torch.tensor(float('inf')))
    result = inspect.analyze_writer(torch, payload, record)
    assert result['metadata']['k_scale']['different_bits'] == 1
    assert result['metadata']['k_scale']['max_ulp'] == 1
    assert result['changed_prefix_bytes'] == result['changed_unwritten_bytes'] == 0
    assert result['byte_regions']['k_codes'] == result['byte_regions']['v_codes'] == 0
    assert result['sides']['k']['different_codes'] == 0


@pytest.mark.parametrize('side', [0, 1])
def test_packed_plane_bit_maps_to_correct_code_dimension(writer_case, side):
    payload, record = writer_case
    row = payload['actual'][64:].view(4, 2304, 144)[2, 0]
    # High byte bit6 is the low bit of code plane7, at dimension7*32+3.
    row[side * 64 + 7] ^= 64
    result = inspect.analyze_writer(torch, payload, record)
    key = 'k' if side == 0 else 'v'
    assert result['sides'][key]['different_codes'] == 1
    assert result['sides'][key]['first_code_differences'][0]['dim'] == 227
    assert result['metadata'][key + '_scale']['different_bits'] == 0


def test_prefix_and_unwritten_page_corruption_reported_separately(writer_case):
    payload, record = writer_case
    payload['actual'][3] ^= 1
    payload['actual'][64 + 144] ^= 1  # physical page0 is unwritten
    result = inspect.analyze_writer(torch, payload, record)
    assert result['changed_prefix_bytes'] == result['changed_unwritten_bytes'] == 1
    assert not any(result['byte_regions'].values())


def test_saved_golden_must_match_independent_recomputation(writer_case):
    payload, record = writer_case
    payload['expected'][64 + 2 * 2304 * 144] ^= 1
    with pytest.raises(ValueError, match='golden differs'):
        inspect.analyze_writer(torch, payload, record)


def test_nan_metadata_keeps_evidence_and_serializes_without_fake_pass(writer_case):
    payload, record = writer_case
    payload['actual'][64:].view(4, 2304, 144)[2, 0, 128:132] = torch.tensor([float('nan')]).view(torch.uint8)
    result = inspect.analyze_writer(torch, payload, record)
    assert result['metadata']['k_scale']['nonfinite'] == 1
    assert result['sides']['k']['arithmetic'] == 'invalid stored metadata'
    json.dumps(inspect.json_finite(result), allow_nan=False)


def saved_report(build):
    return dict(artifact_signature=build, pt_matrix_sha256=inspect.PT_PAIR,
                inputs_unchanged=True, script_sha256='a' * 64,
                cases=[dict(case=name, status='passed') for name in sorted(inspect.expected_cases())])


def write_report(folder, value):
    folder.mkdir()
    path = folder / 'report.json'
    path.write_text(json.dumps(value))
    return path


def test_discovery_pairs_both_builds_and_rejects_incomplete_runs(tmp_path):
    old = write_report(tmp_path / 'oscar-pipeline-01', saved_report(inspect.BUILD_PAIR[0]))
    new = write_report(tmp_path / 'oscar-pipeline-02', saved_report(inspect.BUILD_PAIR[1]))
    broken = saved_report(inspect.BUILD_PAIR[1]); broken['cases'].pop()
    write_report(tmp_path / 'oscar-pipeline-03', broken)
    selected, rejected = inspect.select_reports(tmp_path)
    assert [p for p, _ in selected] == [old, new]
    assert len(rejected) == 1


def test_discovery_refuses_different_diagnostic_script(tmp_path):
    write_report(tmp_path / 'oscar-pipeline-01', saved_report(inspect.BUILD_PAIR[0]))
    new = saved_report(inspect.BUILD_PAIR[1]); new['script_sha256'] = 'b' * 64
    write_report(tmp_path / 'oscar-pipeline-02', new)
    with pytest.raises(ValueError, match='no complete'):
        inspect.select_reports(tmp_path)


def test_float_ulp_ordering_handles_negative_zero_and_signed_values():
    a = torch.tensor([-1., -0., 1.])
    b = torch.tensor([torch.nextafter(a[0], torch.tensor(0.)), 0., torch.nextafter(a[2], torch.tensor(0.))])
    result = inspect.float_summary(torch, a, b)
    assert result['different_bits'] == 3
    assert result['max_ulp'] == 1


def test_complete_saved_pair_checks_all_failures_and_detects_cross_build_output_change(tmp_path, writer_case):
    payload, _ = writer_case
    payload['actual'][64:].view(4, 2304, 144)[2, 0, 0] ^= 1
    shared_payload = tmp_path / 'payload.pt'; torch.save(payload, shared_payload)
    repo = Path(__file__).resolve().parents[1]
    paths = ('tools/official_reference.py', 'tools/official_runtime_oracle.py', 'configs/acceptance_official_bf16.json')
    for side, build in enumerate(inspect.BUILD_PAIR):
        folder = tmp_path / f'oscar-pipeline-0{side}'
        folder.mkdir()
        records = []
        first = True
        for name in sorted(inspect.expected_cases()):
            family = name.split('_')[1]
            case = dict(case=name, family=family, block=2304, context=16 if family == 'q1' else 19,
                        cached_quant_end=0, input_sha256='c' * 64)
            if '_production_clip_' in name:
                sample = torch.ones(1, 6, 256, dtype=torch.bfloat16)
                if side and first:
                    sample[0, 0, 0] = 2
                first = False
                output = folder / (name + '_sample.pt'); torch.save(sample, output)
                case.update(status='passed', sample_output=str(output), output_sha256=inspect.tensor_sha(torch, sample))
            else:
                output = folder / (name + '_writer_raw.pt'); os.link(shared_payload, output)
                case.update(status='failed', error='history writer differs from independent bytes: raw', failure_tensors=str(output))
            records.append(case)
        saved = saved_report(build)
        saved.update(cases=records, physical_device=4 * side, pt_file_sha256=['d' * 64, 'e' * 64],
                     source_sha256={p: inspect.sha(repo / p) for p in paths})
        (folder / 'report.json').write_text(json.dumps(saved))
    result = inspect.inspect(torch, tmp_path, repo)
    assert result['inputs_unchanged'] and result['original_failures_remain_failures']
    assert result['cross_build']['full_output_hash_equal'] == 31
    assert result['cross_build']['sample_bitwise_equal'] == 31
    assert result['cross_build']['sample_max_abs'] == 1
    assert result['cross_build']['writer_actual_equal'] == 32
    compact = inspect.summary(result)
    assert compact['runs'][0]['writer_failures'] == 32
    assert compact['runs'][0]['sides']['k']['different_codes'] == 32
    json.dumps(inspect.json_finite(compact), allow_nan=False)
