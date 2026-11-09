"""#175: paired diagnostic controls, not device/model acceptance."""
import torch
from tools.compare_oscar_pts import error, head_case, summarize, raw_error


def fixture():
    g = torch.Generator().manual_seed(175)
    q = torch.randn(4, 6, 64, generator=g)
    k = torch.randn(260, 1, 64, generator=g)
    v = torch.randn(260, 1, 64, generator=g)
    entry = dict(Rk=torch.eye(64)[None], Rv=torch.eye(64)[None], k_mean=torch.zeros(1, 64))
    return q, k, v, entry


def test_identical_pt_is_zero_in_all_three_attention_modes():
    q, k, v, entry = fixture()
    result = head_case(q, k, v, [entry, entry], 0, sink=64, recent=128)
    for mode in ('exact_rotated', 'window_int2', 'history_int2_stress'):
        assert result[mode]['new_vs_old']['different'] == 0
    assert result['exact_rotated']['old_vs_base']['max_abs'] == 0
    assert result['window_int2']['old_vs_base']['rmse'] > 0
    assert result['reconstruction']['k']['new_vs_old']['max_abs'] == 0
    summary = summarize([dict(name='identity', metrics=result)])
    assert summary['window_int2']['new_rmse_worse_heads'] == 0


def test_valid_changed_basis_has_measurable_int2_effect_without_input_mutation():
    q, k, v, entry = fixture()
    saved = [x.clone() for x in (q, k, v)]
    h = torch.ones(1, 1)
    while len(h) < 64:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0) / 2**.5
    changed = dict(Rk=h[None], Rv=h[None], k_mean=entry['k_mean'])
    assert torch.allclose(h @ h.T, torch.eye(64), atol=1e-6)
    result = head_case(q, k, v, [entry, changed], 0, sink=64, recent=128)
    assert result['window_int2']['new_vs_old']['rmse'] > 0
    assert result['history_int2_stress']['new_vs_old']['rmse'] > 0
    for original, before in zip((q, k, v), saved):
        assert torch.equal(original, before)


def test_metrics_use_explicit_reference_norm_and_report_exact_counts():
    result = error(torch.tensor([2., 4.]), torch.tensor([1., 2.]))
    assert result['relative_l2'] == 1.
    assert result['different'] == result['elements'] == 2


def test_chunked_raw_metrics_match_dense_across_chunk_boundary():
    a = torch.linspace(-1, 1, 262151)
    b = a.clone()
    b[-2:] += 1
    actual, expected = raw_error(b, a), error(b, a)
    for key in actual:
        assert abs(actual[key] - expected[key]) < 1e-12
