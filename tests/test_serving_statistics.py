"""Archive #177: host observations distinguish counts from device timing."""
from types import SimpleNamespace as NS
from tools.analyze_mtp import analyze
from oscar_ascend.integration.serving_stats import ServingStats


def test_weighted_native_mtp(tmp_path):
    path = tmp_path / 'baseline.log'
    path.write_text('SpecDecoding metrics: Accepted: 1 tokens, Drafted: 2 tokens\n'
                    'SpecDecoding metrics: Accepted: 90 tokens, Drafted: 100 tokens\n')
    result = analyze(path)
    assert result['acceptance'] == 91 / 102


def test_real_decode_boundary(capsys):
    observer = ServingStats()
    request = NS(request_id='r', num_prompt_tokens=100, num_tokens=100,
                 num_computed_tokens=96, num_preemptions=0)
    scheduler = NS(requests={'r': request})
    output = NS(num_scheduled_tokens={'r': 4}, scheduled_encoder_inputs={})
    observer.scheduled(scheduler, output)
    request.num_computed_tokens = 100
    observer.completed(output, {0: NS(outputs=[])})
    assert observer.pure == 0
    observer.scheduled(scheduler, output)
    observer.completed(output, {0: NS(outputs=[])})
    assert observer.pure == 1
    observer.report(force=True)
    assert 'DECODE_BATCH_SUMMARY' in capsys.readouterr().out
