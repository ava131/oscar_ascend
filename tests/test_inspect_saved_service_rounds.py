import json
import pytest
from tools.inspect_saved_service_rounds import inspect_report
from tools.probe_model_regression import digest


def test_saved_failures_and_sink_values_survive_extraction(tmp_path):
    contract = {'config': {'sink_tokens': 1024}}
    value = dict(comparison_contract=contract, comparison_identity=digest(contract), status='failed',
                 arms=[dict(name='native_a', coverage={'errors': {'0': ['actual failure']}})])
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(value))
    raw = path.read_bytes()
    result, _ = inspect_report(path)
    assert result['config']['sink_tokens'] == 1024
    assert result['arms'][0]['errors']['0'] == ['actual failure']
    assert path.read_bytes() == raw
    value['comparison_identity'] = 'wrong'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='contract'):
        inspect_report(path)
