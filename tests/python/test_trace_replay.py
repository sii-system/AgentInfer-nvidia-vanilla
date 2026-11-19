import json

import pytest

from agent_infer.runtime.engine.trace_replay import load_trace


def test_load_trace_preserves_plain_and_speculative_records(tmp_path):
    path = tmp_path / "trace.jsonl"
    row = {"replay_id": "plain", "prompt": "Hello", "output_ids": [7, 11, 42, 77]}
    spec = dict(row, replay_id="spec", step_offsets=[1, 3, 4])
    path.write_text("\n".join(json.dumps(record) for record in (row, spec)))
    rows = load_trace(path)
    assert rows["plain"].output_ids == rows["spec"].output_ids
    assert rows["plain"].step_offsets is None
    assert rows["spec"].step_offsets == [1, 3, 4]


@pytest.mark.parametrize("offsets", [[], [0, 4], [1, 3], [1, 1, 4], [True, 4]])
def test_load_trace_rejects_invalid_step_offsets(tmp_path, offsets):
    path = tmp_path / "trace.jsonl"
    row = {"replay_id": "r1", "prompt": "Hello", "output_ids": [7, 11, 42, 77],
           "step_offsets": offsets}
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="step_offsets"):
        load_trace(path)
