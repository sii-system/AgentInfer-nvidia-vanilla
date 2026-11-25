import pytest

from agent_infer.runtime.engine.trace_replay import valid_step_offsets


@pytest.mark.parametrize("offsets", [[], [0, 4], [1, 3], [1, 1, 4], [True, 4]])
def test_invalid_step_offsets(offsets):
    assert not valid_step_offsets(offsets, 4)
