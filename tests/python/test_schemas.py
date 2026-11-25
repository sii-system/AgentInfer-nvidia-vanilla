import pytest
from pydantic import ValidationError

from agent_infer.api.schemas import ChatRequest, CompletionRequest


@pytest.mark.parametrize("values", [{"temperature": -1}, {"top_p": 0}, {"max_tokens": 0},
                                  {"n": 2}, {"prompt": ""}, {"unsupported": True}])
def test_invalid_api_parameters_fail(values):
    with pytest.raises(ValidationError):
        CompletionRequest(**({"prompt": "测试"} | values))


@pytest.mark.parametrize(("schema", "body"), [
    (CompletionRequest, {"prompt": "你好"}),
    (ChatRequest, {"messages": [{"role": "user", "content": "你好"}]}),
])
def test_completions_accept_replay(schema, body):
    replay = {"output_ids": [7, 11, 42], "step_offsets": [1, 3]}
    assert schema(**body, replay=replay).replay.model_dump() == replay
    with pytest.raises(ValidationError):
        schema(**body, replay={"output_ids": [True]})
