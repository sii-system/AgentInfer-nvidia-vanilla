import pytest
from pydantic import ValidationError

from agent_infer.api.schemas import CompletionRequest


@pytest.mark.parametrize("values", [{"temperature": -1}, {"top_p": 0}, {"max_tokens": 0},
                                  {"n": 2}, {"prompt": ""}, {"unsupported": True}])
def test_invalid_api_parameters_fail(values):
    with pytest.raises(ValidationError):
        CompletionRequest(**({"prompt": "测试"} | values))
