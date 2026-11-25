from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output_ids: list[StrictInt] = Field(min_length=1)
    step_offsets: list[StrictInt] | None = None


class SamplingRequest(BaseModel):
    # 入口统一校验采样参数，模型相关限制（如词表大小）由 Runtime.submit 检查。
    model_config = ConfigDict(extra="forbid")
    model: str = ""
    max_tokens: int = Field(128, ge=1)
    temperature: float = Field(1.0, ge=0, le=10)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(0, ge=0)
    stream: bool = False
    n: Literal[1] = 1
    stop: str | list[str] | None = None
    ignore_eos: bool = False
    profile: bool = False
    priority: int = 0
    replay: ReplayRequest | None = None


class CompletionRequest(SamplingRequest):
    prompt: str = Field(min_length=1)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatRequest(SamplingRequest):
    messages: list[ChatMessage] = Field(min_length=1)
