import json
import os
from pathlib import Path

import pytest

from agent_infer.utils.agentic_trace_replay_client.trace import prepare_trace


def test_prepare_tool_trace_preserves_context_and_waits_for_last_result(tmp_path):
    if not (tokenizer_path := os.environ.get("TEST_TOKENIZER")):
        pytest.skip("请设置 TEST_TOKENIZER 指向 Qwen3 的 tokenizer.json")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(Path(tokenizer_path).parent, local_files_only=True)
    calls = [{"id": key, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
             for key in ("call_a", "call_b")]
    tokens = tokenizer.encode("已找到。", add_special_tokens=False)
    offsets = [1, len(tokens)] if len(tokens) > 1 else [1]
    messages = [
        {"role": "system", "content": "订单助手"},
        {"role": "user", "content": "查两笔交易"},
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "call_b", "content": "第二笔已确认",
         "execution": {"duration_ms": 120, "result_offset_ms": 180}},
        {"role": "tool", "tool_call_id": "call_a", "content": "第一笔已发货",
         "execution": {"duration_ms": 20, "result_offset_ms": 80}},
        {"role": "assistant", "content": "已找到。", "output_ids": tokens, "step_offsets": offsets},
    ]
    path = tmp_path / "orders.json"
    path.write_text(json.dumps({"messages": messages}), encoding="utf-8")
    tools = {"tools": [{"type": "function", "function": {"name": "lookup", "description": "查询交易",
                                                        "parameters": {"type": "object"}}}],
             "system_messages": [{"role": "system", "content": "备用系统提示"}]}
    trace_id, (first, second) = prepare_trace(path, tokenizer, tools, {"temperature": 0})
    assert trace_id == "orders" and first.tool_wait_s == 0.18 and second.tool_wait_s == 0
    initial = json.loads(first.body)
    followup = json.loads(second.body)
    assert "订单助手" in initial["prompt"] and "备用系统提示" not in initial["prompt"]
    assert "查询交易" in initial["prompt"]
    assert "<tool_call>" in tokenizer.decode(initial["replay"]["output_ids"])
    assert followup["prompt"].index("第二笔已确认") < followup["prompt"].index("第一笔已发货")
    assert followup["replay"] == {"output_ids": tokens, "step_offsets": offsets}
