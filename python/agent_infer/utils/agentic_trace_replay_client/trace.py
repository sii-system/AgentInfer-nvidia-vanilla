from dataclasses import dataclass
from itertools import pairwise
import json
from pathlib import Path


@dataclass(frozen=True)
class Step:
    body: bytes
    output_tokens: int
    tool_wait_s: float


def prepare_trace(path, tokenizer, tool_config, sampling):
    trace = json.loads(path.read_text(encoding="utf-8"))
    trace_id = trace.get("id", path.stem)
    messages = trace["messages"]
    if not isinstance(trace_id, str) or not trace_id or not isinstance(messages, list):
        raise ValueError(f"{path}: id 或 messages 无效")
    turns = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
    if not turns:
        raise ValueError(f"{path}: 缺少 assistant 消息")
    history = (list(tool_config.get("system_messages", []))
               if not any(message["role"] == "system" for message in messages[:turns[0]]) else [])
    tools = tool_config.get("tools")
    steps = []
    start = 0
    for index, end in zip(turns, turns[1:] + [len(messages)], strict=True):
        history.extend({key: value for key, value in message.items() if key != "execution"}
                       for message in messages[start:index])
        response = messages[index]
        assistant = {key: value for key, value in response.items()
                     if key not in ("output_ids", "step_offsets")}
        label = f"{path}: messages[{index}]"
        calls = [call["id"] for call in response.get("tool_calls", [])]
        results = [message for message in messages[index + 1:end] if message["role"] == "tool"]
        if sorted(calls) != sorted(message["tool_call_id"] for message in results) or len(set(calls)) != len(calls):
            raise ValueError(f"{label}: tool_calls 和 tool_call_id 必须逐个匹配")
        offsets = [message["execution"]["result_offset_ms"] for message in results]
        if any(type(offset) is not int or offset < 0 for offset in offsets):
            raise ValueError(f"{label}: result_offset_ms 必须为非负整数")

        prompt = tokenizer.apply_chat_template(history, tools=tools, tokenize=False, add_generation_prompt=True)
        if "output_ids" in response:
            tokens = response["output_ids"]
        else:
            full = tokenizer.apply_chat_template(history + [assistant], tools=tools, tokenize=False)
            if not full.startswith(prompt):
                raise ValueError(f"{label}: 模板的生成前缀与完整回复不一致")
            suffix = full[len(prompt):]
            if tokenizer.eos_token and suffix.rstrip().endswith(tokenizer.eos_token):
                suffix = suffix.rstrip()
            tokens = tokenizer.encode(suffix, add_special_tokens=False)
        if (not isinstance(tokens, list) or not tokens or
                any(type(token) is not int or not 0 <= token < len(tokenizer) for token in tokens)):
            raise ValueError(f"{label}: output_ids 必须是有效的目标 tokenizer token")
        replay = {"output_ids": tokens}
        if "step_offsets" in response:
            offsets_in_step = response["step_offsets"]
            if (not isinstance(offsets_in_step, list) or not offsets_in_step or
                    any(type(offset) is not int for offset in offsets_in_step) or
                    offsets_in_step[0] != 1 or offsets_in_step[-1] != len(tokens) or
                    any(a >= b for a, b in pairwise(offsets_in_step))):
                raise ValueError(f"{label}: step_offsets 必须从 1 严格递增到输出末尾")
            replay["step_offsets"] = offsets_in_step
        request = sampling | {"prompt": prompt, "stream": True, "ignore_eos": True,
                              "max_tokens": len(tokens), "replay": replay}
        steps.append(Step(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode(),
                          len(tokens), max(offsets, default=0) / 1000))
        history.append(assistant)
        start = index + 1
    return trace_id, steps


def prepare_traces(inputs, tokenizer, tool_config, sampling):
    traces = {}
    for entry in map(Path, inputs):
        paths = sorted(entry.glob("*.json")) if entry.is_dir() else [entry]
        for path in paths:
            trace_id, steps = prepare_trace(path, tokenizer, tool_config, sampling)
            if trace_id in traces:
                raise ValueError(f"{path}: 重复 trace ID {trace_id}")
            traces[trace_id] = steps
    if not traces:
        raise ValueError("未找到可回放的轨迹")
    return traces
