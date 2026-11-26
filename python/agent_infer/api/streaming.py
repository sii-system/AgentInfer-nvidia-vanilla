import json


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def usage(message):
    # 用实际 token 计数，包含特殊 token，不通过可见文本长度推算。
    return {"prompt_tokens": message["prompt_tokens"],
            "completion_tokens": message["completion_tokens"],
            "total_tokens": message["prompt_tokens"] + message["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": message["cache_hit_tokens"]}}


def chunk(uid, model, created, message, chat):
    choice = {"index": 0, "finish_reason": message["finish_reason"] or None}
    if chat:
        choice["delta"] = {"content": message["delta"]}
    else:
        choice.update(text=message["delta"], logprobs=None)
    payload = {"id": uid, "object": "chat.completion.chunk" if chat else "text_completion",
               "created": created, "model": model, "choices": [choice]}
    if message["finish_reason"]:
        payload["usage"] = usage(message)
    return payload
