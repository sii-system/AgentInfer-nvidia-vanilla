# 分词与文本输出

- [tokenizer_worker.cpp](tokenizer_worker.cpp)：读取 tokenizer.json，将 prompt 转成 token IDs，再发送到 Router。多个进程共享输入队列。
- [detokenizer_worker.cpp](detokenizer_worker.cpp)：按 UID 维护增量解码和退休状态；[detokenizer.h](detokenizer.h) 保留必要 token 上下文，处理未完整 UTF-8 和 stop string 尾缀。

聊天模板由 [Python API](../../python/agent_infer/api/AGENTS.md) 渲染。这里不读取权重，也不决定实例或 batch。

命中 stop string 时先通知 Router 停止；收到 Scheduler 退休终态后才发送 complete，随后清理解码状态。

构建目标为 infer_tokenizer、infer_detokenizer，使用 tokenizers-cpp。依赖版本看 [第三方说明](../../third_party/README.md)，消息结构看 [common](../common/AGENTS.md)。
