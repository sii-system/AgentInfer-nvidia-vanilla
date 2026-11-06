# HTTP 服务

- [server.py](server.py)：创建 FastAPI、启动 Launcher、接收请求、收发进程消息和归档终态。
- [schemas.py](schemas.py)：请求字段与参数检查。
- [streaming.py](streaming.py)：SSE、输出 chunk 和 usage 的格式。

聊天请求先用 AutoTokenizer 渲染模板，实际分词交给 C++ tokenizer。tokenizer 配置从配置指定的目录读取。

API 关闭不等于 GPU 工作已退休。断连发送 cancel，完成消费发送 close；Router 等退休通知后回收实例额度。

进程启动看 [runtime](../runtime/AGENTS.md)，消息字段看 [request.h](../../../cpp/common/request.h)，完整生命周期看 [运行时说明](../../../docs/runtime.md)。
