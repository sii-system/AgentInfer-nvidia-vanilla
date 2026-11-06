# ZeroMQ 封装

[zmq.h](zmq.h) 和 [zmq.cpp](zmq.cpp) 提供 Socket 的绑定、连接、发送和接收。构建目标为 infer_transport。

这里只处理字节消息，不做路由、组批或 GPU 通信。请求字段看 [common](../common/AGENTS.md)，rank 命令看 [executor](../executor/AGENTS.md)。
