# 常驻权重缓存

daemon 保存原始 memfd RAM，锁页并长期保留 CUDA host 注册。rank 自己分配 GPU Tensor，导出 allocation 句柄；daemon 用 IPC 映射后直接上传。

- [storage.py](storage.py)：读取 safetensors、共享 RAM、锁页和 host 注册。
- [server.py](server.py)：daemon、设备匹配、上传与会话关闭。
- [client.py](client.py)：CheckpointLoader，接收切片需求、提交目标描述和流依赖。
- [ipc.py](ipc.py)：CUDA allocation 句柄、offset 与 storage 保活。
- [protocol.py](protocol.py)：MessagePack 协议、切片形状和目标跨度。
- [__main__.py](__main__.py)：serve / status / stop 入口。

进程间传句柄和 offset，不传裸指针；设备按 UUID 匹配。原始缓存不预先固定 TP / EP 切片，也不持有完整 GPU 模型副本。

ACK 表示上传和 done 已入队，消费流等待 done 后再用权重。关闭会话先等消费完成、关闭服务端映射，再释放客户端 allocation 保活引用。rank 退出不关闭 daemon。

设置 HOST_WEIGHT_CACHE_SOCKET 后正常模型入口选择 IPC；连接失败直接报错。支持范围、命令及基础验证看 [权重缓存说明](../../../../../docs/weight_cache.md)。
