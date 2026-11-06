# 请求与运行时

API 创建 UID 和请求参数，tokenizer 生成 token，Router 将请求固定到实例。默认路由按未退休请求数选择实例，同负载轮转；满额时按优先级和 FIFO 排队。

Launcher 通过 build.py 的 build_instances 获取 InstanceSpec，启动共享 CPU workers 与每实例 torchrun。rank_worker.py 初始化实例内 Gloo/NCCL 通信组，调用 build_rank 组装组件；全部实例上报 ready 后才开放 HTTP。

实例内由 InstanceExecutor 编排，RankWorker 将 CPU BatchPlan 交给 Engine。Engine 提交 GPU 工作并保留逐轮资源；完成等待后，由 Worker 将结果交给 Scheduler.finish。forward 与 sample 可以拆开，也可以由具体编排组合；base 不规定流数、镜像调度或结果汇总 rank。

默认 Vanilla 实现由 rank0 编排，其他 ranks 镜像调度。先提交当前 forward，再退休较早结果，最后提交当前 sample；pending_limit 默认 2，设为 0 时立即退休。Engine 使用单 CUDA 流，下一轮 GPU 输入读取排在上一轮 sample 写入之后；wait_result 只等待对应轮次的 done，空闲时排空 pending。

Scheduler 维护完整 RuntimeRequest、热路径 RequestSlot 和可选 RequestTrace。next 分配缓存并增加在途引用；finish 应用采样结果、判断终止并退休计划。提前组批时，后端必须保证 decode 读取依赖的上一轮采样结果已经可用。

输出经 detokenizer 增量解码并应用 stop string，API 返回 SSE 或完整结果并归档。客户端断连通过 Router 发送 cancel。close 表示 API 已结束，complete 表示实例请求已退休；两者完成后 Router 才清理 UID，实例额度在退休时回收。

Python 管 Tensor 和 GPU 提交；C++ 管请求、组批、逻辑块和 CPU 控制。跨前端进程使用 ZeroMQ 与 msgpack，实例内部协议和 GPU collective 由后端选择。

接口位置与接入步骤见 [扩展指南](extending.md)，逻辑映射和物理存储见 [缓存说明](cache.md)。
