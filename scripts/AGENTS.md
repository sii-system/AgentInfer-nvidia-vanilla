# 操作入口

从仓库根目录执行，设置 TMPDIR 为仓库 tmp/。本地维护源码，远端构建与测试。

- build.sh：准备环境并构建 C++ 模块。
- run.sh：启动默认 Vanilla 或已替换实现的 API。
- download_assets.py：下载默认模型结构与 tokenizer，不下载权重。
- bench.sh：通过 benchmarks/benchmark.py 压测已有模型服务。
- sync.py：通过显式 SSH 地址与独立目录同步完整源码，依赖和资产留在远端。

命令见 [README](../README.md)，后端接入见 [扩展指南](../docs/extending.md)，远端环境见 [REMOTE](../REMOTE.md)。
