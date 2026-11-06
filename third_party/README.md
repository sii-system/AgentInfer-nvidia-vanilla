# 第三方依赖

CPU 前端依赖 tokenizers-cpp、libzmq、msgpack-cxx 和 nanobind。Python 构建后端为 scikit-build-core，使用 CMake/Ninja。

tokenizers-cpp 固定为 c586c52f93f7b060753bd2388eb96a105cb7374d；msgpack 子模块为 8c602e8579c7e7d65d6f9c6703c9699db3fb0488，SentencePiece 为 f2219b53e24ff5deee4cacdc2d0ca3074e529a07，Rust tokenizers 为 0.21.4。源码与构建产物保留在远端，可通过 CMake TOKENIZERS_DIR 指向现成目录，TOKENIZERS_LIBRARY_DIR 指向已有静态库目录以只读复用；准备新环境时按这些版本拉取仓库及子模块。

libzmq 使用系统开发包，msgpack-cxx 复用 tokenizers-cpp 中的 header-only 依赖。nanobind 与 scikit-build-core 优先安装 wheel。

可选 GPU 工具依赖 Torch、safetensors、CUDA Python bindings、FlashInfer 和 Triton，声明在 pyproject.toml 的 gpu extra。具体模型后端自行选择成熟算子和通信库，维护版本、许可证与预热方式。
