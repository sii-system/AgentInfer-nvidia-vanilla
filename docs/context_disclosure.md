# 渐进式披露

让 Agent 先知道去哪里找，再按任务读取细节。根入口给地图，模块入口讲职责，源码和详细文档给实现。不要一开始加载所有文件。

## 三层入口

1. 根 [AGENTS.md](../AGENTS.md)：项目规则与任务导航；按要求先读两份开发说明。
2. 目录 AGENTS.md：说明本模块做什么、主要文件和需要保留的边界。
3. 源码与详细文档：需要修改某个功能时再展开；组件关系见 [runtime](runtime.md)，派生与接入见 [extending](extending.md)。

例如，改权重上传：先进入 [Python](../python/agent_infer/AGENTS.md)，再读 [utils](../python/agent_infer/utils/AGENTS.md) 和 [weight_cache](../python/agent_infer/utils/weight_cache/AGENTS.md)，最后打开 client.py / server.py；需要协议与命令时再读 [weight_cache.md](weight_cache.md)。不必同时加载调度、模型和所有性能记录。

AGENTS.md 是可发现的目录入口。是否自动加载由使用的 Agent 工具决定；这里的组织不依赖某个工具一定会自动加载。当前层给出链接，Agent 可以主动按需打开。

## 维护方式

- 每层只解释当前目录，细节链接到下一层或已有文档。
- 用职责和实际文件名帮助定位，少用抽象口号。
- 关键边界就近写，例如谁拥有 Tensor、谁释放缓存、谁提交 GPU 工作。
- 文件改名或职责改变时一起更新入口。性能数字与长篇实验记录留在 docs，不塞进目录入口。
- 全局开发要求仍以根入口指向的说明为准，不在每个目录重复。

## 参考

Anthropic 的 [上下文工程说明](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) 提倡用少量明确的信息引导 Agent，按需要取得上下文；[Agent Skills 说明](https://www.anthropic.com/research/equipping-agents-for-the-real-world-with-agent-skills) 介绍了从简短入口逐层展开到参考文件的方式。本项目把这个思路用于源码目录导航。
