#include "cache/cache_manager.h"
#include <numeric>
#include <stdexcept>

namespace infer {
CacheManager::CacheManager(std::vector<std::shared_ptr<CacheGroup>> groups,
                           std::vector<int> capacities, bool shared)
    : groups_(std::move(groups)), shared_(shared) {
  if (groups_.empty() || capacities.size() != (shared ? 1 : groups_.size()))
    throw std::invalid_argument("缓存组与 pool 容量不一致");
  for (size_t i = 0; i < groups_.size(); ++i) {
    const auto& group = groups_[i];
    if (group->id != int(i) || group->block_tokens <= 0)
      throw std::invalid_argument("缓存组 ID 必须连续，block_tokens 必须为正数");
    pools_.push_back(shared && i ? pools_[0] : std::make_shared<BlockPool>(capacities[shared ? 0 : i]));
    trees_.push_back(group->prefix_cacheable() ? std::make_unique<RadixTree>(*pools_[i], group->block_tokens) : nullptr);
    auto alignment = int64_t(prefix_alignment_) / std::gcd(prefix_alignment_, group->block_tokens) * group->block_tokens;
    if (alignment > INT32_MAX) throw std::invalid_argument("缓存组前缀对齐超过 int32 范围");
    prefix_alignment_ = alignment;
  }
}

int CacheManager::match(const std::vector<int>& tokens, int limit, std::vector<GroupCacheState>& state) {
  state.resize(groups_.size());
  // 没有 checkpoint 复用策略的组从头执行，不能借用其他组的前缀命中。
  for (const auto& tree : trees_) if (!tree) return 0;
  int matched = limit;
  for (size_t i = 0; i < groups_.size(); ++i) {
    state[i].blocks = trees_[i]->match(tokens, limit);
    matched = std::min(matched, int(state[i].blocks.size()) * groups_[i]->block_tokens);
  }
  matched -= matched % prefix_alignment_;
  for (size_t i = 0; i < groups_.size(); ++i) {
    auto& blocks = state[i].blocks;
    int keep = matched / groups_[i]->block_tokens;
    for (int j = keep; j < int(blocks.size()); ++j) pools_[i]->release(blocks[j]);
    blocks.resize(keep);
  }
  return matched;
}

bool CacheManager::fits(int begin, int end) const {
  int total = 0;
  for (size_t i = 0; i < groups_.size(); ++i) {
    auto range = groups_[i]->range(begin, end);
    int count = range.end - range.begin;
    if (!shared_ && count > pools_[i]->capacity()) return false;
    total += count;
  }
  return !shared_ || total <= pools_[0]->capacity();
}

bool CacheManager::reserve(std::vector<GroupCacheState>& state, int begin, int end) {
  std::vector<int> needs(groups_.size()), reclaimable(groups_.size());
  int total = 0, reclaim_total = 0;
  for (size_t i = 0; i < groups_.size(); ++i) {
    auto range = groups_[i]->range(begin, end);
    const auto& current = state[i];
    int overlap = std::max(0, std::min(range.end, current.first_block + int(current.blocks.size()))
                              - std::max(range.begin, current.first_block));
    needs[i] = range.end - range.begin - overlap;
    total += needs[i];
    if (range.begin != current.first_block || range.end < current.first_block + int(current.blocks.size()))
      for (int j = 0; j < int(current.blocks.size()); ++j)
        if ((current.first_block + j < range.begin || current.first_block + j >= range.end)
            && pools_[i]->references(current.blocks[j]) == 1) ++reclaimable[i];
    reclaim_total += reclaimable[i];
  }
  // 先检查全部组并驱逐可回收前缀，容量够了才改变请求映射。
  for (size_t i = 0; i < groups_.size(); ++i) {
    int needed = shared_ ? total - reclaim_total : needs[i] - reclaimable[i];
    if (trees_[i]) trees_[i]->evict(needed - pools_[i]->available());
  }
  if (shared_) {
    if (pools_[0]->available() + reclaim_total < total) return false;
  } else {
    for (size_t i = 0; i < groups_.size(); ++i)
      if (pools_[i]->available() + reclaimable[i] < needs[i]) return false;
  }
  // 所有组通过容量检查后，先归还窗口外引用，再从共享池分配新页。
  for (size_t i = 0; i < groups_.size(); ++i) {
    auto range = groups_[i]->range(begin, end);
    auto& current = state[i];
    if (range.begin == current.first_block && range.end >= current.first_block + int(current.blocks.size())) continue;
    for (int j = 0; j < int(current.blocks.size()); ++j)
      if (current.first_block + j < range.begin || current.first_block + j >= range.end)
        pools_[i]->release(current.blocks[j]);
  }
  for (size_t i = 0; i < groups_.size(); ++i) {
    auto range = groups_[i]->range(begin, end);
    auto& current = state[i];
    // Full 组只追加，避免 decode 每步复制整份历史页表。
    if (range.begin == current.first_block) {
      if (int(current.blocks.size()) > range.end - range.begin)
        current.blocks.resize(range.end - range.begin);
      while (int(current.blocks.size()) < range.end - range.begin)
        current.blocks.push_back(pools_[i]->allocate(i));
      continue;
    }
    std::vector<int> blocks;
    blocks.reserve(range.end - range.begin);
    for (int block = range.begin; block < range.end; ++block) {
      int offset = block - current.first_block;
      blocks.push_back(offset >= 0 && offset < int(current.blocks.size()) ? current.blocks[offset] : pools_[i]->allocate(i));
    }
    current.first_block = range.begin;
    current.blocks = std::move(blocks);
  }
  return true;
}

void CacheManager::append_plan(const std::vector<GroupCacheState>& state, int begin, int end,
                               std::vector<GroupCachePlan>& plans) {
  if (plans.empty()) {
    plans.resize(groups_.size());
    for (size_t i = 0; i < plans.size(); ++i) plans[i].group_id = i;
  }
  for (size_t i = 0; i < groups_.size(); ++i) {
    const auto& group = groups_[i];
    const auto& current = state[i];
    auto& plan = plans[i];
    for (int pos = begin; pos < end; ++pos) {
      plan.writes.push_back(group->write(current, pos));
    }
    plan.indices.insert(plan.indices.end(), current.blocks.begin(), current.blocks.end());
    plan.indptr.push_back(plan.indices.size());
    plan.last_page_len.push_back((end - 1) % group->block_tokens + 1);
    plan.first_blocks.push_back(current.first_block);
    // 滑窗会在后续计划中移除旧页，单独保留本批次读取的引用至 GPU 完成。
    if (group->sliding()) for (int block : current.blocks) pools_[i]->retain(block);
    if (begin == 0) plan.initialized.insert(plan.initialized.end(), current.blocks.begin(), current.blocks.end());
  }
}

void CacheManager::finish(const std::vector<GroupCachePlan>& plans) {
  for (size_t i = 0; i < plans.size(); ++i)
    if (groups_[i]->sliding()) for (int block : plans[i].indices) pools_[i]->release(block);
}
void CacheManager::release(std::vector<GroupCacheState>& state) {
  for (size_t i = 0; i < state.size(); ++i) {
    for (int block : state[i].blocks) pools_[i]->release(block);
    state[i].blocks.clear(); state[i].first_block = 0;
  }
}
void CacheManager::insert(const std::vector<int>& tokens, const std::vector<GroupCacheState>& state, int computed) {
  for (const auto& tree : trees_) if (!tree) return;
  for (size_t i = 0; i < state.size(); ++i)
    if (trees_[i]) trees_[i]->insert(tokens, state[i].blocks, computed);
}
int CacheManager::available() const {
  if (shared_) return pools_[0]->available();
  int count = 0;
  for (const auto& pool : pools_) count += pool->available();
  return count;
}
std::vector<int> CacheManager::available_by_group() const {
  std::vector<int> result;
  for (const auto& pool : pools_) result.push_back(pool->available());
  return result;
}
}
