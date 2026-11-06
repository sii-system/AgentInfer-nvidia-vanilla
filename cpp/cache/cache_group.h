#pragma once
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace infer {
struct BlockRange { int begin, end; };
struct GroupCacheState;

class CacheGroup {
 public:
  CacheGroup(int id, int block_tokens) : id(id), block_tokens(block_tokens) {}
  virtual ~CacheGroup() = default;
  virtual BlockRange range(int begin, int end) const = 0;
  virtual bool prefix_cacheable() const { return false; }
  virtual bool sliding() const { return false; }
  virtual int write(const GroupCacheState& state, int position) const;
  const int id, block_tokens;
};

class FullCacheGroup : public CacheGroup {
 public:
  using CacheGroup::CacheGroup;
  BlockRange range(int, int end) const override { return {0, (end + block_tokens - 1) / block_tokens}; }
  bool prefix_cacheable() const override { return true; }
};

class WindowCacheGroup : public CacheGroup {
 public:
  WindowCacheGroup(int id, int block_tokens, int window) : CacheGroup(id, block_tokens), window(window) {
    if (window <= 0) throw std::invalid_argument("滑窗必须为正数");
  }
  BlockRange range(int begin, int end) const override {
    return {std::max(0, begin - window + 1) / block_tokens, (end + block_tokens - 1) / block_tokens};
  }
  bool sliding() const override { return true; }
  const int window;
};

class StateCacheGroup : public CacheGroup {
 public:
  explicit StateCacheGroup(int id) : CacheGroup(id, 1) {}
  BlockRange range(int, int) const override { return {0, 1}; }
  int write(const GroupCacheState& state, int position) const override;
};

struct GroupCacheState {
  int first_block = 0;
  std::vector<int> blocks;
};
inline int CacheGroup::write(const GroupCacheState& state, int position) const {
  return state.blocks.at(position / block_tokens - state.first_block) * block_tokens + position % block_tokens;
}
inline int StateCacheGroup::write(const GroupCacheState& state, int) const { return state.blocks.at(0); }
struct GroupCachePlan {
  int group_id = 0;
  std::vector<int> writes, indptr{0}, indices, last_page_len, first_blocks, initialized;
};
}
