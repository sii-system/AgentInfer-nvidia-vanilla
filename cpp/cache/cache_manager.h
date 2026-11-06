#pragma once
#include "cache/cache_group.h"
#include "cache/radix_tree.h"

namespace infer {
class CacheManager {
 public:
  CacheManager(std::vector<std::shared_ptr<CacheGroup>> groups, std::vector<int> capacities, bool shared);
  int match(const std::vector<int>& tokens, int limit, std::vector<GroupCacheState>& state);
  bool fits(int begin, int end) const;
  bool reserve(std::vector<GroupCacheState>& state, int begin, int end);
  void append_plan(const std::vector<GroupCacheState>& state, int begin, int end,
                   std::vector<GroupCachePlan>& plans);
  void finish(const std::vector<GroupCachePlan>& plans);
  void release(std::vector<GroupCacheState>& state);
  void insert(const std::vector<int>& tokens, const std::vector<GroupCacheState>& state, int computed);
  int available() const;
  std::vector<int> available_by_group() const;
 private:
  std::vector<std::shared_ptr<CacheGroup>> groups_;
  std::vector<std::shared_ptr<BlockPool>> pools_;
  std::vector<std::unique_ptr<RadixTree>> trees_;
  bool shared_;
  int prefix_alignment_ = 1;
};
}
