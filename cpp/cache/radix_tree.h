#pragma once
#include "cache/block_pool.h"
#include <map>
#include <memory>
#include <span>
#include <vector>
#include <cstdint>
namespace infer {
class RadixTree {
  // 按整页复用前缀；压缩节点可保存多页，树的页引用独立于活动请求。
 public:
  RadixTree(BlockPool& allocator, int page_size);
  std::vector<int> match(const std::vector<int>& tokens, int limit);
  void insert(const std::vector<int>& tokens, const std::vector<int>& pages, int computed);
  // 返回实际释放的页数，整段淘汰可能超过 needed。
  int evict(int needed = 1);
 private:
  struct PageLess {
    using is_transparent = void;
    bool operator()(std::span<const int> a, std::span<const int> b) const;
  };
  struct Node {
    // children 用子节点的首整页作为 key，tokens/pages 保存整段压缩前缀。
    std::vector<int> tokens, pages;
    Node* parent = nullptr;
    uint64_t touched = 0;
    std::map<std::vector<int>, std::unique_ptr<Node>, PageLess> children;
  };
  Node* split(Node* node, int length);
  std::pair<Node*, int> walk(const std::vector<int>& tokens, int limit,
                             std::vector<int>* pages = nullptr);
  BlockPool& allocator_;
  int page_size_;
  uint64_t clock_ = 0;
  Node root_;
};
}
