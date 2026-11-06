#include "cache/radix_tree.h"
#include <algorithm>
#include <stdexcept>
namespace infer {
RadixTree::RadixTree(BlockPool& allocator, int page_size)
    : allocator_(allocator), page_size_(page_size) {
  if (page_size <= 0) throw std::invalid_argument("page_size 必须为正数");
}
bool RadixTree::PageLess::operator()(std::span<const int> a, std::span<const int> b) const {
  return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
}
RadixTree::Node* RadixTree::split(Node* node, int length) {
  auto parent = node->parent;
  auto it = parent->children.find(std::span(node->tokens.data(), page_size_));
  auto prefix = std::make_unique<Node>();
  prefix->parent = parent; prefix->touched = node->touched;
  prefix->tokens.assign(node->tokens.begin(), node->tokens.begin() + length);
  prefix->pages.assign(node->pages.begin(), node->pages.begin() + length / page_size_);
  node->tokens.erase(node->tokens.begin(), node->tokens.begin() + length);
  node->pages.erase(node->pages.begin(), node->pages.begin() + length / page_size_);
  node->parent = prefix.get();
  std::vector<int> key(node->tokens.begin(), node->tokens.begin() + page_size_);
  prefix->children.emplace(std::move(key), std::move(it->second));
  it->second = std::move(prefix);
  return it->second.get();
}
std::pair<RadixTree::Node*, int> RadixTree::walk(const std::vector<int>& tokens, int limit,
                                               std::vector<int>* pages) {
  limit = std::min(limit, int(tokens.size()));
  limit -= limit % page_size_;
  Node* node = &root_;
  int pos = 0;
  while (pos < limit) {
    auto it = node->children.find(std::span(tokens.data() + pos, page_size_));
    if (it == node->children.end()) break;
    Node* child = it->second.get();
    int length = std::min(limit - pos, int(child->tokens.size()));
    auto mismatch = std::mismatch(child->tokens.begin(), child->tokens.begin() + length,
                                  tokens.begin() + pos);
    length = int(mismatch.first - child->tokens.begin()) / page_size_ * page_size_;
    // 首整页是 children 的 key，后续匹配在整页边界拆分。
    if (length < int(child->tokens.size())) child = split(child, length);
    child->touched = ++clock_;
    if (pages) pages->insert(pages->end(), child->pages.begin(), child->pages.end());
    pos += length; node = child;
  }
  return {node, pos};
}
std::vector<int> RadixTree::match(const std::vector<int>& tokens, int limit) {
  std::vector<int> pages;
  walk(tokens, limit, &pages);
  // 命中只共享物理页，给新活动请求增加引用，不复制 KV 内容。
  for (int page : pages) allocator_.retain(page);
  return pages;
}
void RadixTree::insert(const std::vector<int>& tokens, const std::vector<int>& pages, int computed) {
  int count = std::min({computed / page_size_, int(tokens.size()) / page_size_, int(pages.size())});
  auto [node, pos] = walk(tokens, count * page_size_);
  if (pos < count * page_size_) {
    auto child = std::make_unique<Node>();
    child->tokens.assign(tokens.begin() + pos, tokens.begin() + count * page_size_);
    child->pages.assign(pages.begin() + pos / page_size_, pages.begin() + count);
    child->parent = node; child->touched = ++clock_;
    for (int page : child->pages) allocator_.retain(page);
    std::vector<int> key(child->tokens.begin(), child->tokens.begin() + page_size_);
    node->children.emplace(std::move(key), std::move(child));
  }
}
int RadixTree::evict(int needed) {
  if (needed <= 0) return 0;
  struct Candidate { Node* node; int pages; };
  auto newer = [](const Candidate& a, const Candidate& b) {
    if (a.node->touched != b.node->touched) return a.node->touched > b.node->touched;
    return a.node->pages.front() > b.node->pages.front();
  };
  std::vector<Candidate> heap;
  auto candidate = [&](Node* node) {
    // 引用为 1 表示仅树持有；只释放叶节点中没有活动请求保护的连续尾部。
    int tail = int(node->pages.size());
    while (tail > 0 && allocator_.references(node->pages[tail - 1]) == 1) --tail;
    int count = int(node->pages.size()) - tail;
    if (count) heap.push_back({node, count});
  };
  std::vector<Node*> pending{&root_};
  while (!pending.empty()) {
    Node* node = pending.back(); pending.pop_back();
    if (node != &root_ && node->children.empty()) candidate(node);
    else for (auto& [key, child] : node->children) pending.push_back(child.get());
  }
  std::make_heap(heap.begin(), heap.end(), newer);
  // 一次遍历建立 LRU 堆，整段驱逐；父节点新成为叶子后直接加入堆。
  int freed = 0;
  while (freed < needed && !heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), newer);
    auto [node, count] = heap.back(); heap.pop_back();
    int keep = int(node->pages.size()) - count;
    for (int i = keep; i < int(node->pages.size()); ++i) allocator_.release(node->pages[i]);
    freed += count;
    if (keep) {
      node->pages.resize(keep); node->tokens.resize(keep * page_size_);
    } else {
      Node* parent = node->parent;
      parent->children.erase(parent->children.find(std::span(node->tokens.data(), page_size_)));
      if (parent != &root_ && parent->children.empty()) {
        auto size = heap.size(); candidate(parent);
        if (heap.size() != size) std::push_heap(heap.begin(), heap.end(), newer);
      }
    }
  }
  return freed;
}
}
