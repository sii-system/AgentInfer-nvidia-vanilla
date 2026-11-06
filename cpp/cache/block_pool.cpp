#include "cache/block_pool.h"
#include <stdexcept>
namespace infer {
BlockPool::BlockPool(int pages) : refs_(pages, 0), owners_(pages, -1) {
  if (pages <= 0) throw std::invalid_argument("num_pages 必须为正数");
  for (int i = pages - 1; i >= 0; --i) free_.push_back(i);
}
int BlockPool::allocate(int group) {
  if (free_.empty()) throw std::runtime_error("KV 页不足");
  int page = free_.back(); free_.pop_back(); refs_[page] = 1; owners_[page] = group; return page;
}
void BlockPool::retain(int page) {
  if (refs_.at(page) <= 0) throw std::logic_error("保留未分配的 KV 页");
  ++refs_[page];
}
void BlockPool::release(int page) {
  if (refs_.at(page) <= 0) throw std::logic_error("重复释放 KV 页");
  if (--refs_[page] == 0) { owners_[page] = -1; free_.push_back(page); }
}
int BlockPool::references(int page) const { return refs_.at(page); }
int BlockPool::available() const { return free_.size(); }
int BlockPool::capacity() const { return refs_.size(); }
int BlockPool::owner(int page) const { return owners_.at(page); }
}
