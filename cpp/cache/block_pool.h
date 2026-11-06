#pragma once
#include <vector>
namespace infer {
class BlockPool {
  // 只管理 block ID、所属缓存组和引用；GPU storage 由 Engine 管理。
 public:
  explicit BlockPool(int blocks);
  int allocate(int group = 0);
  void retain(int page);
  void release(int page);
  int references(int page) const;
  int available() const;
  int capacity() const;
  int owner(int block) const;
 private:
  std::vector<int> refs_, free_, owners_;
};
}
