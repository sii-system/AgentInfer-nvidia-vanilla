#include "cache/radix_tree.h"
#include "cache/cache_manager.h"
#include <cassert>
#include <iostream>
#include <numeric>

static void grouped_pools() {
  auto groups = std::vector<std::shared_ptr<infer::CacheGroup>>{
      std::make_shared<infer::FullCacheGroup>(0, 2), std::make_shared<infer::FullCacheGroup>(1, 4)};
  for (bool shared : {true, false}) {
    infer::CacheManager cache(groups, shared ? std::vector<int>{8} : std::vector<int>{4, 4}, shared);
    std::vector<infer::GroupCacheState> state;
    std::vector<int> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    assert(cache.match(tokens, 7, state) == 0);
    assert(cache.reserve(state, 0, 8));
    if (shared) for (int a : state[0].blocks) for (int b : state[1].blocks) assert(a != b);
    auto snapshot = state[0].blocks;
    int available = cache.available();
    assert(!cache.reserve(state, 8, 20));
    assert(state[0].blocks == snapshot && cache.available() == available);
    cache.insert(tokens, state, 8);
    cache.release(state);
    assert(cache.match(tokens, 7, state) == 4);
    assert(state[0].blocks.size() == 2 && state[1].blocks.size() == 1);
    cache.release(state);
  }
  infer::CacheManager window({std::make_shared<infer::WindowCacheGroup>(0, 2, 2)}, {3}, true);
  std::vector<infer::GroupCacheState> state;
  window.match({}, 0, state);
  assert(window.reserve(state, 0, 2));
  std::vector<infer::GroupCachePlan> first, second;
  window.append_plan(state, 0, 2, first);
  assert(window.reserve(state, 2, 4));
  window.append_plan(state, 2, 4, second);
  assert(window.reserve(state, 4, 6));
  assert(window.available() == 0);
  assert(!window.reserve(state, 6, 8));
  window.finish(first); window.finish(second);
  assert(window.reserve(state, 6, 8));
  window.release(state);
  assert(window.available() == 3);
  infer::CacheManager recurrent({std::make_shared<infer::StateCacheGroup>(0)}, {1}, true);
  state.clear(); recurrent.match({}, 0, state);
  assert(recurrent.reserve(state, 0, 8));
  std::vector<infer::GroupCachePlan> state_plan;
  recurrent.append_plan(state, 0, 8, state_plan);
  assert(state_plan[0].initialized.size() == 1 && state_plan[0].writes.size() == 8);
  assert(recurrent.reserve(state, 8, 16) && recurrent.available() == 0);
  assert(state[0].blocks[0] == state_plan[0].initialized[0]);
  recurrent.release(state);
  assert(recurrent.available() == 1);
  infer::BlockPool ownership(1);
  int id = ownership.allocate(0); ownership.retain(id); ownership.release(id);
  assert(ownership.owner(id) == 0 && ownership.available() == 0);
  ownership.release(id);
  assert(ownership.allocate(1) == id && ownership.owner(id) == 1);
}

static void compressed_prefixes() {
  infer::BlockPool allocator(16);
  infer::RadixTree tree(allocator, 2);
  std::vector<int> a{1, 2, 3, 4, 5, 6, 7, 8}, b{1, 2, 3, 4, 9, 10, 11, 12};
  auto insert = [&](const std::vector<int>& tokens) {
    std::vector<int> pages;
    for (int i = 0; i < 4; ++i) pages.push_back(allocator.allocate());
    tree.insert(tokens, pages, 8);
    for (int page : pages) allocator.release(page);
  };
  insert(a); insert(b);
  assert(allocator.available() == 10);
  auto first = tree.match(a, 8), second = tree.match(b, 8);
  assert(first.size() == 4 && second.size() == 4);
  assert(first[0] == second[0] && first[1] == second[1] && first[2] != second[2]);
  assert(tree.evict(16) == 0);
  for (int page : first) allocator.release(page);
  assert(tree.evict(1) == 2);
  auto partial = tree.match(a, 8);
  assert(partial.size() == 2);
  for (int page : partial) allocator.release(page);
  for (int page : second) allocator.release(page);
  assert(tree.evict(16) == 4 && allocator.available() == 16);
}

static void protected_suffix() {
  infer::BlockPool allocator(8);
  infer::RadixTree tree(allocator, 2);
  std::vector<int> tokens(8), pages;
  std::iota(tokens.begin(), tokens.end(), 100);
  for (int i = 0; i < 4; ++i) pages.push_back(allocator.allocate());
  tree.insert(tokens, pages, 8);
  for (int page : pages) allocator.release(page);
  allocator.retain(pages[1]);
  assert(tree.evict(0) == 0);
  assert(tree.evict(1) == 2);
  auto prefix = tree.match(tokens, 8);
  assert(prefix.size() == 2 && prefix[0] == pages[0] && prefix[1] == pages[1]);
  assert(tree.evict(8) == 0);
  for (int page : prefix) allocator.release(page);
  allocator.release(pages[1]);
  assert(tree.evict(8) == 2 && allocator.available() == 8);
}

static void recency() {
  infer::BlockPool allocator(8);
  infer::RadixTree tree(allocator, 2);
  std::vector<int> a(8, 10), b(8, 20);
  for (const auto& tokens : {a, b}) {
    std::vector<int> pages;
    for (int i = 0; i < 4; ++i) pages.push_back(allocator.allocate());
    tree.insert(tokens, pages, 8);
    for (int page : pages) allocator.release(page);
  }
  auto hot = tree.match(a, 8);
  for (int page : hot) allocator.release(page);
  assert(tree.evict(1) == 4);
  assert(tree.match(b, 8).empty());
  auto limited = tree.match(a, 3);
  assert(limited.size() == 1 && limited[0] == hot[0]);
  for (int page : limited) allocator.release(page);
  assert(tree.evict(8) == 4 && allocator.available() == 8);
}

int main() {
  infer::BlockPool allocator(4);
  infer::RadixTree tree(allocator, 2);
  int a = allocator.allocate(), b = allocator.allocate();
  tree.insert({10, 11, 12, 13}, {a, b}, 4);
  allocator.release(a); allocator.release(b);
  assert(allocator.available() == 2);
  auto prefix = tree.match({10, 11, 12, 99}, 4);
  assert(prefix == std::vector<int>{a});
  assert(allocator.references(a) == 2);
  assert(tree.evict());
  assert(allocator.available() == 3);
  assert(!tree.evict());
  allocator.release(a);
  assert(tree.evict());
  assert(allocator.available() == 4);
  assert(tree.match({10, 11}, 2).empty());
  int c = allocator.allocate();
  tree.insert({20}, {c}, 1);
  allocator.release(c);
  assert(allocator.available() == 4);
  compressed_prefixes(); protected_suffix(); recency(); grouped_pools();
  std::cout << "KV references, compressed prefixes, protected pages and batched LRU eviction: passed\n";
}
