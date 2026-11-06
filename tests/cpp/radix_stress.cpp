#include "cache/radix_tree.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
// 缓存压力与计时检查，按需运行。
static double micros(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
static void check(bool valid) {
  if (!valid) throw std::runtime_error("Radix 压测的页映射或引用计数不一致");
}
static uint64_t fingerprint(const std::vector<int>& tokens, int begin, int size) {
  uint64_t hash = 1469598103934665603ULL;
  for (int i = begin; i < begin + size; ++i) hash = (hash ^ uint32_t(tokens[i])) * 1099511628211ULL;
  return hash;
}
static int evict(infer::RadixTree& tree, infer::BlockPool& allocator, int needed) {
  int before = allocator.available();
#ifdef RADIX_BASELINE
  while (allocator.available() - before < needed && tree.evict()) {}
#else
  tree.evict(needed);
#endif
  return allocator.available() - before;
}
static double percentile(std::vector<double> values, double fraction) {
  if (values.empty()) return 0;
  std::sort(values.begin(), values.end());
  return values[std::min(values.size() - 1, size_t(fraction * (values.size() - 1)))];
}
static void distribution(const char* name, const std::vector<double>& values) {
  double mean = values.empty() ? 0 : std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  std::cout << '"' << name << "\":{\"mean_us\":" << mean
            << ",\"p50_us\":" << percentile(values, .50)
            << ",\"p95_us\":" << percentile(values, .95)
            << ",\"p99_us\":" << percentile(values, .99)
            << ",\"max_us\":" << percentile(values, 1.0) << '}';
}

int main(int argc, char** argv) {
  if (argc != 7) throw std::invalid_argument("参数：页数 请求数 上下文长度 共享前缀长度 在途请求数 page_size");
  int capacity = std::stoi(argv[1]), iterations = std::stoi(argv[2]);
  int context = std::stoi(argv[3]), shared = std::stoi(argv[4]);
  int inflight = std::stoi(argv[5]), page_size = std::stoi(argv[6]);
  check(page_size > 0 && context > shared && shared >= 0 && context % page_size == 0 && shared % page_size == 0);
  check(iterations > inflight && inflight > 0 && capacity > (inflight + 1) * context / page_size);
  infer::BlockPool allocator(capacity);
  infer::RadixTree tree(allocator, page_size);
  struct Request { std::vector<int> tokens, pages; };
  std::deque<Request> active;
  std::vector<uint64_t> content(capacity);
  std::vector<double> acquire, pressured, unpressured, insert, matching, eviction;
  uint64_t hits = 0, retired = 0, released = 0;
  auto retire = [&] {
    auto& req = active.front();
    auto start = Clock::now();
    tree.insert(req.tokens, req.pages, context);
    insert.push_back(micros(start));
    for (int page : req.pages) allocator.release(page);
    active.pop_front(); ++retired;
  };
  auto started = Clock::now();
  for (int i = 0; i < iterations; ++i) {
    if (int(active.size()) == inflight) retire();
    int key = i;
    if (i % 5 == 4 && i > inflight + 5) key = (i - inflight - 5) / 5 * 5;
    Request req;
    req.tokens.resize(context);
    for (int j = 0; j < context; ++j)
      req.tokens[j] = j < shared ? j + 100 : 1000000 + (key % 100000) * context + j;
    auto begin = Clock::now(), phase = begin;
    req.pages = tree.match(req.tokens, context);
    matching.push_back(micros(phase));
    size_t matched = req.pages.size(); hits += matched * page_size;
    int needed = context / page_size - int(matched);
    bool pressure = needed > allocator.available();
    if (pressure) {
      phase = Clock::now();
      released += evict(tree, allocator, needed - allocator.available());
      eviction.push_back(micros(phase));
    }
    check(allocator.available() >= needed);
    for (int j = 0; j < needed; ++j) req.pages.push_back(allocator.allocate());
    auto elapsed = micros(begin);
    acquire.push_back(elapsed);
    (pressure ? pressured : unpressured).push_back(elapsed);
    for (size_t j = 0; j < req.pages.size(); ++j) {
      int page = req.pages[j];
      auto expected = fingerprint(req.tokens, j * page_size, page_size);
      if (j < matched) check(content[page] == expected && allocator.references(page) >= 2);
      else content[page] = expected;
    }
    active.push_back(std::move(req));
    // 淘汰其他请求缓存时，仍在使用的物理页必须保持原映射。
    for (const auto& live : active)
      for (size_t j = 0; j < live.pages.size(); ++j)
        check(content[live.pages[j]] == fingerprint(live.tokens, j * page_size, page_size));
  }
  while (!active.empty()) retire();
  evict(tree, allocator, capacity);
  check(allocator.available() == capacity && retired == uint64_t(iterations) && !pressured.empty());
  for (int i = 0; i < capacity; ++i) check(allocator.references(i) == 0);
  double elapsed_s = micros(started) / 1e6;
  std::cout << std::setprecision(10) << "{\"pages\":" << capacity << ",\"requests\":" << iterations
            << ",\"context\":" << context << ",\"shared_prefix\":" << shared << ",\"inflight\":" << inflight
            << ",\"page_size\":" << page_size << ",\"pressure_events\":" << pressured.size()
            << ",\"matched_tokens\":" << hits << ",\"released_pages\":" << released
            << ",\"elapsed_s\":" << elapsed_s << ",\"all_pages_reclaimed\":true,";
  distribution("acquire", acquire); std::cout << ',';
  distribution("acquire_under_pressure", pressured); std::cout << ',';
  distribution("acquire_without_pressure", unpressured); std::cout << ',';
  distribution("match", matching); std::cout << ',';
  distribution("insert", insert); std::cout << ',';
  distribution("evict", eviction); std::cout << "}\n";
}
