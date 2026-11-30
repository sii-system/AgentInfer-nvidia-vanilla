#include "scheduler/scheduler.h"
#include <cassert>
#include <stdexcept>

using namespace infer;

static Envelope request(const std::string& uid, std::vector<int> tokens, int count) {
  Envelope e;
  e.api.uid = uid; e.api.max_tokens = count; e.api.temperature = 0;
  e.api.profile = true; e.tokens = std::move(tokens);
  return e;
}

static void chunk_and_prefix() {
  ContinuousBatchScheduler s(16, 2, 4, 2, 2, 32, 99);
  auto e = request("first", {1, 2, 3, 4, 5}, 2);
  s.accept(pack(e));
  auto p = s.next();
  assert(p.tokens == std::vector<int>({1, 2}) && p.sample_slots.empty());
  s.finish(p, {});
  p = s.next();
  assert(p.tokens == std::vector<int>({3, 4}) && p.sample_slots.empty());
  s.finish(p, {});
  p = s.next();
  assert(p.tokens == std::vector<int>({5}) && p.sample_rows == std::vector<int>({0}));
  bool rejected = false;
  try { s.finish(p, {-1}); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  s.finish(p, {7});
  p = s.next();
  assert(p.tokens == std::vector<int>({-1}) && p.positions == std::vector<int>({5}));
  assert(p.sources == p.slots);
  s.finish(p, {8});
  assert(s.active() == 0);
  auto output = s.drain();
  assert(output.size() == 3);
  auto final = unpack<Output>(output.back());
  assert(final.finish_reason == "length" && final.runtime.output_ids == std::vector<int>({7, 8}));
  assert(!final.trace.events.empty());
  e.api.uid = "prefix"; e.api.max_tokens = 1;
  s.accept(pack(e));
  p = s.next();
  assert(p.positions == std::vector<int>({4}));
  s.finish(p, {99});
  final = unpack<Output>(s.drain().back());
  assert(final.finish_reason == "stop" && final.cache_hit_tokens == 4);
}

static void cancel_inflight() {
  ContinuousBatchScheduler s(16, 2, 1, 1, 8, 32, 99);
  s.accept(pack(request("cancel", {1, 2, 3}, 5)));
  auto first = s.next(), second = s.next();
  assert(first.slots == second.slots && !second.sample_slots.empty());
  assert(s.slot_of("cancel") == first.slots[0]);
  Envelope cancel;
  cancel.kind = "cancel"; cancel.api.uid = "cancel";
  s.accept(pack(cancel));
  assert(s.active() == 1 && s.slot_of("cancel") == first.slots[0] && s.next().slots.empty());
  s.finish(first, {6});
  assert(s.active() == 1 && s.drain().empty());
  s.finish(second, {7});
  assert(s.active() == 0 && s.slot_of("cancel") == -1);
  auto output = s.drain();
  assert(output.size() == 1);
  auto final = unpack<Output>(output.back());
  assert(final.finish_reason == "cancelled" && final.runtime.output_ids.empty());
  s.accept(pack(request("reuse", {5, 6}, 1)));
  auto p = s.next();
  assert(p.slots == first.slots && s.slot_of("reuse") == p.slots[0]);
  s.finish(p, {8});
  assert(s.active() == 0);
}

static void priority_and_capacity() {
  ContinuousBatchScheduler s(16, 2, 4, 1, 4, 8, 99);
  auto low = request("low", {1, 2}, 3), high = request("high", {3, 4}, 3);
  high.api.priority = 1;
  s.accept(pack(low)); s.accept(pack(high));
  auto p = s.next();
  assert(p.tokens == std::vector<int>({3, 4, 1, 2}));
  s.finish(p, {6, 7});
  p = s.next();
  assert(p.slots.size() == 1 && p.slots[0] == 1);
  s.finish(p, {8});
  s.accept(pack(request("large", {1, 2, 3, 4, 5, 6, 7, 8}, 1)));
  assert(s.slot_of("large") == -1);
  auto final = unpack<Output>(s.drain().back());
  assert(final.uid == "large" && final.finish_reason == "capacity");
}

static void concurrent_shared_prefix() {
  ContinuousBatchScheduler s(64, 64, 8, 8, 64, 256, 99);
  auto first = request("long-first", {1, 2}, 2);
  auto second = request("long-second", {1, 2}, 1);
  first.tokens.resize(128); second.tokens.resize(128);
  for (int i = 0; i < 64; ++i) {
    first.tokens[i] = second.tokens[i] = i;
    first.tokens[i + 64] = 1000 + i;
    second.tokens[i + 64] = 2000 + i;
  }
  // 两个请求在首个 prefix 完成前就进入队列，第二个仍必须命中随后写入的 prefix。
  s.accept(pack(first)); s.accept(pack(second));
  auto p = s.next();
  assert(p.tokens.size() == 64 && p.tokens.front() == 0 && p.sample_slots.empty());
  s.finish(p, {});
  p = s.next();
  assert(p.tokens.size() == 64 && p.tokens.front() == 1000 && p.sample_slots.size() == 1);
  s.finish(p, {77});
  // 第二个请求命中64 token prefix，只需计算自己的随机尾，不能从头重复计算。
  p = s.next();
  assert(p.positions.size() >= 2 && p.positions[1] == 64 && p.tokens[1] == 2000);
  assert(p.positions.back() == 126);
  s.finish(p, {88});
  p = s.next();
  assert(p.tokens.size() >= 1 && p.tokens.back() == 2063);
  s.finish(p, {89});
  bool matched = false;
  for (const auto& bytes : s.drain()) {
    auto output = unpack<Output>(bytes);
    if (output.uid == "long-second" && output.finish_reason == "length") {
      assert(output.cache_hit_tokens == 64);
      matched = true;
    }
  }
  assert(matched);
}

static void isolate_decode_phase() {
  auto group = std::make_shared<FullCacheGroup>(0, 64);
  ContinuousBatchScheduler s({group}, {64}, true, 8, 8, 64, 256,
                              std::vector<int>{99}, true);
  s.accept(pack(request("active", std::vector<int>(128, 7), 2)));
  auto p = s.next();
  assert(p.tokens == std::vector<int>(64, 7));
  s.finish(p, {});
  p = s.next();
  assert(p.tokens == std::vector<int>(64, 7) && p.sample_slots.size() == 1);
  s.finish(p, {77});
  // 前一条已进 decode，新到来的长 prefill 不能进入同一个 GPU plan。
  s.accept(pack(request("waiting", std::vector<int>(128, 8), 2)));
  p = s.next();
  assert(p.tokens == std::vector<int>({-1}) && p.positions == std::vector<int>({128}));
  s.finish(p, {88});
  p = s.next();
  assert(p.tokens == std::vector<int>(64, 8) && p.sample_slots.empty());
  s.finish(p, {});
  p = s.next();
  assert(p.tokens == std::vector<int>(64, 8) && p.sample_slots.size() == 1);
  s.finish(p, {89});
  p = s.next();
  assert(p.tokens == std::vector<int>({-1}) && p.sample_slots.size() == 1);
  s.finish(p, {90});
  assert(s.active() == 0);
}

static void speculative_accept_and_reject() {
  auto group = std::make_shared<FullCacheGroup>(0, 64);
  ContinuousBatchScheduler s({group}, {64}, true, 4, 4, 16, 256,
                              std::vector<int>{99}, false, 2);
  s.accept(pack(request("spec", {1, 2, 3}, 10)));
  auto p = s.next();
  assert(p.speculative_widths == std::vector<int>({1}));
  s.finish(p, {7});

  p = s.next();
  assert(p.tokens == std::vector<int>({-1, -1}));
  assert(p.positions == std::vector<int>({3, 4}));
  assert(p.sample_slots == std::vector<int>({0}));
  assert(p.sample_rows == std::vector<int>({0, 1}));
  assert(p.speculative_widths == std::vector<int>({2}));
  s.finish(p, {8, -1});  // 草稿拒绝：只退休 target 的修正 token。
  p = s.next();
  assert(p.positions == std::vector<int>({4, 5}));
  s.finish(p, {9, 10});  // 草稿命中：同轮退休两个 token。
  p = s.next();
  assert(p.positions == std::vector<int>({6, 7}));
  s.finish(p, {11, 12});
  p = s.next();
  assert(p.positions == std::vector<int>({8, 9}));
  s.finish(p, {13, 14});
  p = s.next();
  assert(p.positions == std::vector<int>({10, 11}));
  s.finish(p, {15, -1});
  p = s.next();
  assert(p.positions == std::vector<int>({11}));
  assert(p.speculative_widths == std::vector<int>({1}));
  s.finish(p, {16});
  assert(s.active() == 0);
  auto final = unpack<Output>(s.drain().back());
  assert(final.runtime.output_ids == std::vector<int>({7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
  assert(final.finish_reason == "length");
}

static void speculative_truncates_after_eos() {
  auto group = std::make_shared<FullCacheGroup>(0, 64);
  ContinuousBatchScheduler s({group}, {64}, true, 1, 1, 16, 256,
                              std::vector<int>{99}, false, 2);
  s.accept(pack(request("eos", {1, 2}, 64)));
  auto p = s.next();
  s.finish(p, {7});
  p = s.next();
  s.finish(p, {99, 8});
  assert(s.active() == 0);
  auto final = unpack<Output>(s.drain().back());
  assert(final.runtime.output_ids == std::vector<int>({7, 99}));
}

int main() {
  chunk_and_prefix();
  speculative_accept_and_reject();
  speculative_truncates_after_eos();
  cancel_inflight();
  priority_and_capacity();
  concurrent_shared_prefix();
  isolate_decode_phase();
}
