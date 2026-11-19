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

int main() {
  chunk_and_prefix();
  cancel_inflight();
  priority_and_capacity();
}
