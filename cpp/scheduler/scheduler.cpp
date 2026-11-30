#include "scheduler/scheduler.h"
#include <algorithm>
#include <stdexcept>

namespace infer {
ContinuousBatchScheduler::ContinuousBatchScheduler(int pages, int page_size, int max_requests, int max_batch,
                     int token_budget, int max_sequence, int eos_token)
    : ContinuousBatchScheduler({std::make_shared<FullCacheGroup>(0, page_size)}, {pages}, true,
          max_requests, max_batch, token_budget, max_sequence, eos_token) {}
ContinuousBatchScheduler::ContinuousBatchScheduler(std::vector<std::shared_ptr<CacheGroup>> groups,
                     std::vector<int> capacities, bool shared, int max_requests, int max_batch,
                     int token_budget, int max_sequence, int eos_token)
    : ContinuousBatchScheduler(std::move(groups), std::move(capacities), shared, max_requests,
          max_batch, token_budget, max_sequence, std::vector<int>{eos_token}) {}
ContinuousBatchScheduler::ContinuousBatchScheduler(std::vector<std::shared_ptr<CacheGroup>> groups,
                     std::vector<int> capacities, bool shared, int max_requests, int max_batch,
                     int token_budget, int max_sequence, std::vector<int> eos_tokens, bool isolate_decode,
                     int speculative_width)
    : max_batch_(max_batch), token_budget_(token_budget), max_sequence_(max_sequence), eos_tokens_(std::move(eos_tokens)),
      isolate_decode_(isolate_decode), speculative_width_(speculative_width),
       cache_(std::move(groups), std::move(capacities), shared), requests_(max_requests) {
  if (max_requests <= 0 || max_batch <= 0 || token_budget <= 0 || speculative_width_ <= 0)
    throw std::invalid_argument("调度容量与投机验证宽度必须为正数");
  for (int i = max_requests - 1; i >= 0; --i) free_slots_.push_back(i);
}
void ContinuousBatchScheduler::trace(RuntimeRequest& r, const std::string& event) {
  if (r.base.request.api.profile) r.trace.events.emplace_back(event, now());
}
void ContinuousBatchScheduler::emit(RuntimeRequest& r, const std::vector<int>& tokens, const std::string& reason) {
  Output o;
  o.uid = r.base.request.api.uid; o.token_ids = tokens; o.finish_reason = reason;
  o.runtime.request.instance = r.base.request.instance;
  o.prompt_tokens = r.base.request.tokens.size(); o.completion_tokens = r.base.output_ids.size();
  o.cache_hit_tokens = r.base.cache_hit_tokens;
  if (!reason.empty()) {
    r.base.computed_tokens = r.slot.cursor; r.base.slot = r.slot.index;
    r.base.cache_groups.clear();
    for (size_t i = 0; i < r.slot.cache_groups.size(); ++i) {
      const auto& group = r.slot.cache_groups[i];
      r.base.cache_groups.push_back({int(i), group.first_block, group.blocks});
    }
    o.runtime = r.base;
  }
  else o.runtime.request.api.stop = r.base.request.api.stop;
  if (!reason.empty()) o.trace = r.trace;
  output_.push_back(pack(o));
}
void ContinuousBatchScheduler::accept(const std::string& bytes) {
  auto envelope = unpack<Envelope>(bytes);
  const std::string uid = envelope.api.uid;
  if (envelope.kind == "cancel" || envelope.kind == "stop") {
    auto found = ids_.find(uid);
    if (found == ids_.end()) {
      if (envelope.kind == "cancel") canceled_.insert(uid);
      return;
    }
    terminate(found->second, envelope.kind == "stop" ? "stop" : "cancelled"); return;
  }
  if (envelope.kind != "submit") throw std::invalid_argument("未知请求消息");
  if (canceled_.erase(uid)) return;
  if (ids_.contains(uid)) throw std::invalid_argument("重复请求 UID");
  if (envelope.tokens.empty() || envelope.api.max_tokens <= 0) throw std::invalid_argument("请求长度无效");
  auto request = std::make_unique<RuntimeRequest>();
  auto& r = *request; r.base.request = std::move(envelope); r.base.admitted_at = now();
  r.input_ids = r.base.request.tokens; r.slot.priority = r.base.request.api.priority;
  trace(r, "admitted");
  if (free_slots_.empty() || r.input_ids.size() >= size_t(max_sequence_) ||
      !cache_.fits(r.input_ids.size() - 1, r.input_ids.size())) {
    r.base.state = "capacity"; r.base.finished_at = now(); emit(r, {}, "capacity"); return;
  }
  int index = free_slots_.back(); free_slots_.pop_back(); r.slot.index = index;
  // match 延迟到首次实际调度：若较早请求刚完成同一 prefix，后来的请求就能命中，
  // 而不是在无法复用的 accept 时机把 cursor 固化为 0。
  ids_[uid] = index; requests_[index] = std::move(request); prefill_.push_back(index);
}
void ContinuousBatchScheduler::release(int index) {
  auto& r = *requests_.at(index);
  if (r.slot.inflight) throw std::logic_error("在途请求不可释放");
  // 请求最终退休时一次性插入完整 KV 页；普通 decode 不逐 token 维护 Radix Tree。
  auto known = r.base.request.tokens;
  known.insert(known.end(), r.base.output_ids.begin(), r.base.output_ids.end());
  cache_.insert(known, r.slot.cache_groups, r.slot.cursor);
  r.base.finished_at = now(); trace(r, "released"); emit(r, {}, r.base.state);
  cache_.release(r.slot.cache_groups);
  ids_.erase(r.base.request.api.uid); requests_[index].reset(); free_slots_.push_back(index);
  std::erase(extend_, index); std::erase(prefill_, index);
}
void ContinuousBatchScheduler::terminate(int index, const std::string& reason) {
  auto& r = *requests_.at(index);
  if (r.slot.terminal) return;
  r.slot.terminal = true; r.base.state = reason;
  trace(r, reason);
  // 终止先停止追加结果；所有在途计划退休后才能重用槽位与 KV 页。
  if (!r.slot.inflight) release(index);
}
bool ContinuousBatchScheduler::preempt(int exclude) {
  // 只抢占无在途引用的请求，之后用 prompt 加已生成 token 重新 prefill。
  int victim = -1;
  for (int i = 0; i < int(requests_.size()); ++i) {
    auto* r = requests_[i].get();
    if (i == exclude || !r || r->slot.inflight || r->slot.terminal || !r->slot.cursor) continue;
    if (victim < 0 || r->slot.priority < requests_[victim]->slot.priority) victim = i;
  }
  if (victim < 0) return false;
  auto& r = *requests_[victim];
  cache_.release(r.slot.cache_groups);
  r.slot.cursor = 0; r.slot.prefix_matched = false; r.slot.prefill_inserted = false;
  r.slot.issued = r.base.output_ids.size();
  r.input_ids = r.base.request.tokens;
  r.input_ids.insert(r.input_ids.end(), r.base.output_ids.begin(), r.base.output_ids.end());
  ++r.base.preemptions; trace(r, "preempted"); r.base.state = "prefill";
  std::erase(extend_, victim); std::erase(prefill_, victim); prefill_.push_back(victim);
  return true;
}
bool ContinuousBatchScheduler::reserve(RuntimeRequest& r, int end) {
  while (!cache_.reserve(r.slot.cache_groups, r.slot.cursor, end)) {
    if (!preempt(r.slot.index)) return false;
  }
  return true;
}
BatchPlan ContinuousBatchScheduler::next() {
  BatchPlan p; p.id = ++batch_id_;
  int budget = token_budget_, decodes = 0;
  // 共享长前缀时先完成一个 prompt，后续请求才能复用本段已完成的 KV；
  // decode 的请求不受这个限制，保持 decode 优先调度。
  int active_prefill = -1;
  for (int index : prefill_) {
    if (!requests_[index]) continue;
    const auto& slot = requests_[index]->slot;
    if (requests_[index]->input_ids.size() > size_t(token_budget_) &&
        slot.cursor < int(requests_[index]->input_ids.size()) && slot.inflight) {
      active_prefill = index; break;
    }
  }
  // 队列快照允许内存压力下的抢占安全地调整原队列。
  std::vector<int> candidates(extend_.begin(), extend_.end());
  candidates.insert(candidates.end(), prefill_.begin(), prefill_.end());
  std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
    // decode 优先，其余 budget 用于 chunked prefill；同类按优先级稳定排序。
    bool ad = requests_[a]->slot.cursor >= int(requests_[a]->input_ids.size());
    bool bd = requests_[b]->slot.cursor >= int(requests_[b]->input_ids.size());
    if (ad != bd) return ad > bd;
    return requests_[a]->slot.priority > requests_[b]->slot.priority;
  });
  for (int index : candidates) {
    if (!requests_[index]) continue;
    auto& r = *requests_[index]; auto& s = r.slot;
    if (s.terminal || s.issued >= r.base.request.api.max_tokens) continue;
    if (budget == 0) break;
    bool decode = s.cursor >= int(r.input_ids.size());
    // GLM 长上下文 DSA 会把所有请求的页表打成 MQA 的公共列维；开启隔离时
    // 先完成已有 decode，再把 chunk budget 整体留给一个长 prefill。
    if (isolate_decode_ && !decode && decodes > 0) break;
    bool long_prefill = r.input_ids.size() > size_t(token_budget_);
    if (!decode && long_prefill && active_prefill >= 0 && active_prefill != index) continue;
    if (!decode && !s.prefix_matched) {
      // 最后一个 prompt token 必须重新计算以产生 logits，缓存匹配只覆盖它之前的整页。
      s.cursor = cache_.match(r.input_ids, r.input_ids.size() - 1, s.cache_groups);
      r.base.cache_hit_tokens = s.cursor;
      s.prefix_matched = true;
      decode = s.cursor >= int(r.input_ids.size());
      if (long_prefill) active_prefill = index;
    }
    if (decode && decodes >= max_batch_) continue;
    int n = decode ? std::min({speculative_width_, budget,
                               r.base.request.api.max_tokens - s.issued})
                   : std::min(budget, int(r.input_ids.size()) - s.cursor);
    if (n > budget) continue;
    int end = s.cursor + n;
    int reserved_end = end + (speculative_width_ > 1 && end >= int(r.input_ids.size()) ? 1 : 0);
    if (reserved_end > max_sequence_ ||
        (decode && !cache_.fits(s.cursor, reserved_end))) {
      terminate(index, "capacity"); continue;
    }
    if (!decode && !cache_.fits(s.cursor, reserved_end)) {
      int low = 0, high = n;
      while (low < high) {
        int middle = (low + high + 1) / 2;
        if (cache_.fits(s.cursor, s.cursor + middle + 1)) low = middle;
        else high = middle - 1;
      }
      if (!low) { terminate(index, "capacity"); continue; }
      n = low; end = s.cursor + n;
    }
    // MTP 的草稿状态在新采样 token 位置 p+1，而主模型验证只覆盖到 p。
    // 物理缓存要给这一非输出 slack slot 留槽，但下面的 append_plan 不把
    // 它计入逻辑长度或可见历史；真正的 accepted 数仍在 finish 时回滚。
    if (!reserve(r, end + (speculative_width_ > 1 && end >= int(r.input_ids.size()) ? 1 : 0)))
      continue;
    if (decode) ++decodes;
    p.slots.push_back(index);
    for (int pos = s.cursor; pos < end; ++pos) {
      // decode 用负数占位，后端按 sources 中的请求槽取得上一轮采样输入。
      p.tokens.push_back(decode ? -1 : r.input_ids[pos]);
      p.sources.push_back(decode ? index : 0); p.positions.push_back(pos);
    }
    p.qo_indptr.push_back(p.tokens.size());
    cache_.append_plan(s.cache_groups, s.cursor, end, p.cache_groups);
    if (speculative_width_ > 1 && end >= int(r.input_ids.size())) {
      if (decode)
        for (int row = int(p.tokens.size()) - n; row < int(p.tokens.size()); ++row)
          p.sample_rows.push_back(row);
      p.speculative_widths.push_back(decode ? n : 1);
      p.sample_max_reached.push_back(
          s.issued + (decode ? n : 1) >= r.base.request.api.max_tokens);
    }
    if (end >= int(r.input_ids.size())) {
      // prompt 的 KV 已完成即可供同一批后续 prefill 复用，不必等整个 decode 完成。
      if (!s.prefill_inserted) {
        cache_.insert(r.input_ids, s.cache_groups, r.input_ids.size());
        s.prefill_inserted = true;
      }
      if (!decode || speculative_width_ == 1)
        p.sample_rows.push_back(p.tokens.size() - 1);
      p.sample_slots.push_back(index);
      p.temperature.push_back(r.base.request.api.temperature);
      p.top_p.push_back(r.base.request.api.top_p); p.top_k.push_back(r.base.request.api.top_k);
      s.issued += decode ? n : 1; r.base.state = "extend";
      std::erase(prefill_, index);
      if (std::find(extend_.begin(), extend_.end(), index) == extend_.end()) extend_.push_back(index);
    }
    s.cursor = end; ++s.inflight; budget -= n; trace(r, "batch_begin:" + std::to_string(p.id));
  }
  return p;
}
void ContinuousBatchScheduler::finish(const BatchPlan& plan, const std::vector<int>& sampled) {
  // 普通计划一请求一采样；投机计划每请求有 width 个位置，尾部用 -1 填充。
  // 宽度是 C++ 计划的 CPU 契约，Python 不通过铺平数组推断有效长度。
  if (plan.speculative_widths.empty()) {
    if (sampled.size() != plan.sample_slots.size()) throw std::invalid_argument("采样结果数量不匹配");
    if (std::any_of(sampled.begin(), sampled.end(), [](int token) { return token < 0; }))
      throw std::invalid_argument("采样 token 必须非负");
  } else if (plan.speculative_widths.size() != plan.sample_slots.size()) {
    throw std::invalid_argument("投机宽度数必须与采样请求数一致");
  } else {
    size_t offset = 0;
    for (int width : plan.speculative_widths) {
      if (width <= 0 || width > speculative_width_ || offset + width > sampled.size())
        throw std::invalid_argument("投机采样宽度非法");
      if (sampled[offset] < 0) throw std::invalid_argument("投机首 token 不能空缺");
      for (int i = 1; i < width; ++i) {
        if (sampled[offset + i - 1] < 0 && sampled[offset + i] >= 0)
          throw std::invalid_argument("投机采样不能跳过中间位置");
      }
      offset += width;
    }
    if (offset != sampled.size()) throw std::invalid_argument("投机采样结果数量不匹配");
  }
  for (int index : plan.slots) {
    auto& r = *requests_.at(index);
    if (r.slot.inflight <= 0) throw std::logic_error("BatchPlan 重复退休");
  }
  cache_.finish(plan.cache_groups);
  for (int index : plan.slots) {
    auto& r = *requests_.at(index);
    --r.slot.inflight; trace(r, "batch_end:" + std::to_string(plan.id));
  }
  size_t offset = 0;
  for (size_t i = 0; i < plan.sample_slots.size(); ++i) {
    int index = plan.sample_slots[i]; auto& r = *requests_[index];
    int width = plan.speculative_widths.empty() ? 1 : plan.speculative_widths[i];
    std::vector<int> accepted;
    for (int j = 0; j < width; ++j) {
      int token = sampled[offset + j];
      if (token < 0) break;
      accepted.push_back(token);
      if (std::find(eos_tokens_.begin(), eos_tokens_.end(), token) != eos_tokens_.end() &&
          !r.base.request.api.ignore_eos)
        break;
      if (r.base.output_ids.size() + accepted.size() >= size_t(r.base.request.api.max_tokens))
        break;
    }
    offset += width;
    // 修正 token 已给出时，剩余草稿不能留在逻辑序列里；末 token 到 EOS
    // 时也按真实输出数回退。空白 row 的物理缓存可暂时保留，但该位置下次必被重写。
    r.slot.cursor -= width - int(accepted.size());
    r.slot.issued -= width - int(accepted.size());
    if (r.slot.terminal) continue;
    r.base.output_ids.insert(r.base.output_ids.end(), accepted.begin(), accepted.end());
    if (!r.base.first_token_at) r.base.first_token_at = now();
    if (!accepted.empty()) emit(r, accepted, "");
    int token = accepted.back();
    if (std::find(eos_tokens_.begin(), eos_tokens_.end(), token) != eos_tokens_.end() &&
        !r.base.request.api.ignore_eos) terminate(index, "stop");
    else if (r.base.output_ids.size() >= size_t(r.base.request.api.max_tokens)) terminate(index, "length");
  }
  for (int index : plan.slots)
    if (requests_[index] && requests_[index]->slot.terminal && !requests_[index]->slot.inflight) release(index);
}
std::vector<std::string> ContinuousBatchScheduler::drain() { auto messages = std::move(output_); output_.clear(); return messages; }
int ContinuousBatchScheduler::active() const { return ids_.size(); }
int ContinuousBatchScheduler::free_pages() const { return cache_.available(); }
int ContinuousBatchScheduler::slot_of(const std::string& uid) const {
  auto found = ids_.find(uid);
  return found == ids_.end() ? -1 : found->second;
}
}
