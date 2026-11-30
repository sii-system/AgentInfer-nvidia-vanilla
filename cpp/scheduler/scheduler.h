#pragma once
#include "cache/cache_manager.h"
#include "common/request.h"
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace infer {
struct BatchPlan {
  // 纯 CPU 执行描述：Engine 根据这些整数数组构造 GPU metadata，不在此持有 Tensor。
  uint64_t id = 0;
  std::vector<int> slots, tokens, sources, positions;
  std::vector<int> qo_indptr{0};
  std::vector<GroupCachePlan> cache_groups;
  // sample_rows 选取需要 LM head 的输入行，sample_slots 映射回请求槽。
  std::vector<int> sample_rows, sample_slots, top_k;
  // MTP top-k=1 的逐请求验证宽度；普通计划保持为空。
  std::vector<int> speculative_widths;
  // 计划预留量已达到 API max_tokens 时，全部接受就不用再生成草稿；
  // 局部接受仍然可以继续，由引擎按 accepted<width 判断。
  std::vector<int> sample_max_reached;
  std::vector<float> temperature, top_p;
};
struct RequestSlot {
  // cursor 是已安排的输入进度，issued 是已安排采样数，inflight 是未退休计划数。
  int index = -1, cursor = 0, issued = 0, inflight = 0, priority = 0;
  bool terminal = false, prefix_matched = false, prefill_inserted = false;
  std::vector<GroupCacheState> cache_groups;
};
struct RuntimeRequest {
  RuntimeBase base;
  RequestSlot slot;
  RequestTrace trace;
  std::vector<int> input_ids;
};
class BatchScheduler {
  // 请求、逻辑 KV 和组批策略的 CPU 接口；GPU 提交及完成等待交给 Engine。
 public:
  virtual ~BatchScheduler() = default;
  virtual void accept(const std::string& bytes) = 0;
  virtual BatchPlan next() = 0;
  virtual void finish(const BatchPlan& plan, const std::vector<int>& sampled) = 0;
  virtual std::vector<std::string> drain() = 0;
  virtual int active() const = 0;
  virtual int free_pages() const = 0;
};
class ContinuousBatchScheduler : public BatchScheduler {
 public:
  ContinuousBatchScheduler(int pages, int page_size, int max_requests, int max_batch,
                           int token_budget, int max_sequence, int eos_token);
  ContinuousBatchScheduler(std::vector<std::shared_ptr<CacheGroup>> groups, std::vector<int> capacities,
                           bool shared, int max_requests, int max_batch, int token_budget,
                           int max_sequence, int eos_token);
  ContinuousBatchScheduler(std::vector<std::shared_ptr<CacheGroup>> groups, std::vector<int> capacities,
                           bool shared, int max_requests, int max_batch, int token_budget,
                           int max_sequence, std::vector<int> eos_tokens,
                            bool isolate_decode = false, int speculative_width = 1);
  ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
  ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;
  void accept(const std::string& bytes) override;
  BatchPlan next() override;
  void finish(const BatchPlan& plan, const std::vector<int>& sampled) override;
  std::vector<std::string> drain() override;
  int active() const override;
  int free_pages() const override;
  int slot_of(const std::string& uid) const;
 protected:
  int max_batch_, token_budget_, max_sequence_;
  std::vector<int> eos_tokens_;
  uint64_t batch_id_ = 0;
  CacheManager cache_;
  std::vector<std::unique_ptr<RuntimeRequest>> requests_;
  std::vector<int> free_slots_;
  std::deque<int> extend_, prefill_;
  std::unordered_map<std::string, int> ids_;
  std::unordered_set<std::string> canceled_;
  std::vector<std::string> output_;
  bool isolate_decode_ = false;
  int speculative_width_ = 1;
  bool reserve(RuntimeRequest& request, int end);
  bool preempt(int exclude);
  void emit(RuntimeRequest& request, const std::vector<int>& tokens, const std::string& reason);
  void terminate(int index, const std::string& reason);
  void release(int index);
  void trace(RuntimeRequest& request, const std::string& event);
};
using Scheduler = ContinuousBatchScheduler;
}
