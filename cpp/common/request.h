#pragma once
#include <msgpack.hpp>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace infer {
// 跨语言前端协议使用 msgpack map，字段名与 Python API 生成的字典一致。
struct ApiRequest {
  std::string uid, prompt;
  int max_tokens = 128;
  double temperature = 1, top_p = 1;
  int top_k = 0, priority = 0;
  bool ignore_eos = false, profile = false;
  double created_at = 0;
  std::vector<std::string> stop;
  MSGPACK_DEFINE_MAP(uid, prompt, max_tokens, temperature, top_p, top_k, priority,
                     ignore_eos, profile, created_at, stop);
};
struct ReplayInput {
  std::vector<int> output_ids, step_offsets;
  MSGPACK_DEFINE_MAP(output_ids, step_offsets);
};
struct Envelope {
  // 请求及 cancel/stop/close/complete 共用信封，UID 贯穿前端与调度生命周期。
  std::string kind = "submit";
  ApiRequest api;
  std::vector<int> tokens;
  double tokenized_at = 0, routed_at = 0;
  int instance = -1;
  ReplayInput replay;
  MSGPACK_DEFINE_MAP(kind, api, tokens, tokenized_at, routed_at, instance, replay);
};
struct CacheGroupRecord {
  int group_id = 0, first_block = 0;
  std::vector<int> blocks;
  MSGPACK_DEFINE_MAP(group_id, first_block, blocks);
};
struct RuntimeBase {
  // 可归档的完整请求状态；热路径槽位和可选事件记录在 Scheduler 中独立维护。
  Envelope request;
  std::vector<int> output_ids;
  double admitted_at = 0, first_token_at = 0, finished_at = 0;
  int cache_hit_tokens = 0, preemptions = 0;
  int computed_tokens = 0, slot = -1;
  std::vector<CacheGroupRecord> cache_groups;
  std::string state = "prefill";
  MSGPACK_DEFINE_MAP(request, output_ids, admitted_at, first_token_at, finished_at,
                     cache_hit_tokens, preemptions, computed_tokens, slot, cache_groups, state);
};
struct RequestTrace {
  std::vector<std::pair<std::string, double>> events;
  MSGPACK_DEFINE_MAP(events);
};
struct Output {
  // 中间输出携带 token 增量，退休终态再携带完整 RuntimeBase 和 Trace。
  std::string uid, delta, finish_reason;
  std::vector<int> token_ids;
  int prompt_tokens = 0, completion_tokens = 0, cache_hit_tokens = 0;
  RuntimeBase runtime;
  RequestTrace trace;
  MSGPACK_DEFINE_MAP(uid, delta, finish_reason, token_ids, prompt_tokens,
                     completion_tokens, cache_hit_tokens, runtime, trace);
};
template <class T> std::string pack(const T& value) {
  msgpack::sbuffer buffer;
  msgpack::pack(buffer, value);
  return {buffer.data(), buffer.size()};
}
template <class T> T unpack(const std::string& data) {
  return msgpack::unpack(data.data(), data.size()).get().as<T>();
}
double now();
}
