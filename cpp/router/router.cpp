#include "common/request.h"
#include "router/router.h"
#include <algorithm>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace infer {
namespace {
struct Route {
  // API 关闭与 Scheduler 完全退休是两个独立状态，均确认后才移除 UID。
  int instance = -1;
  bool submitted = false, cancelled = false, closed = false, retired = false;
};

void cancel_waiting(const infer::Envelope& request, infer::Socket& output) {
  infer::Output result;
  result.uid = request.api.uid;
  result.prompt_tokens = request.tokens.size();
  result.finish_reason = result.runtime.state = "cancelled";
  result.runtime.request = request;
  result.runtime.finished_at = infer::now();
  output.send(infer::pack(result));
}
}
Router::Router(const std::string& input, const std::string& output, int capacity,
               const std::vector<std::string>& instances)
    : input_(ZMQ_PULL, input, true), output_(ZMQ_PUSH, output, false), capacity_(capacity) {
  if (capacity <= 0 || instances.empty()) throw std::invalid_argument("Router 实例容量必须为正数");
  for (const auto& endpoint : instances)
    instances_.push_back(std::make_unique<Socket>(ZMQ_PUSH, endpoint, false));
}
int LeastLoadedRouter::choose_instance(const std::vector<int>& loads, int cursor) const {
  // loads 统计已分配且未退休请求；从 cursor 开始扫描实现同负载轮转。
  int best = -1;
  for (int offset = 0; offset < int(loads.size()); ++offset) {
    int i = (cursor + offset) % loads.size();
    if (loads[i] < capacity_ && (best < 0 || loads[i] < loads[best])) best = i;
  }
  return best;
}

void Router::run() {
  int cursor = 0;
  auto& input = input_;
  auto& output = output_;
  auto& workers = instances_;
  std::vector<int> loads(workers.size(), 0);
  std::unordered_map<std::string, Route> routes;
  std::deque<infer::Envelope> waiting;
  while (true) {
    auto request = infer::unpack<infer::Envelope>(*input.receive());
    const auto uid = request.api.uid;
    if (request.kind == "submit") {
      auto& route = routes[uid];
      if (route.submitted) throw std::logic_error("重复请求 UID");
      route.submitted = true;
      request.instance = -1;
      if (route.cancelled) cancel_waiting(request, output);
      else waiting.push_back(std::move(request));
    } else if (request.kind == "cancel") {
      auto& route = routes[uid];
      route.closed = true;
      if (!route.retired && !route.cancelled) {
        route.cancelled = true;
        if (route.instance >= 0) workers[route.instance]->send(infer::pack(request));
        else {
          auto pending = std::find_if(waiting.begin(), waiting.end(), [&](const auto& r) { return r.api.uid == uid; });
          if (pending != waiting.end()) {
            cancel_waiting(*pending, output);
            waiting.erase(pending);
          }
        }
      }
    } else if (request.kind == "close") {
      auto route = routes.find(uid);
      // 请求可能已经完成并移除 uid；迟到的 close 是幂等清理而不是新请求。
      if (route != routes.end()) route->second.closed = true;
    } else if (request.kind == "stop") {
      auto route = routes.find(uid);
      if (route != routes.end() && !route->second.retired && route->second.instance >= 0)
        workers[route->second.instance]->send(infer::pack(request));
    } else if (request.kind == "complete") {
      // 只有 detokenizer 确认 Scheduler 退休，才归还额度；HTTP 结束不代表 KV 可释放。
      auto route = routes.find(uid);
      if (route != routes.end() && !route->second.retired) {
        route->second.retired = true;
        if (route->second.instance >= 0 && --loads[route->second.instance] < 0)
          throw std::logic_error("实例额度重复释放");
      }
    } else throw std::invalid_argument("未知 Router 消息");
    if (std::getenv("INFER_ROUTER_TRACE")) {
      // 并发尾请求不退休时，用它区分“router 额度/队列”与 Engine/PP 问题。
      std::cerr << "ROUTER kind=" << request.kind << " uid=" << uid
                << " loads=" << (loads.empty() ? -1 : loads[0])
                << " waiting=" << waiting.size() << " routes=" << routes.size()
                << std::endl;
    }

    // API close/cancel 与 detokenizer stop/complete 分别保持发送顺序，收到两侧终态后才移除 UID。
    auto route = routes.find(uid);
    if (route != routes.end() && route->second.closed && route->second.retired) routes.erase(route);
    while (!waiting.empty()) {
      int instance = choose_instance(loads, cursor);
      if (instance < 0) break;
      auto next = std::max_element(waiting.begin(), waiting.end(),
                                  [](const auto& a, const auto& b) { return a.api.priority < b.api.priority; });
      next->instance = instance;
      // UID 一经分配就固定归属，后续 cancel/stop 转发到同一实例。
      next->routed_at = infer::now();
      routes.at(next->api.uid).instance = instance;
      ++loads[instance]; cursor = (instance + 1) % workers.size();
      workers[instance]->send(infer::pack(*next));
      waiting.erase(next);
    }
  }
}
}
