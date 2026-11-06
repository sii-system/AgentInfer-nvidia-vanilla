#pragma once
#include "transport/zmq.h"
#include <memory>
#include <string>
#include <vector>

namespace infer {
class Router {
  // 独立前端进程，负责请求归属与实例额度；不参与实例内 batch 或 GPU 调度。
 public:
  Router(const std::string& input, const std::string& output, int capacity,
         const std::vector<std::string>& instances);
  virtual ~Router() = default;
  virtual void run();
 protected:
  virtual int choose_instance(const std::vector<int>& loads, int cursor) const = 0;
  Socket input_, output_;
  int capacity_;
  std::vector<std::unique_ptr<Socket>> instances_;
};
class LeastLoadedRouter : public Router {
 public:
  using Router::Router;
 protected:
  int choose_instance(const std::vector<int>& loads, int cursor) const override;
};
}
