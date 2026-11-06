#pragma once
#include <string>
#include <optional>
#include <zmq.h>

namespace infer {
class Socket {
  // RAII 管理单个 ZeroMQ socket 及其 context，消息内容由调用方序列化。
 public:
  Socket(int type, const std::string& endpoint, bool bind);
  ~Socket();
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  void send(const std::string& bytes);
  std::optional<std::string> receive(bool wait = true);
 private:
  void* context_;
  void* socket_;
};
std::string read_file(const std::string& path);
}
