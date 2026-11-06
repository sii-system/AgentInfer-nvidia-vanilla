#include "transport/zmq.h"
#include "common/request.h"
#include <cerrno>
#include <chrono>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace infer {
static void check(bool ok) {
  if (!ok) throw std::runtime_error(zmq_strerror(zmq_errno()));
}
Socket::Socket(int type, const std::string& endpoint, bool bind) {
  context_ = zmq_ctx_new();
  check(context_ != nullptr);
  socket_ = zmq_socket(context_, type);
  check(socket_ != nullptr);
  int linger = 0;
  check(zmq_setsockopt(socket_, ZMQ_LINGER, &linger, sizeof(linger)) == 0);
  check((bind ? zmq_bind(socket_, endpoint.c_str()) : zmq_connect(socket_, endpoint.c_str())) == 0);
}
Socket::~Socket() { zmq_close(socket_); zmq_ctx_term(context_); }
void Socket::send(const std::string& bytes) {
  check(zmq_send(socket_, bytes.data(), bytes.size(), 0) >= 0);
}
std::optional<std::string> Socket::receive(bool wait) {
  zmq_msg_t message;
  zmq_msg_init(&message);
  int size = zmq_msg_recv(&message, socket_, wait ? 0 : ZMQ_DONTWAIT);
  if (size < 0 && zmq_errno() == EAGAIN) {
    // 非阻塞轮询无消息是正常状态，其余通信错误就地抛出。
    zmq_msg_close(&message);
    return std::nullopt;
  }
  check(size >= 0);
  std::string data(static_cast<char*>(zmq_msg_data(&message)), zmq_msg_size(&message));
  zmq_msg_close(&message);
  return data;
}
std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("无法读取文件: " + path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}
double now() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
}
