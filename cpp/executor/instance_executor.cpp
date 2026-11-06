#include "executor/instance_executor.h"
#include "common/request.h"
#include <stdexcept>

namespace infer {
namespace {
struct WireCommand {
  int operation;
  uint64_t sequence, batch_id;
  std::vector<std::string> inputs;
  std::vector<int> sampled;
  MSGPACK_DEFINE(operation, sequence, batch_id, inputs, sampled);
};
struct RankStatus {
  int rank;
  std::string state;
  MSGPACK_DEFINE(rank, state);
};
}
VanillaDPTPInstance::VanillaDPTPInstance(const std::string& endpoint, const std::string& output,
                                       const std::string& ready, int instance_id, int world_size)
    : incoming_(ZMQ_PULL, endpoint, true), output_(ZMQ_PUSH, output, false),
      ready_(ZMQ_PUSH, ready, false), reports_(ZMQ_PULL, endpoint + "-reports", true),
      instance_id_(instance_id), world_size_(world_size) {
  if (world_size <= 0) throw std::invalid_argument("实例 rank 数必须为正数");
  for (int rank = 1; rank < world_size_; ++rank)
    ranks_.push_back(std::make_unique<Socket>(ZMQ_PUSH, endpoint + "-rank" + std::to_string(rank), true));
}
void VanillaDPTPInstance::ready() {
  std::vector<bool> initialized(world_size_, false);
  for (int count = 1; count < world_size_; ++count) {
    auto report = unpack<RankStatus>(*reports_.receive());
    if (report.state != "ready" || report.rank <= 0 || report.rank >= world_size_ || initialized[report.rank])
      throw std::logic_error("rank ready 状态不一致");
    initialized[report.rank] = true;
  }
  ready_.send(std::to_string(instance_id_));
}
void VanillaDPTPInstance::broadcast(RankCommand& command) {
  // 下行命令有序发送，GPU 完成依赖由 Engine 和通信库维护。
  command.sequence = ++sequence_;
  if (ranks_.empty()) return;
  auto payload = pack(WireCommand{int(command.operation), command.sequence, command.batch_id,
                                  command.inputs, command.sampled});
  for (auto& rank : ranks_) rank->send(payload);
}
void VanillaDPTPInstance::pending_limit(int limit) {
  if (limit < 0 || step_) throw std::invalid_argument("在途深度或设置时机无效");
  pending_limit_ = limit;
}
RankCommand VanillaDPTPInstance::next() {
  if (awaiting_ || closed_) throw std::logic_error("实例动作尚未完成或已关闭");
  RankCommand command;
  command.operation = phase_;
  if (phase_ == Operation::Forward) {
    while (command.inputs.size() < 256) {
      auto payload = incoming_.receive(false);
      if (!payload) break;
      command.inputs.push_back(std::move(*payload));
    }
    if (command.inputs.empty() && pending_.empty() && active_ == 0) return {};
    command.batch_id = ++step_;
    broadcast(command);
  } else if (phase_ == Operation::Retire) {
    command.batch_id = pending_.front();
  } else if (phase_ == Operation::Sample) {
    command.batch_id = current_;
    broadcast(command);
  } else throw std::logic_error("实例执行阶段无效");
  issued_ = command;
  awaiting_ = true;
  return command;
}
void VanillaDPTPInstance::complete(const WorkerResult& result) {
  if (!awaiting_ || result.batch_id != issued_.batch_id)
    throw std::logic_error("实例完成结果与当前动作不匹配");
  active_ = result.active;
  if (phase_ == Operation::Forward) {
    current_ = result.has_batch ? result.batch_id : 0;
    // 先提交当前 forward，再退休最早结果，最后提交当前 sample；空闲时排空。
    phase_ = (!pending_.empty() && (pending_.size() >= size_t(pending_limit_) || !current_))
        ? Operation::Retire : (current_ ? Operation::Sample : Operation::Forward);
  } else if (phase_ == Operation::Retire) {
    issued_.sampled = result.sampled;
    broadcast(issued_);
    pending_.pop_front();
    phase_ = current_ ? Operation::Sample : Operation::Forward;
  } else if (phase_ == Operation::Sample) {
    pending_.push_back(current_);
    current_ = 0;
    phase_ = pending_limit_ == 0 ? Operation::Retire : Operation::Forward;
  }
  for (const auto& output : result.outputs) output_.send(output);
  awaiting_ = false;
}
void VanillaDPTPInstance::close() {
  if (closed_) return;
  RankCommand command;
  command.operation = Operation::Stop;
  broadcast(command);
  closed_ = true;
}
RankChannel::RankChannel(const std::string& endpoint, int rank)
    : incoming_(ZMQ_PULL, endpoint + "-rank" + std::to_string(rank), false),
      reports_(ZMQ_PUSH, endpoint + "-reports", false), rank_(rank) {}
void RankChannel::ready() { reports_.send(pack(RankStatus{rank_, "ready"})); }
RankCommand RankChannel::receive() {
  auto wire = unpack<WireCommand>(*incoming_.receive());
  if (wire.sequence != sequence_ + 1 || wire.operation < int(Operation::Forward) ||
      wire.operation > int(Operation::Stop) || wire.operation == int(Operation::Idle))
    throw std::logic_error("rank 控制命令顺序无效");
  sequence_ = wire.sequence;
  return {Operation(wire.operation), wire.sequence, wire.batch_id,
          std::move(wire.inputs), std::move(wire.sampled)};
}
void RankChannel::close() { reports_.send(pack(RankStatus{rank_, "stopped"})); }
}
