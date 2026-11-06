#pragma once
#include "transport/zmq.h"
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace infer {
enum class Operation { Forward, Retire, Sample, Idle, Stop };
struct RankCommand {
  // 命令只持有 CPU 数据；阶段是否拆分及跨 rank 分发由具体 Executor 决定。
  Operation operation = Operation::Idle;
  uint64_t sequence = 0, batch_id = 0;
  std::vector<std::string> inputs;
  std::vector<int> sampled;
};
struct WorkerResult {
  uint64_t batch_id = 0;
  bool has_batch = false;
  int active = 0;
  std::vector<int> sampled;
  std::vector<std::string> outputs;
};
class InstanceExecutor {
 public:
  virtual ~InstanceExecutor() = default;
  virtual void ready() = 0;
  virtual RankCommand next() = 0;
  virtual void complete(const WorkerResult& result) = 0;
  virtual void close() = 0;
};
class VanillaDPTPInstance : public InstanceExecutor {
 public:
  VanillaDPTPInstance(const std::string& endpoint, const std::string& output,
                     const std::string& ready, int instance_id, int world_size);
  void ready() override;
  RankCommand next() override;
  void complete(const WorkerResult& result) override;
  void close() override;
  void pending_limit(int limit);
 protected:
  void broadcast(RankCommand& command);
  Socket incoming_, output_, ready_, reports_;
  int instance_id_, world_size_, active_ = 0, pending_limit_ = 2;
  uint64_t sequence_ = 0, step_ = 0, current_ = 0;
  Operation phase_ = Operation::Forward;
  RankCommand issued_;
  bool awaiting_ = false, closed_ = false;
  std::deque<uint64_t> pending_;
  std::vector<std::unique_ptr<Socket>> ranks_;
};
class RankChannel {
 public:
  RankChannel(const std::string& endpoint, int rank);
  void ready();
  RankCommand receive();
  void close();
 private:
  Socket incoming_, reports_;
  int rank_;
  uint64_t sequence_ = 0;
};
}
