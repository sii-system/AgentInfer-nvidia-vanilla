#include "executor/instance_executor.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
namespace nb = nanobind;
namespace {
nb::list bytes_list(const std::vector<std::string>& items) {
  // 请求和输出是 msgpack 二进制，显式返回 bytes，避免按 UTF-8 字符串转换。
  nb::list result;
  for (const auto& item : items) result.append(nb::bytes(item.data(), item.size()));
  return result;
}
}
NB_MODULE(_runtime, m) {
  using namespace infer;
  nb::enum_<Operation>(m, "Operation")
    .value("FORWARD", Operation::Forward).value("RETIRE", Operation::Retire)
    .value("SAMPLE", Operation::Sample).value("IDLE", Operation::Idle).value("STOP", Operation::Stop);
  nb::class_<RankCommand>(m, "RankCommand")
    .def_ro("operation", &RankCommand::operation)
    .def_ro("sequence", &RankCommand::sequence)
    .def_ro("batch_id", &RankCommand::batch_id)
    .def_prop_ro("inputs", [](const RankCommand& c) { return bytes_list(c.inputs); })
    .def_ro("sampled", &RankCommand::sampled);
  nb::class_<WorkerResult>(m, "WorkerResult")
    .def("__init__", [](WorkerResult* r, uint64_t batch, bool has_batch, int active,
                        const std::vector<int>& sampled, nb::list outputs) {
      new (r) WorkerResult{batch, has_batch, active, sampled, {}};
      for (nb::handle item : outputs) {
        auto bytes = nb::cast<nb::bytes>(item);
        r->outputs.emplace_back(bytes.c_str(), bytes.size());
      }
    });
  nb::class_<InstanceExecutor>(m, "InstanceExecutor")
    // 阻塞通信期间释放 GIL；动作返回后再由 Python Worker 提交 GPU 工作。
    .def("ready", &InstanceExecutor::ready, nb::call_guard<nb::gil_scoped_release>())
    .def("next", &InstanceExecutor::next, nb::call_guard<nb::gil_scoped_release>())
    .def("complete", &InstanceExecutor::complete, nb::call_guard<nb::gil_scoped_release>())
    .def("close", &InstanceExecutor::close, nb::call_guard<nb::gil_scoped_release>());
  nb::class_<VanillaDPTPInstance, InstanceExecutor>(m, "VanillaDPTPInstance")
    .def(nb::init<const std::string&, const std::string&, const std::string&, int, int>())
    .def("pending_limit", &VanillaDPTPInstance::pending_limit);
  nb::class_<RankChannel>(m, "RankChannel")
    .def(nb::init<const std::string&, int>())
    .def("ready", &RankChannel::ready, nb::call_guard<nb::gil_scoped_release>())
    .def("receive", &RankChannel::receive, nb::call_guard<nb::gil_scoped_release>())
    .def("close", &RankChannel::close, nb::call_guard<nb::gil_scoped_release>());
}
