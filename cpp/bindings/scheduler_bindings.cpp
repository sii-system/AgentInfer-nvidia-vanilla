#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/shared_ptr.h>
#include "scheduler/scheduler.h"
namespace nb = nanobind;
NB_MODULE(_scheduler, m) {
  // 仅暴露 CPU 计划和调度接口，Tensor 构造留在 Python Engine。
  nb::class_<infer::CacheGroup>(m, "CacheGroup")
    .def_ro("id", &infer::CacheGroup::id)
    .def_ro("block_tokens", &infer::CacheGroup::block_tokens);
  nb::class_<infer::FullCacheGroup, infer::CacheGroup>(m, "FullCacheGroup").def(nb::init<int,int>());
  nb::class_<infer::WindowCacheGroup, infer::CacheGroup>(m, "WindowCacheGroup").def(nb::init<int,int,int>());
  nb::class_<infer::StateCacheGroup, infer::CacheGroup>(m, "StateCacheGroup").def(nb::init<int>());
  nb::class_<infer::GroupCachePlan>(m, "GroupCachePlan")
    .def_ro("group_id", &infer::GroupCachePlan::group_id)
    .def_ro("writes", &infer::GroupCachePlan::writes)
    .def_ro("indptr", &infer::GroupCachePlan::indptr)
    .def_ro("indices", &infer::GroupCachePlan::indices)
    .def_ro("last_page_len", &infer::GroupCachePlan::last_page_len)
    .def_ro("first_blocks", &infer::GroupCachePlan::first_blocks)
    .def_ro("initialized", &infer::GroupCachePlan::initialized);
  nb::class_<infer::BatchPlan>(m, "BatchPlan")
    .def_ro("id", &infer::BatchPlan::id)
    .def_ro("slots", &infer::BatchPlan::slots)
    .def_ro("tokens", &infer::BatchPlan::tokens)
    .def_ro("sources", &infer::BatchPlan::sources)
    .def_ro("positions", &infer::BatchPlan::positions)
    .def_ro("qo_indptr", &infer::BatchPlan::qo_indptr)
    .def_ro("cache_groups", &infer::BatchPlan::cache_groups)
    .def_ro("sample_rows", &infer::BatchPlan::sample_rows)
    .def_ro("sample_slots", &infer::BatchPlan::sample_slots)
    .def_ro("temperature", &infer::BatchPlan::temperature)
    .def_ro("top_p", &infer::BatchPlan::top_p)
    .def_ro("top_k", &infer::BatchPlan::top_k)
    .def_ro("speculative_widths", &infer::BatchPlan::speculative_widths)
    .def_ro("sample_max_reached", &infer::BatchPlan::sample_max_reached);
  nb::class_<infer::BatchScheduler>(m, "BatchScheduler")
    .def("accept", [](infer::BatchScheduler& s, nb::bytes b) { s.accept(std::string(b.c_str(), b.size())); })
    .def("next", &infer::BatchScheduler::next)
    .def("finish", &infer::BatchScheduler::finish)
    .def("drain", [](infer::BatchScheduler& s) { nb::list l; for (auto& b : s.drain()) l.append(nb::bytes(b.data(), b.size())); return l; })
    .def_prop_ro("active", &infer::BatchScheduler::active)
    .def_prop_ro("free_pages", &infer::BatchScheduler::free_pages);
  nb::class_<infer::ContinuousBatchScheduler, infer::BatchScheduler>(m, "ContinuousBatchScheduler")
    .def(nb::init<int,int,int,int,int,int,int>())
    .def(nb::init<std::vector<std::shared_ptr<infer::CacheGroup>>,std::vector<int>,bool,int,int,int,int,int>())
    .def(nb::init<std::vector<std::shared_ptr<infer::CacheGroup>>,std::vector<int>,bool,int,int,int,int,std::vector<int>>())
    .def(nb::init<std::vector<std::shared_ptr<infer::CacheGroup>>,std::vector<int>,bool,int,int,int,int,std::vector<int>,bool>(),
         nb::arg("groups"), nb::arg("capacities"), nb::arg("shared"), nb::arg("max_requests"),
         nb::arg("max_batch"), nb::arg("token_budget"), nb::arg("max_sequence"),
         nb::arg("eos_tokens"), nb::arg("isolate_decode"))
    .def(nb::init<std::vector<std::shared_ptr<infer::CacheGroup>>,std::vector<int>,bool,int,int,int,int,std::vector<int>,bool,int>(),
         nb::arg("groups"), nb::arg("capacities"), nb::arg("shared"), nb::arg("max_requests"),
         nb::arg("max_batch"), nb::arg("token_budget"), nb::arg("max_sequence"),
         nb::arg("eos_tokens"), nb::arg("isolate_decode"), nb::arg("speculative_width") = 1)
    .def("slot_of", &infer::ContinuousBatchScheduler::slot_of);
  m.attr("Scheduler") = m.attr("ContinuousBatchScheduler");
}
