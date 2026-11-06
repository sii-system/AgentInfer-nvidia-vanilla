#include "common/request.h"
#include "transport/zmq.h"
#include <tokenizers_c.h>
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

struct State { std::vector<uint32_t> ids; std::string emitted; bool stopped = false; };

int main(int argc, char** argv) {
  if (argc != 5) throw std::invalid_argument("参数: tokenizer.json input_endpoint output_endpoint router_endpoint");
  auto blob = infer::read_file(argv[1]);
  auto tokenizer = tokenizers_new_from_str(blob.data(), blob.size());
  infer::Socket input(ZMQ_PULL, argv[2], true), output(ZMQ_PUSH, argv[3], false);
  infer::Socket cancel(ZMQ_PUSH, argv[4], false);
  std::unordered_map<std::string, State> states;
  while (true) {
    auto message = infer::unpack<infer::Output>(*input.receive());
    auto& state = states[message.uid];
    bool terminal = !message.finish_reason.empty();
    if (!state.stopped) {
      // 累计解码后只发新增文本，保留尚不完整的 UTF-8 和可能匹配 stop 的尾缀。
      state.ids.insert(state.ids.end(), message.token_ids.begin(), message.token_ids.end());
      tokenizers_decode(tokenizer, state.ids.data(), state.ids.size(), 1);
      const char* data;
      size_t size;
      tokenizers_get_decode_str(tokenizer, &data, &size);
      std::string text(data, size);
      size_t end = text.size();
      if (!terminal) {
        auto incomplete = text.find("\xef\xbf\xbd");
        if (incomplete != std::string::npos) end = incomplete;
      }
      size_t keep = end;
      for (const auto& stop : message.runtime.request.api.stop) {
        auto match = text.find(stop);
        if (match != std::string::npos) {
          end = std::min(end, match);
          state.stopped = true;
        } else if (!terminal) {
          for (size_t n = 1; n < stop.size() && n <= end; ++n)
            if (text.compare(end - n, n, stop, 0, n) == 0) keep = std::min(keep, end - n);
        }
      }
      end = std::min(end, keep);
      if (end < state.emitted.size()) throw std::logic_error("detokenizer 已发送前缀发生变化");
      message.delta = text.substr(state.emitted.size(), end - state.emitted.size());
      state.emitted = text.substr(0, end);
      if (state.stopped) {
        // 文本命中 stop 后通知 Scheduler 终止，仍等待其在途 GPU 工作退休。
        infer::Envelope envelope;
        envelope.kind = "stop";
        envelope.api.uid = message.uid;
        cancel.send(infer::pack(envelope));
        if (terminal) { message.finish_reason = "stop"; message.runtime.state = "stop"; }
      }
      output.send(infer::pack(message));
    } else if (terminal) {
      message.delta.clear(); message.finish_reason = "stop"; message.runtime.state = "stop";
      output.send(infer::pack(message));
    }
    if (terminal) {
      // Scheduler 退休终态到达后才通知 Router 归还额度，随后清理解码状态。
      infer::Envelope complete;
      complete.kind = "complete";
      complete.api.uid = message.uid;
      cancel.send(infer::pack(complete));
      states.erase(message.uid);
    }
  }
}
