#include "common/request.h"
#include "transport/zmq.h"
#include "tokenizer/detokenizer.h"
#include <stdexcept>
#include <unordered_map>

int main(int argc, char** argv) {
  if (argc != 5) throw std::invalid_argument("参数: tokenizer.json input_endpoint output_endpoint router_endpoint");
  auto blob = infer::read_file(argv[1]);
  auto tokenizer = tokenizers_new_from_str(blob.data(), blob.size());
  infer::Socket input(ZMQ_PULL, argv[2], true), output(ZMQ_PUSH, argv[3], false);
  infer::Socket cancel(ZMQ_PUSH, argv[4], false);
  std::unordered_map<std::string, infer::Detokenizer> states;
  while (true) {
    auto message = infer::unpack<infer::Output>(*input.receive());
    auto& state = states[message.uid];
    bool terminal = !message.finish_reason.empty();
    if (!state.stopped) {
      message.delta = state.push(tokenizer, message.token_ids, message.runtime.request.api.stop, terminal);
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
