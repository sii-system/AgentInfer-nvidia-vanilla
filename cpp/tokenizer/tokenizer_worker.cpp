#include "common/request.h"
#include "transport/zmq.h"
#include <tokenizers_cpp.h>
#include <stdexcept>

int main(int argc, char** argv) {
  // 多个 tokenizer 进程共享 PULL 输入分摊请求，分词后交给 Router 选择实例。
  if (argc != 4) throw std::invalid_argument("参数: tokenizer.json input_endpoint output_endpoint");
  auto tokenizer = tokenizers::Tokenizer::FromBlobJSON(infer::read_file(argv[1]));
  infer::Socket input(ZMQ_PULL, argv[2], false), output(ZMQ_PUSH, argv[3], false);
  while (true) {
    auto request = infer::unpack<infer::Envelope>(*input.receive());
    if (request.kind == "submit") {
      request.tokens = tokenizer->Encode(request.api.prompt);
      if (request.tokens.empty()) throw std::invalid_argument("prompt 不得为空");
      request.tokenized_at = infer::now();
    }
    output.send(infer::pack(request));
  }
}
