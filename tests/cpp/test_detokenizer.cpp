#include "common/request.h"
#include "transport/zmq.h"
#include "tokenizer/detokenizer.h"
#include <cassert>
#include <chrono>
#include <iostream>

static std::vector<int> encode(TokenizerHandle tokenizer, const std::string& text) {
  TokenizerEncodeResult result;
  tokenizers_encode(tokenizer, text.data(), text.size(), 0, &result);
  std::vector<int> ids(result.token_ids, result.token_ids + result.len);
  tokenizers_free_encode_results(&result, 1);
  return ids;
}

static void check(TokenizerHandle tokenizer, const std::vector<int>& ids,
                  const std::vector<std::string>& stops = {}) {
  auto expected = infer::decode(tokenizer, std::vector<uint32_t>(ids.begin(), ids.end()));
  size_t end = expected.size();
  for (const auto& stop : stops) end = std::min(end, expected.find(stop));
  bool stopped = end < expected.size();
  expected.resize(end);
  for (size_t batch : {1, 2, 7, 64}) {
    for (bool terminal_tokens : {false, true}) {
      infer::Detokenizer state;
      std::string text;
      for (size_t start = 0; start < ids.size(); start += batch) {
        size_t finish = std::min(start + batch, ids.size());
        text += state.push(tokenizer, std::vector<int>(ids.begin() + start, ids.begin() + finish),
                           stops, terminal_tokens && finish == ids.size());
        assert(expected.starts_with(text));
      }
      if (!terminal_tokens || ids.empty()) text += state.push(tokenizer, {}, stops, true);
      assert(text == expected);
      assert(state.stopped == stopped);
    }
  }
}

static void correctness(TokenizerHandle tokenizer) {
  for (const auto& text : {"你好，世界！🙂中文与 English 混合。", " leading  spaces\n\tend ",
                           "def f(x):\n    return x + 1\n", "replacement � inside �",
                           "<|im_start|>assistant\n你好<|im_end|>", "", "🙂"})
    check(tokenizer, encode(tokenizer, text));
  auto unicode = encode(tokenizer, "你好🙂�");
  for (size_t n = 0; n <= unicode.size(); ++n)
    check(tokenizer, std::vector<int>(unicode.begin(), unicode.begin() + n));
  auto ids = encode(tokenizer, "你好🙂STOP结束ABABA trailing");
  for (const auto& stops : std::vector<std::vector<std::string>>{
           {"STOP"}, {"结束"}, {"ABAB", "ABA"}, {"trailing-longer", "trailing-more"},
           {"TOP结束", "STOP"}, {"STO", "ST"}, {"你好"}})
    check(tokenizer, ids, stops);
  for (size_t n = 0; n <= ids.size(); ++n)
    check(tokenizer, std::vector<int>(ids.begin(), ids.begin() + n), {"STOP", "ABABA"});
}

static void benchmark(TokenizerHandle tokenizer) {
  auto pattern = encode(tokenizer, " hello 世界🙂\n");
  for (size_t length : {1024, 4096, 16384, 32768}) {
    std::vector<int> ids;
    for (size_t i = 0; i < length; ++i) ids.push_back(pattern[i % pattern.size()]);
    auto expected = infer::decode(tokenizer, std::vector<uint32_t>(ids.begin(), ids.end()));
    auto start = std::chrono::steady_clock::now();
    infer::Detokenizer state;
    size_t peak = 0;
    std::string text;
    for (int id : ids) {
      text += state.push(tokenizer, {id}, {"not-a-stop"}, false);
      peak = std::max(peak, state.ids.size());
      assert(state.tail.size() < std::string("not-a-stop").size());
    }
    text += state.push(tokenizer, {}, {"not-a-stop"}, true);
    auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    assert(text == expected);
    assert(peak < 64);
    start = std::chrono::steady_clock::now();
    std::vector<uint32_t> history;
    for (int id : ids) {
      history.push_back(id);
      infer::decode(tokenizer, history);
    }
    auto full = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "tokens=" << length << " incremental_ms=" << elapsed << " full_ms=" << full
              << " peak_context=" << peak << std::endl;
  }
}

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) throw std::invalid_argument("参数: tokenizer.json [--bench]");
  auto blob = infer::read_file(argv[1]);
  auto tokenizer = tokenizers_new_from_str(blob.data(), blob.size());
  correctness(tokenizer);
  std::cout << "detokenizer correctness passed" << std::endl;
  if (argc == 3) {
    assert(std::string(argv[2]) == "--bench");
    benchmark(tokenizer);
  }
  tokenizers_free(tokenizer);
}
