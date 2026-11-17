#pragma once
#include <tokenizers_c.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace infer {

inline std::string decode(TokenizerHandle tokenizer, const std::vector<uint32_t>& ids) {
  tokenizers_decode(tokenizer, ids.data(), ids.size(), 1);
  const char* data;
  size_t size;
  tokenizers_get_decode_str(tokenizer, &data, &size);
  return std::string(data, size);
}

struct Detokenizer {
  std::vector<uint32_t> ids;
  std::string prefix, tail;
  size_t prefix_index = 0;
  bool stopped = false;

  std::string append(TokenizerHandle tokenizer, const std::vector<int>& tokens, bool terminal) {
    ids.insert(ids.end(), tokens.begin(), tokens.end());
    auto text = decode(tokenizer, ids);
    if (!terminal && text.ends_with("\xef\xbf\xbd")) return {};
    if (!text.starts_with(prefix)) throw std::logic_error("detokenizer 已发送前缀发生变化");
    auto delta = text.substr(prefix.size());
    if (!terminal && !delta.empty()) {
      // 保留前后两段解码上下文，沿用 tokenizers DecodeStream 的边界推进方式。
      size_t next = ids.size() - prefix_index;
      ids.erase(ids.begin(), ids.begin() + prefix_index);
      prefix = decode(tokenizer, ids);
      prefix_index = next;
    }
    return delta;
  }

  std::string push(TokenizerHandle tokenizer, const std::vector<int>& tokens,
                   const std::vector<std::string>& stops, bool terminal) {
    if (stopped) return {};
    tail += append(tokenizer, tokens, terminal);
    size_t end = tail.size();
    for (const auto& stop : stops) {
      auto match = tail.find(stop);
      if (match != std::string::npos) {
        end = std::min(end, match);
        stopped = true;
      }
    }
    if (!stopped && !terminal) {
      // 只扣住可能匹配 stop 的最长尾缀，已确认文本立即发送。
      for (const auto& stop : stops)
        for (size_t n = 1; n < stop.size() && n <= tail.size(); ++n)
          if (tail.compare(tail.size() - n, n, stop, 0, n) == 0)
            end = std::min(end, tail.size() - n);
    }
    auto delta = tail.substr(0, end);
    tail.erase(0, end);
    if (stopped || terminal) tail.clear();
    return delta;
  }
};

}
