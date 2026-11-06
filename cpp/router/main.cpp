#include "router/router.h"
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc < 5)
    throw std::invalid_argument("参数: input_endpoint detokenize_endpoint max_requests instance_endpoints...");
  infer::LeastLoadedRouter router(argv[1], argv[2], std::stoi(argv[3]),
                                  std::vector<std::string>(argv + 4, argv + argc));
  router.run();
}
