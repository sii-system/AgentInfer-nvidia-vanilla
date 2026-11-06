import argparse

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="assets/qwen3-0.6b")
    args = parser.parse_args()
    snapshot_download("Qwen/Qwen3-0.6B", local_dir=args.output,
                      allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])


if __name__ == "__main__":
    main()
