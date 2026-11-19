import argparse
import json

from ..weight_cache_rpc import request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["serve", "status", "stop"])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    if args.operation == "serve":
        from .server import serve

        assert args.checkpoint
        serve(args.checkpoint, args.socket)
    else:
        print(json.dumps(request(args.socket, args.operation), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
