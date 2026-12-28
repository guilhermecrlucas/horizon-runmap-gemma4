"""Run the product's serve() in its own process with the CPU fake engine (E0 only).

Usage: python tests/fake_serve.py [--port N] [--fail-open] [--open-s S] [--block-s S] [--endless] [--variant A|B]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fakes  # noqa: E402

from horizon_gemma4.server import serve  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--max-queue", type=int, default=4)
    p.add_argument("--queue-timeout", type=int, default=300)
    p.add_argument("--fail-open", action="store_true")
    p.add_argument("--open-s", type=float, default=0.0)
    p.add_argument("--block-s", type=float, default=0.0)
    p.add_argument("--endless", action="store_true")
    args = p.parse_args()
    from horizon_gemma4.requests import lab_variant
    from horizon_gemma4.server import DEFAULT_VARIANT

    variant = lab_variant(DEFAULT_VARIANT)

    def factory():
        return fakes.FakeEngine(variant=variant, context=args.context, open_s=args.open_s,
                                fail_open=args.fail_open, block_s=args.block_s, endless=args.endless)

    return serve(args, factory=factory)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")
