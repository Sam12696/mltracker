"""CLI entry point — starts the tracking server.

Usage:
    python -m mltracker.cli
    mltracker-server   (after pip install -e .)
"""
import argparse
import uvicorn

from mltracker.server.app import create_app
from mltracker.store.local import LocalStore


def main():
    parser = argparse.ArgumentParser(description="mltracker — ML experiment tracking server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on (default: 5000)")
    parser.add_argument("--store", default=".mltracker", help="Path to the tracking store (default: .mltracker)")
    args = parser.parse_args()

    store = LocalStore(root=args.store)
    app = create_app(store=store)

    print(f"\n  mltracker server running at http://{args.host}:{args.port}")
    print(f"  Dashboard:  http://{args.host}:{args.port}/")
    print(f"  API docs:   http://{args.host}:{args.port}/docs")
    print(f"  Store:      {args.store}\n")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
