"""Launch the combined Surgical Desmoker Frontend + Backend web application."""
from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Surgical Desmoker Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--ckpt", default=None, help="Optional path to trained .pt checkpoint")
    parser.add_argument(
        "--mae-pretrained",
        action="store_true",
        help="Use pretrained ViT-B MAE backbone when no checkpoint is loaded",
    )
    args = parser.parse_args()

    if args.ckpt:
        os.environ["DESMOKER_CKPT"] = args.ckpt
    if args.mae_pretrained:
        os.environ["DESMOKER_MAE_PRETRAINED"] = "1"

    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
