"""`difflet serve-text`: OpenAI-compatible serving for block-diffusion text models (LLaDA2).

    DIFFLET_BACKEND=cpu difflet serve-text --model-id inclusionAI/LLaDA2.0-mini --slots 8 --port 8000
    curl localhost:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}]}'

One resident model; up to --slots requests decode together, one forward per step (step-level
batching); more requests wait in a queue of --max-queued (then 429).

Trainium, tensor parallel over 4 NeuronCores (trn2.3xlarge):
    torchrun --nproc-per-node 4 -m difflet.cli.main serve-text --backend neuron \
        --model-id inclusionAI/LLaDA2.0-mini --slots 8
Rank 0 serves HTTP and schedules; ranks 1-3 follow its forwards.
"""

from __future__ import annotations

import argparse
import logging
import os

TEXT_MODELS = {
    "inclusionAI/LLaDA2.0-mini": "llada2",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="difflet serve-text", description=__doc__.split("\n")[0])
    p.add_argument(
        "--model-id", required=True, help="a text model id, or a local checkpoint directory"
    )
    p.add_argument(
        "--model-path",
        default=None,
        help="local checkpoint directory (default: download --model-id)",
    )
    p.add_argument("--revision", default=None)
    p.add_argument(
        "--backend", default=os.environ.get("DIFFLET_BACKEND", "cpu"), choices=["cpu", "neuron"]
    )
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--slots", type=int, default=8, help="requests decoded together in one forward")
    p.add_argument("--s-max", type=int, default=2048, help="KV-cache length per request")
    p.add_argument("--block", type=int, default=32)
    p.add_argument(
        "--tau", type=float, default=0.95, help="confidence threshold for committing a token"
    )
    p.add_argument("--max-tokens", type=int, default=512, help="default max_tokens of a request")
    p.add_argument("--max-queued", type=int, default=256)
    p.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile the model (default: on for neuron)",
    )
    p.add_argument(
        "--allow-unvalidated-shape",
        action="store_true",
        help="neuron: run a slots / s-max / block combination that was not checked on the device",
    )
    p.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="Bearer key required by the /v1 routes (default: DIFFLET_API_KEY; off when unset)",
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    return p


def resolve_model_path(model_id: str, model_path: str | None, revision: str | None) -> str:
    if model_path:
        return model_path
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_id, revision=revision, allow_patterns=["*.json", "*.safetensors"]
    )


def build_engine(args):
    import torch

    from difflet.models.llada2.application import LLaDA2Application
    from difflet.serving.text.engine import TextBatchEngine

    os.environ["DIFFLET_BACKEND"] = args.backend
    path = resolve_model_path(args.model_id, args.model_path, args.revision)
    app = LLaDA2Application(
        path,
        dtype=getattr(torch, args.dtype),
        backend=args.backend,
        slots=args.slots,
        s_max=args.s_max,
        block=args.block,
        tau=args.tau,
        max_new_tokens=args.max_tokens,
        compile=args.compile,
        allow_unvalidated_shape=args.allow_unvalidated_shape,
    )
    app.load()
    if app.rank != 0:
        return app, None
    engine = TextBatchEngine(app, max_queued=args.max_queued)
    engine.start()
    return app, engine


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    api_key = (
        args.api_key if args.api_key is not None else os.environ.get("DIFFLET_API_KEY") or None
    )
    if api_key is not None and (not api_key or any(c.isspace() for c in api_key)):
        parser.error("the API key must be non-empty and cannot contain whitespace")
    if not os.path.isdir(args.model_id) and args.model_id not in TEXT_MODELS:
        raise SystemExit(f"unknown text model {args.model_id!r}; known: {sorted(TEXT_MODELS)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    import uvicorn

    from difflet.serving.text.api import create_text_app

    app, engine = build_engine(args)
    if engine is None:  # ranks 1..: run rank 0's forwards until it shuts down
        n = app.follow()
        logging.getLogger("difflet.serving.text").info("rank %d followed %d forwards", app.rank, n)
        return 0
    http = create_text_app(
        engine,
        model_id=args.model_id,
        default_max_tokens=args.max_tokens,
        max_tokens_limit=args.s_max,
        api_key=api_key,
    )
    try:
        uvicorn.run(http, host=args.host, port=args.port, log_level="info")
    finally:
        engine.shutdown()
        app.close()
    return 0
