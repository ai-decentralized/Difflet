"""MAGI-2 Preview T2VA (``sand-ai/MAGI-2-preview``) from the command line: neuron backend only.

One stage, ``generate``: one torchrun launch of 32 ranks (one half trn2.48xlarge, cfg 2 x cp 16;
rank ``r`` holds cp slice ``r % 16`` of guidance branch ``r // 16``). Every component runs on the
device inside those ranks (``difflet/backends/neuron/magi2/pipeline.py``): the Qwen3.5 text
encoder (pipeline-split over the ranks, the negative prompt cached), the DiT, the per-step CFG +
FlowUniPC graph, TurboVAE (row-parallel over all ranks) and the audio decoder (rank 0). The host
tokenizes, orchestrates, and rank 0 writes the mp4 (H.264 + AAC 44.1 kHz stereo).

The request shape is the model's single trained 540p, 10 s shape: 896 x 512, 125 frames at 25/2
fps, 100 steps (shift 7, video CFG 5, audio CFG 7). Nothing is compiled ahead of time:
``difflet compile`` is a no-op, every graph compiles at load into ``DIFFLET_COMPILE_CACHE``.

The checkpoint: ``--model-path`` (stage flag), else ``$DIFFLET_MAGI2_MODEL_PATH`` (a local
directory, e.g. ``/models/MAGI-2-preview``), else the HuggingFace cache.
The DiT is built by the factory ``DIFFLET_MAGI2_DIT`` names (``pkg.module:callable``, called as
``factory(model_path, parallel, device)``; default ``difflet.backends.neuron.magi2.dit:create_magi2_dit``).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from difflet.cli import runner
from difflet.cli.orchestrators.base import ModelOrchestrator

_HF_MODEL_ID = "sand-ai/MAGI-2-preview"
_MODEL_TYPE = "magi2"
_TAG = "[magi2]"
#: cfg 2 x cp 16.
WORLD = 32
CP = 16
HEIGHT, WIDTH, NUM_FRAMES = 512, 896, 125
DEFAULT_STEPS = 100
MODEL_PATH_ENV = "DIFFLET_MAGI2_MODEL_PATH"


def model_root(args: argparse.Namespace) -> str | None:
    """A local checkpoint directory the request names (``--model-path``, ``$DIFFLET_MAGI2_MODEL_PATH``)."""
    return getattr(args, "model_path", None) or os.environ.get(MODEL_PATH_ENV) or None


def check_request(args: argparse.Namespace) -> list[str]:
    """What this model refuses, as messages (empty: runnable). Torch-free."""
    problems = []
    shape = (args.height or HEIGHT, args.width or WIDTH, getattr(args, "num_frames", None) or NUM_FRAMES)
    if shape != (HEIGHT, WIDTH, NUM_FRAMES):
        problems.append(f"the shape is fixed at {HEIGHT}x{WIDTH}x{NUM_FRAMES} (HxWxF), got "
                        f"{'x'.join(map(str, shape))}")
    if (getattr(args, "tp_degree", None) or 1) != 1:
        problems.append("no tensor parallelism (--tp-degree 1): the 32 ranks are cfg 2 x cp 16")
    if (getattr(args, "cp_degree", None) or CP) != CP:
        problems.append(f"--cp-degree is {CP} (cfg 2 x cp {CP} = {WORLD} ranks)")
    if getattr(args, "shapes", None):
        problems.append("--shapes is not supported (one fixed shape)")
    return problems


class Magi2Orchestrator(ModelOrchestrator):
    # ------------------------------------------------------------------ driver

    def _require_neuron(self) -> None:
        from difflet.cli.orchestrators.torchrun import torchrun_backend

        backend = torchrun_backend()
        if backend != "neuron":
            raise SystemExit(f"{_TAG} runs on the neuron backend only (DIFFLET_BACKEND=neuron or "
                             f"--backend neuron); got {backend or 'an AoT backend'}")
        problems = check_request(self.args)
        if problems:
            raise SystemExit(f"{_TAG} " + "; ".join(problems))

    def download(self) -> None:
        from difflet.pipeline.path_resolver import resolve_model_path
        from difflet.registry import resolve_model

        local = model_root(self.args)
        if local:
            print(f"{_TAG} using the local checkpoint {local}", flush=True)
            return
        entry = resolve_model(_HF_MODEL_ID, model_type=_MODEL_TYPE)
        resolve_model_path(_HF_MODEL_ID, revision=self.args.revision,
                           local_files_only=False, allow_patterns=entry.download_patterns)
        print(f"[difflet] weights ready for {_HF_MODEL_ID}")

    def compile(self) -> None:
        self._require_neuron()
        print(f"{_TAG} nothing to compile ahead of time: the ranks compile at load into "
              "DIFFLET_COMPILE_CACHE", flush=True)

    def generate(self) -> None:
        self._require_neuron()
        from difflet.cli.orchestrators.torchrun import root_compile_cache_at_cache_dir

        root_compile_cache_at_cache_dir(getattr(self.args, "cache_dir", None), tag="magi2")
        runner.run_stage(_HF_MODEL_ID, "generate", num_cores=WORLD, virtual_core_size=None,
                         cli_args=self._stage_args())

    def _stage_args(self) -> list[str]:
        a = self.args
        output = os.path.abspath(a.output or "magi2.mp4")
        parts = [
            "--model-id", _HF_MODEL_ID,
            "--tp-degree", "1", "--cp-degree", str(CP), "--cfg-parallel",
            "--height", str(HEIGHT), "--width", str(WIDTH), "--num-frames", str(NUM_FRAMES),
            "--steps", str(getattr(a, "steps", None) or DEFAULT_STEPS),
            "--seed", str(getattr(a, "seed", 42)),
            "--prompt", a.prompt or "",
            "--output", output,
            "--backend", "neuron",
        ]
        if model_root(a):
            parts += ["--model-path", os.path.abspath(model_root(a))]
        if getattr(a, "revision", None):
            parts += ["--revision", a.revision]
        if getattr(a, "negative_prompt", None):
            parts += ["--negative-prompt", a.negative_prompt]
        if getattr(a, "exec_mode", None):
            parts += ["--exec-mode", a.exec_mode]
        return parts

    # ------------------------------------------------------------------ ranks

    def _run_stage_internal(self, stage: str, args: argparse.Namespace) -> None:
        if stage != "generate":
            raise ValueError(f"Unknown MAGI-2 stage: {stage!r}")
        self._stage_generate(args)

    def _stage_generate(self, args: argparse.Namespace) -> None:
        import json

        from difflet.backends.neuron.magi2.pipeline import Magi2NeuronPipeline, load_dit_factory
        from difflet.backends.registry import get_backend
        from difflet.pipeline.parallel_config import DiffletParallelConfig
        from difflet.pipeline.path_resolver import resolve_model_path

        parallel = DiffletParallelConfig(cp_degree=CP, cfg_parallel_enabled=True)
        get_backend("neuron").prepare_runtime(parallel)
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_initialized() else 0
        local = model_root(args)
        root = Path(local) if local else Path(
            resolve_model_path(_HF_MODEL_ID, revision=args.revision, local_files_only=True))
        exec_mode = args.exec_mode or os.environ.get("DIFFLET_EXEC_MODE") or "compile"
        pipe = Magi2NeuronPipeline(root, parallel=parallel, exec_mode=exec_mode,
                                   steps=args.steps or DEFAULT_STEPS)
        pipe.load()  # initialises the parallel mesh the DiT's groups come from
        pipe.dit = load_dit_factory()(root, parallel, pipe.device)
        if hasattr(pipe.dit, "set_timesteps"):  # Magi2GigaDiT: temb from the exact fp32 t/1000 table
            pipe.dit.set_timesteps(pipe.timesteps)
        times = pipe.generate(args.prompt or "", seed=args.seed, out_path=args.output if rank == 0 else None,
                              negative_prompt=args.negative_prompt)
        if rank == 0:
            print(f"{_TAG} wrote {args.output}", flush=True)
            print(f"{_TAG} timings " + json.dumps(
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in times.items()},
                default=str), flush=True)
        sys.stdout.flush()


__all__ = ["Magi2Orchestrator", "check_request"]
