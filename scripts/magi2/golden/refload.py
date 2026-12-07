"""Load the vllm-omni MAGI-2 reference modules by file path (vllm_omni is not installed)."""
import os
import importlib.util
import sys
import types
from dataclasses import dataclass, field
from typing import Any

REF = os.path.join(os.environ.get("MAGI2_VLLM_OMNI", "vllm-omni"), "vllm_omni/diffusion/models/magi2")  # a vllm-omni checkout


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def conditioning():
    return _load("ref_magi2_conditioning", f"{REF}/conditioning.py")


def audio_decoder():
    return _load("ref_magi2_audio_decoder", f"{REF}/audio_decoder.py")


def turbo_vae():
    # Stub the distributed VAE executor (only used when torch.distributed is initialised).
    pkg = "vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor"
    if pkg not in sys.modules:
        parts = pkg.split(".")
        for i in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
        m = sys.modules[pkg]

        @dataclass
        class TileTask:
            tile_id: int
            grid_coord: tuple
            tensor: Any
            workload: int = 0

        @dataclass
        class GridSpec:
            split_dims: tuple
            grid_shape: tuple
            tile_spec: dict = field(default_factory=dict)
            output_dtype: Any = None

        class DistributedOperator:  # noqa: D401
            def __init__(self, **kw):
                self.__dict__.update(kw)

        class DistributedVaeMixin:
            pass

        m.TileTask, m.GridSpec, m.DistributedOperator, m.DistributedVaeMixin = (
            TileTask, GridSpec, DistributedOperator, DistributedVaeMixin)
    return _load("ref_magi2_turbo_vae", f"{REF}/turbo_vae.py")


def default_negative_prompt():
    """DEFAULT_NEGATIVE_PROMPT from pipeline_magi2.py, extracted by AST (the module imports vllm)."""
    import ast
    src = open(f"{REF}/pipeline_magi2.py").read()
    tree = ast.parse(src)
    env = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(tgt, ast.Name) and tgt.id == "DEFAULT_NEGATIVE_PROMPT":
                code = compile(ast.Module(body=[node], type_ignores=[]), "p", "exec")
                exec(code, {}, env)
    return env["DEFAULT_NEGATIVE_PROMPT"]
