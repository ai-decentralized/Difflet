"""MiniMax-H3's joint audio/video transformer on the generic GPU lifecycle.

At ``tp_degree`` > 1 (``torchrun``, one process per GPU) each rank builds the module with
``modeling.shard_for_tensor_parallel`` and reads only its slices of the checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from difflet.backends._torch_megatron.checkpoint import build_weight_map, load_checkpoint_into
from difflet.backends.cuda.minimax_h3._fast_load import fast_load_checkpoint_into, h3_opt_enabled
from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.backends.gpu.application import GpuComponent, _fp32_gemm_reductions
from difflet.pipeline.parallel_mesh import MeshSpec

# The FP32 modules of the released checkpoint; every other weight is BF16.
_FP32_MODULES = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")
# A checkpoint key no tensor has: the SwiGLU projections' rows are read separately.
_READ_SEPARATELY = "<the SwiGLU projections' two row ranges>"


class CudaMiniMaxH3TransformerApplication(GpuComponent):
    """CUDA's transformer module (``modeling``) with the released checkpoint's precision."""

    # One graph per block for every sequence length (the token refiner and the main blocks),
    # in Inductor's default mode without autotuning, and rounding to BF16 where eager does:
    # otherwise the fused blocks keep FP32 intermediates and the 50-step trajectory drifts.
    compile_dynamic = True
    compile_options = {
        "emulate_precision_casts": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
    }

    def __init__(
        self, *, model_path: str, device=None, torch_compile: bool = False, tp_degree: int = 1
    ):
        super().__init__(
            config=MeshSpec(tp=int(tp_degree)),
            device=device,
            dtype=torch.bfloat16,
            torch_compile=torch_compile,
        )
        self.model_path = model_path
        self._model_config = json.loads((Path(model_path) / "config.json").read_text())

    def build_module(self):
        from accelerate import init_empty_weights

        from difflet.backends.cuda.minimax_h3.modeling import (
            CudaMiniMaxH3Transformer,
            shard_for_tensor_parallel,
        )

        self._init_runtime()
        # Keep the computed RoPE frequencies real and FP32. The shared lifecycle
        # materializes only meta parameters, directly in BF16.
        with init_empty_weights(include_buffers=False):
            module = CudaMiniMaxH3Transformer.from_config(self._model_config)
        if self._mesh().tp > 1:
            shard_for_tensor_parallel(module, self._mesh().tp, parallel_mesh.get_tp_rank())
        return module

    def load_weights(self, module):
        from difflet.backends.cuda.minimax_h3.modeling import SwiGLUProjection

        # The checkpoint stores the patch projections, timestep embedding and output heads in
        # FP32. Restore their storage before streaming the weights in: converting BF16
        # values after loading would already have lost the precision.
        for name in _FP32_MODULES:
            module.get_submodule(name).float()
        # Each rank reads only its slice of a sharded tensor (the dim its layer declares).
        swiglu = {
            f"{name}.weight": layer
            for name, layer in module.named_modules()
            if isinstance(layer, SwiGLUProjection)
        }
        if self._mesh().tp == 1 and not swiglu:
            report = fast_load_checkpoint_into(
                module,
                self.model_path,
                tp_size=1,
                tp_rank=0,
                strict=True,
            )
        else:
            report = load_checkpoint_into(
                module,
                self.model_path,
                tp_size=self._mesh().tp,
                tp_rank=parallel_mesh.get_tp_rank(),
                strict=not swiglu,
                rename=(lambda name: _READ_SEPARATELY if name in swiglu else name) if swiglu else None,
            )
        missing = sorted(set(report["missing"]) - set(swiglu))
        if missing:
            raise ValueError(f"{len(missing)} parameters had no checkpoint entry: {missing[:5]}")
        if swiglu:
            _load_swiglu_rows(swiglu, self.model_path)
        if self._mesh().tp == 1 and h3_opt_enabled():
            module.prepare_h3_opt()

    def _forward_scope(self):
        """At tp > 1 the forward's GEMMs keep their split-K partial sums in FP32, as a context-
        parallel rank's do (the base class's scope): a rank's GEMMs are narrower than one GPU's
        (its heads, hidden columns and AdaLN columns)."""
        if self._mesh().tp > 1:
            return _fp32_gemm_reductions()
        return super()._forward_scope()

    def repeated_blocks(self, module):
        if self._mesh().tp == 1 and h3_opt_enabled():
            return []
        return [module.token_refiner.refiner_blocks, module.transformer_blocks]


def _load_swiglu_rows(layers: dict, model_path: str) -> None:
    """Fill each ``SwiGLUProjection`` with its rank's rows of the value half and of the gate
    half, reading only those two ranges of the checkpoint tensor."""
    from safetensors import safe_open

    weight_map = build_weight_map(model_path, keys=layers)
    with torch.no_grad():
        for key, layer in layers.items():
            if key not in weight_map:
                raise ValueError(f"{key} has no checkpoint entry")
            with safe_open(weight_map[key], framework="pt") as handle:
                view = handle.get_slice(key)
                rows = torch.cat([view[part] for part in layer.checkpoint_rows()])
            if rows.shape != layer.weight.shape:
                raise ValueError(f"{key}: rows {tuple(rows.shape)} != {tuple(layer.weight.shape)}")
            layer.weight.copy_(rows.to(layer.weight.dtype))


__all__ = ["CudaMiniMaxH3TransformerApplication"]
