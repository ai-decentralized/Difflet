"""HunyuanVideo 1.5 classifier-free guidance with one branch per GPU (CFG-parallel)."""

from __future__ import annotations

from diffusers import ClassifierFreeGuidance

from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.backends.cuda.ops_impl.collectives import (
    gather_from_tensor_model_parallel_region_with_dim,
)


class CfgParallelGuidance(ClassifierFreeGuidance):
    """Diffusers' classifier-free guidance, one branch per process of a cfg=2 mesh.

    Diffusers' driver calls the transformer once for each batch ``prepare_inputs`` returns,
    so one GPU runs the conditional and unconditional branches as two batch-1 calls. Here
    cfg rank 0 keeps the conditional batch and rank 1 the unconditional one, and ``__call__``
    all-gathers the two predictions over the CFG group before combining them as one GPU
    does, so every rank takes the same scheduler step. A step with a single branch (guidance
    scale 1, or outside the guider's start/stop range) runs whole on every rank.
    """

    def prepare_inputs(self, data):
        batches = super().prepare_inputs(data)
        if len(batches) == 1:
            return batches
        return [batches[parallel_mesh.get_axis_rank("cfg")]]

    def __call__(self, data):
        if self.num_conditions == 1:
            return super().__call__(data)
        (local,) = data
        pred_cond, pred_uncond = gather_from_tensor_model_parallel_region_with_dim(
            local.noise_pred, 0, process_group=parallel_mesh.get_cfg_group()
        ).chunk(2)
        return self.forward(pred_cond, pred_uncond)
