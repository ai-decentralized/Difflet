"""The MAGI-2 DiT for ``Magi2NeuronPipeline``: the factory the CLI calls by default.

The DiT is the giga kernel (one NKI trace per rank per step, ``difflet/backends/neuron/ops_impl/magi2/``); its host
wrapper implements the protocol ``Magi2NeuronPipeline`` drives (``pipeline.py``'s docstring):

- ``prepare(context, layout, rank)`` once per request: ``context [1, n, 5120]`` bf16 on the device
  (this rank's branch: n = 8 cond / 429 uncond at the benchmark), ``layout`` the branch's
  ``Magi2RowLayout`` (``layout.seg(rank % cp)`` = ``giga_cfg.rank_tables(...)["seg"]``), ``rank``
  the global rank;
- ``__call__(x_tok [S, 64] fp32, timestep [] fp32 = t / 1000, step: int) -> v [S, 64] fp32``.
"""

from __future__ import annotations


def create_magi2_dit(model_path, parallel, device):
    """The giga-kernel DiT on this rank (``Magi2GigaDiT``). The pipeline hands it its fp32 t/1000 table through
    ``set_timesteps`` after construction."""
    del parallel
    from difflet.backends.neuron.ops_impl.magi2.dit import Magi2GigaDiT

    return Magi2GigaDiT(model_path, device=str(device))


__all__ = ["create_magi2_dit"]
