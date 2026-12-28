"""The part of the Qwen3-VL text encoder MiniMax-H3 reads: the vision tower and the first 50
language layers, without the final norm.

H3 conditions on the language model's ``hidden_states[50]`` (before the final norm). A
text-only prompt runs ``encoder.language_model``; a first-frame prompt also presents the
keyframe as image tokens, through the vision tower and its DeepStack features.

At ``tp_degree`` > 1 each rank of the TP group holds a contiguous block of the language layers
instead of a slice of every layer, as Trainium has it: a slice runs narrower GEMMs, which round
differently from one GPU's in every layer, and after 50 layers that moves the generated audio
by more than BF16's noise. The rank that holds a layer runs it and broadcasts its output, so
every rank keeps one GPU's hidden states, bit for bit, at every layer boundary. The embeddings
and the vision tower stay whole on every rank.
"""

from __future__ import annotations

import copy

import torch

from difflet.backends._torch_megatron.weights import materialize_meta_
from difflet.backends.cuda.minimax_h3._fast_load import fast_load_checkpoint_into

_SELECTED_LAYER = 50


def layer_owner(layer: int, num_layers: int, tp_degree: int) -> int:
    """The TP rank that holds ``layer``: contiguous blocks, the first ranks one layer longer
    when the degree does not divide the layers."""
    size, extra = divmod(num_layers, tp_degree)
    long_blocks = extra * (size + 1)
    if layer < long_blocks:
        return layer // (size + 1)
    return extra + (layer - long_blocks) // size


def _broadcast_from(tp_rank: int, tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` from TP rank ``tp_rank``, in place, on every rank of this rank's TP group."""
    from difflet.backends.cuda.ops_impl import parallel_mesh

    group = parallel_mesh.get_tp_group()
    src = torch.distributed.get_global_rank(group, tp_rank)
    torch.distributed.broadcast(tensor, src=src, group=group)
    return tensor


class _HeldElsewhere(torch.nn.Module):
    """A language layer another TP rank holds: its output arrives from that rank."""

    def __init__(self, owner: int):
        super().__init__()
        self.owner = owner

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return _broadcast_from(self.owner, torch.empty_like(hidden_states))

    def extra_repr(self) -> str:
        return f"held by tp rank {self.owner}"


def _split_language_layers(encoder, tp_degree: int, tp_rank: int) -> None:
    """Keep this rank's block of the language layers, on the meta device, and have each layer's
    holder send its output to the group."""
    layers = encoder.language_model.layers
    for index in range(len(layers)):
        owner = layer_owner(index, len(layers), tp_degree)
        if owner != tp_rank:
            layers[index] = _HeldElsewhere(owner)
        else:
            layers[index].register_forward_hook(
                lambda module, args, output, _owner=owner: _broadcast_from(_owner, output)
            )


def load_text_encoder(
    model_dir, *, dtype: torch.dtype, device, tp_degree: int = 1, tp_rank: int = 0
) -> torch.nn.Module:
    """A ``Qwen3VLModel`` whose ``last_hidden_state`` is the original model's
    ``hidden_states[50]``; only its own tensors (at ``tp_degree`` > 1, this rank's layers) are
    read from the checkpoint."""
    from accelerate import init_empty_weights
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    config = copy.deepcopy(Qwen3VLConfig.from_pretrained(model_dir, local_files_only=True))
    config.text_config.num_hidden_layers = _SELECTED_LAYER
    config.text_config.use_cache = False
    # Keep constructor-computed rotary frequencies real and FP32: building buffers on meta,
    # or casting the whole module later, would change them.
    with init_empty_weights(include_buffers=False):
        encoder = Qwen3VLModel(config)
        encoder.language_model.norm = torch.nn.Identity()
    if tp_degree > 1:
        _split_language_layers(encoder, tp_degree, tp_rank)
    # Allocate on the device, then stream one checkpoint tensor at a time.
    materialize_meta_(encoder, device=device, dtype=dtype)
    fast_load_checkpoint_into(
        encoder,
        model_dir,
        tp_size=1,
        tp_rank=0,
        dtype=dtype,
        strict=True,
        rename=lambda name: "model." + name,
    )
    # Device-only movement keeps the FP32 nonpersistent rotary buffers.
    return encoder.to(device=device).eval().requires_grad_(False)


__all__ = ["layer_owner", "load_text_encoder"]
