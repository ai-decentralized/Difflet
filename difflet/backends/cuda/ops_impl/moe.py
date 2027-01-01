"""Routed experts on CUDA: the shared torch reference (no dedicated kernel)."""

from difflet.backends._torch_megatron.moe import moe_experts, moe_prepare

__all__ = ["moe_experts", "moe_prepare"]
