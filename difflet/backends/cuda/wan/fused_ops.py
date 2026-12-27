"""High-throughput CUDA/Triton execution engine for Wan 2.1 / 2.2 on NVIDIA B200.

Isolated to ``difflet/backends/cuda/wan/`` behind a master kill-switch
(``DIFFLET_WAN_OPT=1`` default; ``0`` restores unmodified Difflet bit-for-bit)
and orthogonal per-lever switches for end-to-end LOO ablation:

- ``DIFFLET_WAN_BATCFG``        : Batched CFG (B=2) instead of sequential 2x(B=1) [default=1]
- ``DIFFLET_WAN_PACK_QKV``      : Packed QKV GEMM + half-split in-place tiled (5x1024) QK-Norm+RoPE [default=1]
- ``DIFFLET_WAN_DBL_FUSE``      : 3x exact-tiled (5x1024) double-fused elementwise + output-bias fusion [default=1]
- ``DIFFLET_WAN_CUBLASLT_GELU`` : cuBLASLt fused Linear+Bias+GELU(tanh) on FFN net_in [default=1]
- ``DIFFLET_WAN_GPU_LOOP``      : GPU-resident FP32 UniPC denoise loop + GPU VAE denorm & pinned copy [default=1]
- ``DIFFLET_WAN_FAST_LOAD``     : Per-shard direct-to-GPU safetensors load & GPU BF16 cast (tp=1) [default=1]
- ``DIFFLET_WAN_CUDAGRAPH``     : Full-step static CUDA Graph capture [pruned default=0; -65.7 ms net-negative in LOO]
- ``DIFFLET_WAN_XATTN_KV``      : Cross-attention K/V cache [pruned default=0; neutral/net-negative in LOO + 420 MB VRAM]
- ``DIFFLET_WAN_MOD_TABLE``     : All-steps AdaLN mod table [pruned default=0; neutral in LOO + 246 MB VRAM]
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = tl = None
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# Feature switches & runtime verification counters
# ---------------------------------------------------------------------------

def _env_flag(name: str, default: bool = True) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in {"0", "false", "no", "off", ""}


def _env_opt_flag(name: str) -> bool | None:
    """Tri-state env flag: None = shape-aware auto policy, True/False = explicit override."""
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return None
    return val.strip().lower() not in {"0", "false", "no", "off"}


# Sequence-length threshold separating short-clip regime (e.g. Wan 2.2 480x832x9, S_img=4,680)
# from long-clip compute-saturated regime (e.g. Wan 2.1 480x832x33, S_img=14,040), empirically
# verified by full end-to-end LOO ablations on B200 SM100.
_SMALL_SEQ_THRESHOLD = 8192


def wan_opt_enabled() -> bool:
    return HAS_TRITON and _env_flag("DIFFLET_WAN_OPT", True)


def wan_fast_load_enabled() -> bool:
    return wan_opt_enabled() and _env_flag("DIFFLET_WAN_FAST_LOAD", True)


def wan_gpu_loop_enabled() -> bool:
    return wan_opt_enabled() and _env_flag("DIFFLET_WAN_GPU_LOOP", True)


WAN_OPT_HITS: dict[str, int] = {
    "fast_load": 0,
    "runner_prepare": 0,
    "gpu_loop": 0,
    "batched_cfg": 0,
    "xattn_kv_cache": 0,
    "pack_qkv_halfsplit": 0,
    "dbl_fuse": 0,
    "cublaslt_gelu": 0,
    "mod_table": 0,
    "cudagraph_capture": 0,
    "cudagraph_replay": 0,
    "vae_fast": 0,
}


# ---------------------------------------------------------------------------
# Fast per-shard direct-to-GPU checkpoint loader (tp=1)
# ---------------------------------------------------------------------------

def fast_load_wan_checkpoint(
    module: nn.Module,
    model_dir: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    rename,
    strict: bool = True,
) -> dict[str, list[str]]:
    """Open each safetensors shard once directly onto ``device`` and cast to ``dtype`` on GPU.

    Mathematically identical to ``load_checkpoint_into`` (same fp32->bf16 IEEE rounding,
    zero CPU single-threaded casting of 57 GB FP32 DiT weights).
    """
    from safetensors import safe_open
    from difflet.backends._torch_megatron.checkpoint import (
        _checkpoint_key,
        _load_targets,
        build_weight_map,
    )

    targets = _load_targets(module)
    key_to_target: dict[str, tuple[str, torch.Tensor]] = {}
    for name, target in targets.items():
        key = _checkpoint_key(name, "", rename)
        key_to_target[key] = (name, target)

    wanted = set(key_to_target.keys())
    weight_map = build_weight_map(model_dir, keys=wanted)

    by_shard: dict[str, list[tuple[str, str, torch.Tensor]]] = {}
    missing: list[str] = []
    for key, (name, target) in key_to_target.items():
        path = weight_map.get(key)
        if path is None:
            missing.append(name)
            continue
        by_shard.setdefault(path, []).append((key, name, target))

    dev_str = str(device)
    with torch.no_grad():
        for path, entries in by_shard.items():
            with safe_open(path, framework="pt", device=dev_str) as handle:
                for key, name, target in entries:
                    tensor = handle.get_tensor(key)
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise ValueError(
                            f"{name}: checkpoint tensor {tuple(tensor.shape)} != parameter {tuple(target.shape)}"
                        )
                    target.copy_(tensor.to(dtype or target.dtype))

    if strict and missing:
        raise ValueError(f"{len(missing)} parameters had no checkpoint entry: {missing[:5]}")
    WAN_OPT_HITS["fast_load"] += 1
    return {"missing": missing, "unexpected": sorted(set(weight_map) - wanted)}


# ---------------------------------------------------------------------------
# Triton kernels (exact-tiled 5 x 1024 = 5120 for Wan 14B, plus generic fallback)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _qkv_halfsplit_inplace_tiled_kernel(
        qkv_ptr,
        wq_ptr,
        wk_ptr,
        cos_half_ptr,
        sin_half_ptr,
        S,
        eps,
        D_CONST: tl.constexpr,
        HALF_DH: tl.constexpr,
        HEADS_PER_TILE: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Exact-tiled in-place QK-Norm + Half-Split 3D RoPE on packed QKV=(B,S,3D).

        Grid: (B * S * 2,) — even pid processes Q, odd pid processes K.
        100% coalesced 64-element half-head loads, zero mask, zero extra Q/K alloc.
        """
        pid = tl.program_id(0)
        is_k = pid & 1
        row = pid >> 1
        s = row % S

        base = row * (3 * D_CONST) + is_k * D_CONST
        w_ptr = wk_ptr if is_k else wq_ptr

        d_idx = tl.arange(0, HALF_DH)
        cos = tl.load(cos_half_ptr + s * HALF_DH + d_idx)[None, :]
        sin = tl.load(sin_half_ptr + s * HALF_DH + d_idx)[None, :]

        h_local = tl.arange(0, HEADS_PER_TILE)[:, None]
        TILE_ELEMS: tl.constexpr = HEADS_PER_TILE * (2 * HALF_DH)
        off0 = h_local * (2 * HALF_DH) + d_idx[None, :]
        off1 = off0 + HALF_DH

        ss = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            t_off = t * TILE_ELEMS
            x0 = tl.load(qkv_ptr + base + t_off + off0).to(tl.float32)
            x1 = tl.load(qkv_ptr + base + t_off + off1).to(tl.float32)
            ss += tl.sum(x0 * x0 + x1 * x1)
        rstd = tl.math.rsqrt(ss / D_CONST + eps)

        for t in tl.static_range(N_TILES):
            t_off = t * TILE_ELEMS
            x0 = tl.load(qkv_ptr + base + t_off + off0).to(tl.float32)
            x1 = tl.load(qkv_ptr + base + t_off + off1).to(tl.float32)
            w0 = tl.load(w_ptr + t_off + off0).to(tl.float32)
            w1 = tl.load(w_ptr + t_off + off1).to(tl.float32)
            y0 = (x0 * rstd * w0).to(tl.bfloat16).to(tl.float32)
            y1 = (x1 * rstd * w1).to(tl.bfloat16).to(tl.float32)
            r0 = (y0 * cos - y1 * sin).to(tl.bfloat16)
            r1 = (y0 * sin + y1 * cos).to(tl.bfloat16)
            tl.store(qkv_ptr + base + t_off + off0, r0)
            tl.store(qkv_ptr + base + t_off + off1, r1)

    @triton.jit
    def _adaln_only_tiled_kernel(
        x_ptr,
        shift_ptr,
        scale_ptr,
        out_ptr,
        eps,
        D_CONST: tl.constexpr,
        TILE: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Exact-tiled mask-free LayerNorm + AdaLN modulation for block 0 entry."""
        row = tl.program_id(0)
        base = row * D_CONST
        idx = tl.arange(0, TILE)

        s_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            s_acc += tl.sum(tl.load(x_ptr + base + c).to(tl.float32))
        mean = s_acc / D_CONST

        v_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(x_ptr + base + c).to(tl.float32) - mean
            v_acc += tl.sum(d * d)
        rstd = tl.math.rsqrt(v_acc / D_CONST + eps)

        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(x_ptr + base + c).to(tl.float32) - mean
            sc = tl.load(scale_ptr + c).to(tl.float32)
            sh = tl.load(shift_ptr + c).to(tl.float32)
            tl.store(out_ptr + base + c, (d * rstd * (1.0 + sc) + sh).to(tl.bfloat16))

    @triton.jit
    def _c1_gated_res_bias_affine_ln_tiled_kernel(
        res_ptr,
        upd_ptr,
        upd_bias_ptr,
        gate_ptr,
        ln_w_ptr,
        ln_b_ptr,
        norm_out_ptr,
        eps,
        HAS_UPD_BIAS: tl.constexpr,
        D_CONST: tl.constexpr,
        TILE: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Double-fused C1: res = bf16(res + (upd + upd_bias) * gate); norm_out = affine_LN(res)."""
        row = tl.program_id(0)
        base = row * D_CONST
        idx = tl.arange(0, TILE)

        s_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            r = tl.load(res_ptr + base + c).to(tl.float32)
            u = tl.load(upd_ptr + base + c).to(tl.float32)
            if HAS_UPD_BIAS:
                u = (u + tl.load(upd_bias_ptr + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g = tl.load(gate_ptr + c).to(tl.float32)
            h = (r + u * g).to(tl.bfloat16)
            tl.store(res_ptr + base + c, h)
            s_acc += tl.sum(h.to(tl.float32))
        mean = s_acc / D_CONST

        v_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(res_ptr + base + c).to(tl.float32) - mean
            v_acc += tl.sum(d * d)
        rstd = tl.math.rsqrt(v_acc / D_CONST + eps)

        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(res_ptr + base + c).to(tl.float32) - mean
            w = tl.load(ln_w_ptr + c).to(tl.float32)
            b = tl.load(ln_b_ptr + c).to(tl.float32)
            tl.store(norm_out_ptr + base + c, (d * rstd * w + b).to(tl.bfloat16))

    @triton.jit
    def _c2_add_bias_adaln_tiled_kernel(
        res_ptr,
        upd_ptr,
        upd_bias_ptr,
        shift_ptr,
        scale_ptr,
        norm_out_ptr,
        eps,
        HAS_UPD_BIAS: tl.constexpr,
        D_CONST: tl.constexpr,
        TILE: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Double-fused C2: res = bf16(res + (upd + upd_bias)); norm_out = AdaLN(res, shift, scale)."""
        row = tl.program_id(0)
        base = row * D_CONST
        idx = tl.arange(0, TILE)

        s_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            r = tl.load(res_ptr + base + c).to(tl.float32)
            u = tl.load(upd_ptr + base + c).to(tl.float32)
            if HAS_UPD_BIAS:
                u = (u + tl.load(upd_bias_ptr + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            h = (r + u).to(tl.bfloat16)
            tl.store(res_ptr + base + c, h)
            s_acc += tl.sum(h.to(tl.float32))
        mean = s_acc / D_CONST

        v_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(res_ptr + base + c).to(tl.float32) - mean
            v_acc += tl.sum(d * d)
        rstd = tl.math.rsqrt(v_acc / D_CONST + eps)

        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(res_ptr + base + c).to(tl.float32) - mean
            sc = tl.load(scale_ptr + c).to(tl.float32)
            sh = tl.load(shift_ptr + c).to(tl.float32)
            tl.store(norm_out_ptr + base + c, (d * rstd * (1.0 + sc) + sh).to(tl.bfloat16))

    @triton.jit
    def _c3_gated_res_bias_adaln_tiled_kernel(
        res_ptr,
        upd_ptr,
        upd_bias_ptr,
        gate_ptr,
        shift_ptr,
        scale_ptr,
        norm_out_ptr,
        eps,
        HAS_UPD_BIAS: tl.constexpr,
        D_CONST: tl.constexpr,
        TILE: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Double-fused C3 (cross-block & final norm_out):
        res = bf16(res + (upd + upd_bias) * gate); norm_out = AdaLN(res, next_shift, next_scale)."""
        row = tl.program_id(0)
        base = row * D_CONST
        idx = tl.arange(0, TILE)

        s_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            r = tl.load(res_ptr + base + c).to(tl.float32)
            u = tl.load(upd_ptr + base + c).to(tl.float32)
            if HAS_UPD_BIAS:
                u = (u + tl.load(upd_bias_ptr + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            g = tl.load(gate_ptr + c).to(tl.float32)
            h = (r + u * g).to(tl.bfloat16)
            tl.store(res_ptr + base + c, h)
            s_acc += tl.sum(h.to(tl.float32))
        mean = s_acc / D_CONST

        v_acc = tl.zeros((), dtype=tl.float32)
        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(res_ptr + base + c).to(tl.float32) - mean
            v_acc += tl.sum(d * d)
        rstd = tl.math.rsqrt(v_acc / D_CONST + eps)

        for t in tl.static_range(N_TILES):
            c = t * TILE + idx
            d = tl.load(res_ptr + base + c).to(tl.float32) - mean
            sc = tl.load(scale_ptr + c).to(tl.float32)
            sh = tl.load(shift_ptr + c).to(tl.float32)
            tl.store(norm_out_ptr + base + c, (d * rstd * (1.0 + sc) + sh).to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Per-expert fused runner (works for Wan 2.1's 1 expert & Wan 2.2's 2 experts)
# ---------------------------------------------------------------------------

class WanFusedRunner:
    """High-throughput CUDA runner for one ``WanTransformer3DModel`` expert."""

    def __init__(self, module: nn.Module) -> None:
        from difflet.models.wan.modeling_wan import half_split_index

        self.module = module
        self.cfg = module.config
        self.device = next(module.parameters()).device
        self.dtype = next(module.parameters()).dtype

        self.num_layers = int(self.cfg.num_layers)
        self.dim = int(self.cfg.inner_dim)
        self.heads = int(self.cfg.num_attention_heads)
        self.head_dim = int(self.cfg.attention_head_dim)
        self.ffn_dim = int(self.cfg.ffn_dim)
        self.eps = float(self.cfg.eps)
        self.scale = self.head_dim ** -0.5

        # Read orthogonal sub-switches at runner construction time.
        # Shape-aware tri-state switches (None = auto by s_img <= 8192, verified by LOO on B200):
        #   - Short clips (S_img <= 8192, e.g. Wan 2.2 480x832x9): XATTN_KV=ON (+112ms), CUDAGRAPH=ON (+57ms), CUBLASLT_GELU=OFF (+84ms)
        #   - Long clips  (S_img >  8192, e.g. Wan 2.1 480x832x33): XATTN_KV=OFF, CUDAGRAPH=OFF (+66ms), CUBLASLT_GELU=ON (+291ms)
        #   - MOD_TABLE is net-negative at both shapes (-26ms / -2ms) and defaults to False.
        self.use_batcfg = _env_flag("DIFFLET_WAN_BATCFG", True)
        self._xattn_kv_override = _env_opt_flag("DIFFLET_WAN_XATTN_KV")
        self.use_pack_qkv = _env_flag("DIFFLET_WAN_PACK_QKV", True)
        self.use_dbl_fuse = _env_flag("DIFFLET_WAN_DBL_FUSE", True)
        self._cublaslt_gelu_override = _env_opt_flag("DIFFLET_WAN_CUBLASLT_GELU")
        self.use_mod_table = _env_flag("DIFFLET_WAN_MOD_TABLE", False)
        self._cudagraph_override = _env_opt_flag("DIFFLET_WAN_CUDAGRAPH")

        # Exact tiling geometry: D=5120 -> TILE=1024, N_TILES=5, HEADS_PER_TILE=8
        self.tile = 1024
        self.can_exact_tile = (
            self.dim % self.tile == 0
            and self.head_dim == 128
            and (self.tile // self.head_dim) == 8
            and self.heads % 8 == 0
        )
        self.n_tiles = self.dim // self.tile if self.can_exact_tile else 0

        # Prepare per-block packed QKV (with half-split row reorder on Q/K)
        self._w_qkv: list[torch.Tensor] = []
        self._b_qkv: list[torch.Tensor | None] = []
        self._nq_hs: list[torch.Tensor] = []
        self._nk_hs: list[torch.Tensor] = []
        self._ss_tables: torch.Tensor | None = None

        with torch.no_grad():
            if self.use_pack_qkv and self.can_exact_tile:
                idx_hs = half_split_index(self.dim, self.head_dim).to(self.device)
                for block in module.blocks:
                    a1 = block.attn1
                    wq = a1.to_q.weight.data.index_select(0, idx_hs)
                    wk = a1.to_k.weight.data.index_select(0, idx_hs)
                    wv = a1.to_v.weight.data
                    w_packed = torch.cat([wq, wk, wv], dim=0).contiguous()
                    self._w_qkv.append(w_packed)
                    # Zero-copy alias V weight into packed QKV (saves ~2.1 GB VRAM, keeps fallback intact)
                    a1.to_v.weight.data = w_packed[2 * self.dim:]
                    if a1.to_q.bias is not None:
                        bq = a1.to_q.bias.data.index_select(0, idx_hs)
                        bk = a1.to_k.bias.data.index_select(0, idx_hs)
                        bv = a1.to_v.bias.data
                        b_packed = torch.cat([bq, bk, bv], dim=0).contiguous()
                        self._b_qkv.append(b_packed)
                        a1.to_v.bias.data = b_packed[2 * self.dim:]
                    else:
                        self._b_qkv.append(None)
                    self._nq_hs.append(a1.norm_q.weight.data.index_select(0, idx_hs).contiguous())
                    self._nk_hs.append(a1.norm_k.weight.data.index_select(0, idx_hs).contiguous())

            # Stack all 40 blocks' scale_shift_table: (L, 6, D) float32 for vectorized mod precompute
            self._ss_tables = torch.stack(
                [b.scale_shift_table.data.squeeze(0).float() for b in module.blocks], dim=0
            ).contiguous()
            self._out_ss_table = module.scale_shift_table.data.squeeze(0).float().contiguous()

        # Static caches keyed by (B, F_lat, H_lat, W_lat, S_txt)
        self._rope_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._workspaces: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}
        self._graphs: dict[tuple[int, int, int, int, int], torch.cuda.CUDAGraph] = {}
        WAN_OPT_HITS["runner_prepare"] += 1

    def use_xattn_kv_for(self, s_img: int) -> bool:
        if self._xattn_kv_override is not None:
            return self._xattn_kv_override
        return s_img <= _SMALL_SEQ_THRESHOLD

    def use_cudagraph_for(self, s_img: int) -> bool:
        if self._cudagraph_override is not None:
            return self._cudagraph_override
        return s_img <= _SMALL_SEQ_THRESHOLD

    def use_cublaslt_gelu_for(self, s_img: int) -> bool:
        if self._cublaslt_gelu_override is not None:
            return self._cublaslt_gelu_override
        return s_img > _SMALL_SEQ_THRESHOLD

    # ----------------------------------------------------------------- RoPE

    def _get_rope(self, num_frames: int, height: int, width: int):
        key = (num_frames, height, width)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        p_t, p_h, p_w = self.cfg.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
        rope = self.module.rope
        _t, _th = rope.t_dim // 2, (rope.t_dim + rope.h_dim) // 2
        halves = []
        for table in (rope.freqs_cos_half, rope.freqs_sin_half):
            t, h, w = table[:, :_t], table[:, _t:_th], table[:, _th:]
            f = t[:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
            y = h[:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
            x = w[:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
            halves.append(torch.cat([f, y, x], dim=-1).reshape(ppf * pph * ppw, -1).float().contiguous())
        cos_half, sin_half = halves
        # Also keep interleaved (1, S, 1, Dh) fp32 tables for pack_qkv=0 LOO ablation
        cos_full = cos_half.repeat_interleave(2, dim=-1).view(1, ppf * pph * ppw, 1, self.head_dim).contiguous()
        sin_full = sin_half.repeat_interleave(2, dim=-1).view(1, ppf * pph * ppw, 1, self.head_dim).contiguous()
        val = (cos_half, sin_half, cos_full, sin_full)
        self._rope_cache[key] = val
        return val

    # ------------------------------------------------------------ Workspace

    def _get_workspace(self, bs: int, f_lat: int, h_lat: int, w_lat: int, s_txt: int) -> dict[str, Any]:
        key = (bs, f_lat, h_lat, w_lat, s_txt)
        ws = self._workspaces.get(key)
        if ws is not None:
            return ws
        p_t, p_h, p_w = self.cfg.patch_size
        ppf, pph, ppw = f_lat // p_t, h_lat // p_h, w_lat // p_w
        s_img = ppf * pph * ppw
        use_xkv = self.use_xattn_kv_for(s_img)
        ws = {
            "key": key,
            "bs": bs,
            "f_lat": f_lat,
            "h_lat": h_lat,
            "w_lat": w_lat,
            "ppf": ppf,
            "pph": pph,
            "ppw": ppw,
            "s_img": s_img,
            "s_txt": s_txt,
            "use_xattn_kv": use_xkv,
            "use_cudagraph": self.use_cudagraph_for(s_img),
            "use_cublaslt_gelu": self.use_cublaslt_gelu_for(s_img),
            # Static graph inputs / outputs
            "in_latents": torch.empty((bs, int(self.cfg.in_channels), f_lat, h_lat, w_lat), device=self.device, dtype=self.dtype),
            "in_timestep": torch.empty((bs,), device=self.device, dtype=torch.float32),
            "in_enc_raw": torch.empty((bs, s_txt, int(self.cfg.text_dim)), device=self.device, dtype=self.dtype),
            "in_mods": torch.empty((self.num_layers, 6, self.dim), device=self.device, dtype=torch.float32) if self.use_mod_table else None,
            "in_out_mod": torch.empty((2, self.dim), device=self.device, dtype=torch.float32) if self.use_mod_table else None,
            "xattn_k": [torch.empty((bs, self.heads, s_txt, self.head_dim), device=self.device, dtype=self.dtype) for _ in range(self.num_layers)] if use_xkv else None,
            "xattn_v": [torch.empty((bs, self.heads, s_txt, self.head_dim), device=self.device, dtype=self.dtype) for _ in range(self.num_layers)] if use_xkv else None,
            # Static scratch buffers
            "res": torch.empty((bs, s_img, self.dim), device=self.device, dtype=self.dtype),
            "norm": torch.empty((bs, s_img, self.dim), device=self.device, dtype=self.dtype),
            "upd": torch.empty((bs, s_img, self.dim), device=self.device, dtype=self.dtype),
            "qkv": torch.empty((bs, s_img, 3 * self.dim), device=self.device, dtype=self.dtype),
            "q2": torch.empty((bs, s_img, self.dim), device=self.device, dtype=self.dtype),
            "out_pred": torch.empty((bs, int(self.cfg.out_channels), f_lat, h_lat, w_lat), device=self.device, dtype=self.dtype),
        }
        self._workspaces[key] = ws
        return ws

    # ------------------------------------------------- Per-request precomputes

    @torch.no_grad()
    def precompute_xattn_kv(self, ws: dict[str, Any], enc_raw: torch.Tensor) -> None:
        """Precompute exact cross-attention K/V for all 40 blocks ONCE per request."""
        enc_emb = self.module.condition_embedder.text_embedder(enc_raw)
        bs, s_txt, _ = enc_emb.shape
        for i, block in enumerate(self.module.blocks):
            a2 = block.attn2
            k = F.rms_norm(F.linear(enc_emb, a2.to_k.weight, a2.to_k.bias), (self.dim,), a2.norm_k.weight, self.eps)
            v = F.linear(enc_emb, a2.to_v.weight, a2.to_v.bias)
            ws["xattn_k"][i].copy_(k.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2))
            ws["xattn_v"][i].copy_(v.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2))
        WAN_OPT_HITS["xattn_kv_cache"] += 1

    @torch.no_grad()
    def precompute_mod_tables(
        self, timesteps: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute all steps' AdaLN modulation tables across all 40 blocks + norm_out."""
        t_vec = torch.stack(
            [t.to(device=self.device, dtype=torch.float32).reshape(()) for t in timesteps], dim=0
        )  # (N_steps,)
        ce = self.module.condition_embedder
        ts_proj = ce.timesteps_proj(t_vec)
        target_dtype = next(iter(ce.time_embedder.parameters())).dtype
        if ts_proj.dtype != target_dtype and target_dtype != torch.int8:
            ts_proj = ts_proj.to(target_dtype)
        temb = ce.time_embedder(ts_proj).to(self.dtype)  # (N_steps, D)
        tproj = ce.time_proj(ce.act_fn(temb)).unflatten(1, (6, self.dim)).float()  # (N_steps, 6, D)
        # (N_steps, L, 6, D)
        all_mods = (self._ss_tables.unsqueeze(0) + tproj.unsqueeze(1)).contiguous()
        # (N_steps, 2, D)
        all_out_mods = (self._out_ss_table.unsqueeze(0) + temb.float().unsqueeze(1)).contiguous()
        WAN_OPT_HITS["mod_table"] += 1
        return all_mods, all_out_mods

    # ---------------------------------------------------- Core DiT forward

    @torch.no_grad()
    def _run_dit_body(self, ws: dict[str, Any]) -> None:
        from difflet.backends.cuda.wan import fused_block as fb

        bs = ws["bs"]
        s_img = ws["s_img"]
        rows = bs * s_img
        mod = self.module

        # 1. RoPE tables (static per-shape 7 MB cache; mathematically identical to mod.rope)
        cos_half, sin_half, cos_full, sin_full = self._get_rope(ws["f_lat"], ws["h_lat"], ws["w_lat"])

        # 2. Patch embedding -> res (B, S, D)
        hs = mod.patch_embedding(ws["in_latents"]).flatten(2).transpose(1, 2)
        ws["res"].copy_(hs)
        res = ws["res"]
        norm = ws["norm"]
        upd = ws["upd"]
        qkv = ws["qkv"]
        q2 = ws["q2"]

        # 3. Modulation tables & cross-attn source
        use_xkv = ws["use_xattn_kv"]
        if self.use_mod_table:
            mods = ws["in_mods"]          # (L, 6, D) fp32
            out_mod = ws["in_out_mod"]    # (2, D) fp32
            enc_emb = None if use_xkv else mod.condition_embedder.text_embedder(ws["in_enc_raw"])
        else:
            ce = mod.condition_embedder
            ts_proj = ce.timesteps_proj(ws["in_timestep"][0:1])
            target_dtype = next(iter(ce.time_embedder.parameters())).dtype
            if ts_proj.dtype != target_dtype and target_dtype != torch.int8:
                ts_proj = ts_proj.to(target_dtype)
            temb = ce.time_embedder(ts_proj).to(self.dtype)
            tproj = ce.time_proj(ce.act_fn(temb)).unflatten(1, (6, self.dim)).float()
            mods = (self._ss_tables + tproj).contiguous()
            out_mod = (self._out_ss_table + temb.float()).contiguous()
            enc_emb = None if use_xkv else ce.text_embedder(ws["in_enc_raw"])

        use_dbl = self.use_dbl_fuse and self.can_exact_tile
        use_pack = self.use_pack_qkv and self.can_exact_tile
        use_lt = ws["use_cublaslt_gelu"] and hasattr(torch, "_addmm_activation")
        nw_qkv = 4 if s_img <= _SMALL_SEQ_THRESHOLD else 8

        # Initial block-0 AdaLN
        if use_dbl:
            _adaln_only_tiled_kernel[(rows,)](
                res, mods[0, 0], mods[0, 1], norm, self.eps,
                D_CONST=self.dim, TILE=self.tile, N_TILES=self.n_tiles, num_warps=4,
            )

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            for i, block in enumerate(mod.blocks):
                m_i = mods[i]
                if not use_dbl:
                    sh = m_i[0].view(1, 1, self.dim).expand(bs, 1, self.dim)
                    sc = m_i[1].view(1, 1, self.dim).expand(bs, 1, self.dim)
                    norm = fb.layer_norm(res, self.eps, shift=sh, scale=sc)

                # --- Self-Attention (attn1) ---
                a1 = block.attn1
                if use_pack:
                    w_qkv = self._w_qkv[i]
                    b_qkv = self._b_qkv[i]
                    if b_qkv is not None:
                        torch.addmm(b_qkv, norm.view(rows, self.dim), w_qkv.t(), out=qkv.view(rows, 3 * self.dim))
                    else:
                        torch.mm(norm.view(rows, self.dim), w_qkv.t(), out=qkv.view(rows, 3 * self.dim))
                    _qkv_halfsplit_inplace_tiled_kernel[(rows * 2,)](
                        qkv, self._nq_hs[i], self._nk_hs[i], cos_half, sin_half, s_img, self.eps,
                        D_CONST=self.dim, HALF_DH=self.head_dim // 2, HEADS_PER_TILE=8, N_TILES=self.n_tiles,
                        num_warps=nw_qkv,
                    )
                    qv = qkv[:, :, :self.dim].unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                    kv = qkv[:, :, self.dim:2 * self.dim].unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                    vv = qkv[:, :, 2 * self.dim:].unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                else:
                    q_lin = F.linear(norm, a1.to_q.weight, a1.to_q.bias)
                    k_lin = F.linear(norm, a1.to_k.weight, a1.to_k.bias)
                    v_lin = F.linear(norm, a1.to_v.weight, a1.to_v.bias)
                    q_rot = fb.rms_norm_rotary(q_lin, a1.norm_q.weight, self.eps, cos_full, sin_full, self.head_dim)
                    k_rot = fb.rms_norm_rotary(k_lin, a1.norm_k.weight, self.eps, cos_full, sin_full, self.head_dim)
                    qv = q_rot.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                    kv = k_rot.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                    vv = v_lin.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

                a1_out = F.scaled_dot_product_attention(qv, kv, vv, scale=self.scale)
                a1_flat = a1_out.transpose(1, 2).reshape(rows, self.dim)

                # --- Output proj + C1 (gated_residual + affine norm2) ---
                o1_lin = a1.to_out[0]
                if use_dbl:
                    torch.mm(a1_flat, o1_lin.weight.t(), out=upd.view(rows, self.dim))
                    has_b1 = o1_lin.bias is not None
                    _c1_gated_res_bias_affine_ln_tiled_kernel[(rows,)](
                        res, upd, o1_lin.bias if has_b1 else upd,
                        m_i[2], block.norm2.weight, block.norm2.bias, norm, self.eps,
                        HAS_UPD_BIAS=has_b1, D_CONST=self.dim, TILE=self.tile, N_TILES=self.n_tiles,
                        num_warps=4,
                    )
                else:
                    a1_proj = F.linear(a1_flat, o1_lin.weight, o1_lin.bias).view(bs, s_img, self.dim)
                    g1 = m_i[2].view(1, 1, self.dim).expand(bs, 1, self.dim)
                    res = fb.gated_residual(res, a1_proj, g1)
                    norm = fb.layer_norm(res, self.eps, weight=block.norm2.weight, bias=block.norm2.bias)

                # --- Cross-Attention (attn2) ---
                a2 = block.attn2
                if a2.to_q.bias is not None:
                    torch.addmm(a2.to_q.bias, norm.view(rows, self.dim), a2.to_q.weight.t(), out=q2.view(rows, self.dim))
                else:
                    torch.mm(norm.view(rows, self.dim), a2.to_q.weight.t(), out=q2.view(rows, self.dim))
                q2v = F.rms_norm(q2, (self.dim,), a2.norm_q.weight, self.eps).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

                if use_xkv:
                    ck, cv = ws["xattn_k"][i], ws["xattn_v"][i]
                else:
                    ck = F.rms_norm(F.linear(enc_emb, a2.to_k.weight, a2.to_k.bias), (self.dim,), a2.norm_k.weight, self.eps).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                    cv = F.linear(enc_emb, a2.to_v.weight, a2.to_v.bias).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

                a2_out = F.scaled_dot_product_attention(q2v, ck, cv, scale=self.scale)
                a2_flat = a2_out.transpose(1, 2).reshape(rows, self.dim)

                # --- Output proj + C2 (residual add + norm3 AdaLN) ---
                o2_lin = a2.to_out[0]
                if use_dbl:
                    torch.mm(a2_flat, o2_lin.weight.t(), out=upd.view(rows, self.dim))
                    has_b2 = o2_lin.bias is not None
                    _c2_add_bias_adaln_tiled_kernel[(rows,)](
                        res, upd, o2_lin.bias if has_b2 else upd,
                        m_i[3], m_i[4], norm, self.eps,
                        HAS_UPD_BIAS=has_b2, D_CONST=self.dim, TILE=self.tile, N_TILES=self.n_tiles,
                        num_warps=4,
                    )
                else:
                    a2_proj = F.linear(a2_flat, o2_lin.weight, o2_lin.bias).view(bs, s_img, self.dim)
                    res = res + a2_proj
                    csh = m_i[3].view(1, 1, self.dim).expand(bs, 1, self.dim)
                    csc = m_i[4].view(1, 1, self.dim).expand(bs, 1, self.dim)
                    norm = fb.layer_norm(res, self.eps, shift=csh, scale=csc)

                # --- FFN (5120 -> 13824 -> 5120) ---
                ffn = block.ffn
                if use_lt and ffn.net_in.bias is not None:
                    ff_mid = torch._addmm_activation(
                        ffn.net_in.bias, norm.view(rows, self.dim), ffn.net_in.weight.t(), use_gelu=True
                    )
                else:
                    ff_mid = F.gelu(
                        F.linear(norm.view(rows, self.dim), ffn.net_in.weight, ffn.net_in.bias),
                        approximate="tanh",
                    )

                # --- FFN out proj + C3 (cross-block gated_res + next AdaLN / final norm_out) ---
                if use_dbl:
                    torch.mm(ff_mid, ffn.net_out.weight.t(), out=upd.view(rows, self.dim))
                    has_bf = ffn.net_out.bias is not None
                    if i + 1 < self.num_layers:
                        nxt_sh, nxt_sc = mods[i + 1, 0], mods[i + 1, 1]
                    else:
                        nxt_sh, nxt_sc = out_mod[0], out_mod[1]
                    _c3_gated_res_bias_adaln_tiled_kernel[(rows,)](
                        res, upd, ffn.net_out.bias if has_bf else upd,
                        m_i[5], nxt_sh, nxt_sc, norm, self.eps,
                        HAS_UPD_BIAS=has_bf, D_CONST=self.dim, TILE=self.tile, N_TILES=self.n_tiles,
                        num_warps=4,
                    )
                else:
                    ff_proj = F.linear(ff_mid, ffn.net_out.weight, ffn.net_out.bias).view(bs, s_img, self.dim)
                    cg = m_i[5].view(1, 1, self.dim).expand(bs, 1, self.dim)
                    res = fb.gated_residual(res, ff_proj, cg)

        # 4. Final norm_out (if not already fused in last C3) + proj_out + unpatchify
        if not use_dbl:
            osh = out_mod[0].view(1, 1, self.dim).expand(bs, 1, self.dim)
            osc = out_mod[1].view(1, 1, self.dim).expand(bs, 1, self.dim)
            norm = fb.layer_norm(res, self.eps, shift=osh, scale=osc)

        out_lin = mod.proj_out(norm)
        p_t, p_h, p_w = self.cfg.patch_size
        out_5d = (
            out_lin.reshape(bs, ws["ppf"], ws["pph"], ws["ppw"], p_t, p_h, p_w, -1)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )
        ws["out_pred"].copy_(out_5d)

    @torch.no_grad()
    def _ensure_graph(self, ws: dict[str, Any]) -> torch.cuda.CUDAGraph:
        key = ws["key"]
        g = self._graphs.get(key)
        if g is not None:
            return g
        # Warmup on a side stream so Triton JIT & cuBLAS/cuDNN workspaces initialize cleanly
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._run_dit_body(ws)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_dit_body(ws)
        torch.cuda.synchronize(self.device)
        self._graphs[key] = g
        WAN_OPT_HITS["cudagraph_capture"] += 1
        return g

    @torch.no_grad()
    def run_step(
        self,
        ws: dict[str, Any],
        latents_bf16: torch.Tensor,
        timestep_f32: torch.Tensor,
        step_mods: torch.Tensor | None,
        step_out_mod: torch.Tensor | None,
        enc_raw: torch.Tensor | None,
        *,
        allow_graph: bool = True,
    ) -> torch.Tensor:
        ws["in_latents"].copy_(latents_bf16)
        ws["in_timestep"].copy_(timestep_f32)
        if step_mods is not None:
            ws["in_mods"].copy_(step_mods)
            ws["in_out_mod"].copy_(step_out_mod)
        if enc_raw is not None:
            ws["in_enc_raw"].copy_(enc_raw)

        if self.use_pack_qkv and self.can_exact_tile:
            WAN_OPT_HITS["pack_qkv_halfsplit"] += 1
        if self.use_dbl_fuse and self.can_exact_tile:
            WAN_OPT_HITS["dbl_fuse"] += 1
        if ws["use_cublaslt_gelu"]:
            WAN_OPT_HITS["cublaslt_gelu"] += 1

        if ws["use_cudagraph"] and allow_graph:
            g = self._ensure_graph(ws)
            g.replay()
            WAN_OPT_HITS["cudagraph_replay"] += 1
        else:
            self._run_dit_body(ws)
        return ws["out_pred"]

    @torch.no_grad()
    def forward_direct(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_seq_len: int | None = None,
    ) -> torch.Tensor:
        """Direct single-call entrypoint (used for warmup and DIFFLET_WAN_GPU_LOOP=0 LOO)."""
        if (
            timestep_seq_len is not None
            or timestep.ndim != 1
            or hidden_states.ndim != 5
            or hidden_states.dtype != self.dtype
            or (timestep.numel() > 1 and not bool((timestep == timestep[0]).all()))
        ):
            return self.module(hidden_states, timestep, encoder_hidden_states, timestep_seq_len=timestep_seq_len)
        bs, _, f_lat, h_lat, w_lat = hidden_states.shape
        s_txt = int(encoder_hidden_states.shape[1])
        ws = self._get_workspace(bs, f_lat, h_lat, w_lat, s_txt)
        if ws["use_xattn_kv"]:
            self.precompute_xattn_kv(ws, encoder_hidden_states)
        step_mods, step_out_mod = (None, None)
        if self.use_mod_table:
            all_m, all_om = self.precompute_mod_tables([timestep[0]])
            step_mods, step_out_mod = all_m[0], all_om[0]
        return self.run_step(
            ws,
            hidden_states,
            timestep.float(),
            step_mods,
            step_out_mod,
            None if ws["use_xattn_kv"] else encoder_hidden_states,
            allow_graph=False,
        ).clone()


# ---------------------------------------------------------------------------
# Fast GPU-resident end-to-end generation driver (Wan 2.1 & Wan 2.2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_wan_fast_generate(
    app: Any,
    prompt: str | list[str],
    *,
    num_inference_steps: int,
    guidance_scale: float,
    guidance_scale_2: float | None,
    negative_prompt: str | list[str] | None,
    seed: int | None,
    latents: torch.Tensor | None,
    num_frames: int,
    output_type: str,
) -> torch.Tensor:
    """Drop-in GPU-resident replacement for ``WanOrchestrator.__call__`` on single-GPU CUDA."""
    from difflet.models.wan.experts import HIGH_NOISE, LOW_NOISE

    WAN_OPT_HITS["gpu_loop"] += 1
    pipe = app.pipeline
    device = app.device
    dtype = app.dtype

    # 1. Initial latents on host (exact RNG parity with WanOrchestrator.prepare_latents)
    generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    latents_host = pipe.prepare_latents(
        batch_size=1,
        channels=int(app.config.in_channels),
        height=app.shape["height"],
        width=app.shape["width"],
        num_frames=num_frames,
        dtype=torch.float32,
        generator=generator,
        latents=latents,
    ).to(torch.float32)

    # 2. Prompt encoding via existing UMT5 wrapper (returns zero-padded host BF16 tensor)
    prompt_embeds_host = pipe.encode_prompt(prompt=prompt)
    need_cfg = float(guidance_scale) > 1.0 or (
        guidance_scale_2 is not None and float(guidance_scale_2) > 1.0
    )
    neg_embeds_host = None
    if need_cfg or negative_prompt is not None:
        neg_embeds_host = pipe.encode_prompt(prompt=negative_prompt if negative_prompt is not None else "")

    # 3. Scheduler setup on GPU (exact FP32 UniPC parity, verified max_abs < 5e-7)
    num_steps = max(int(num_inference_steps), 1)
    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_steps, device=device)
    timesteps = list(scheduler.timesteps)
    train_timesteps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    boundary_timestep = (
        float(pipe.boundary_ratio) * float(train_timesteps)
        if pipe.boundary_ratio is not None
        else None
    )

    latents_gpu = latents_host.to(device=device, dtype=torch.float32)
    cond_gpu = prompt_embeds_host.to(device=device, dtype=dtype)
    uncond_gpu = neg_embeds_host.to(device=device, dtype=dtype) if neg_embeds_host is not None else None

    _, _, f_lat, h_lat, w_lat = latents_gpu.shape
    s_txt = int(cond_gpu.shape[1])

    # Identify active expert(s) & runners
    runner1: WanFusedRunner = app.transformer._fused_runner
    runner2: WanFusedRunner | None = (
        app.transformer_2._fused_runner if app.transformer_2 is not None else None
    )

    # Determine which steps use which expert and guidance scale
    step_experts: list[tuple[str, WanFusedRunner, float]] = []
    for ts in timesteps:
        ts_val = float(ts.detach().float().item())
        use_r2 = runner2 is not None and boundary_timestep is not None and ts_val < boundary_timestep
        r = runner2 if use_r2 else runner1
        name = LOW_NOISE if use_r2 else HIGH_NOISE
        sc = (
            float(guidance_scale_2)
            if (guidance_scale_2 is not None and boundary_timestep is not None and ts_val < boundary_timestep)
            else float(guidance_scale)
        )
        step_experts.append((name, r, sc))

    # Precompute mod tables & cross-attention K/V once per active expert for this request
    active_runners = list(dict.fromkeys(r for _, r, _ in step_experts))
    mods_by_runner: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}
    ws_by_runner_bs: dict[tuple[int, int], dict[str, Any]] = {}
    # Pre-check which batch sizes each runner needs (B=2 for batched CFG, B=1 for unbatched/cfg<=1)
    enc_b2 = torch.cat([uncond_gpu, cond_gpu], dim=0) if uncond_gpu is not None else None

    for r in active_runners:
        mods_by_runner[id(r)] = r.precompute_mod_tables(timesteps) if r.use_mod_table else None
        needed_bs = set()
        for _, sr, sc in step_experts:
            if sr is r:
                needed_bs.add(2 if (sc > 1.0 and r.use_batcfg and uncond_gpu is not None) else 1)
        for bs in needed_bs:
            ws = r._get_workspace(bs, f_lat, h_lat, w_lat, s_txt)
            ws_by_runner_bs[(id(r), bs)] = ws
            if ws["use_xattn_kv"]:
                if bs == 2:
                    r.precompute_xattn_kv(ws, enc_b2)
                else:
                    # For B=1 sequential CFG, precompute cond & uncond separately
                    r.precompute_xattn_kv(ws, cond_gpu)

    # For B=1 sequential CFG with xattn_kv=1, keep separate uncond K/V workspace
    uncond_ws_by_runner: dict[int, dict[str, Any]] = {}
    for r in active_runners:
        ws1 = ws_by_runner_bs.get((id(r), 1))
        if ws1 is not None and ws1["use_xattn_kv"] and (not r.use_batcfg) and any(sr is r and sc > 1.0 for _, sr, sc in step_experts):
            # Allocate a second KV cache pair for uncond without duplicating the graph
            u_k = [torch.empty_like(t) for t in ws1["xattn_k"]]
            u_v = [torch.empty_like(t) for t in ws1["xattn_v"]]
            c_k = [t.clone() for t in ws1["xattn_k"]]
            c_v = [t.clone() for t in ws1["xattn_v"]]
            r.precompute_xattn_kv(ws1, uncond_gpu)
            for idx in range(r.num_layers):
                u_k[idx].copy_(ws1["xattn_k"][idx])
                u_v[idx].copy_(ws1["xattn_v"][idx])
            uncond_ws_by_runner[id(r)] = {"cond_k": c_k, "cond_v": c_v, "uncond_k": u_k, "uncond_v": u_v}

    # Skip CUDA Graph capture on 1-2 step startup smoke calls so serve startup stays instant
    allow_graph = num_steps > 2

    pipe._last_boundary_timestep = boundary_timestep
    pipe.last_step_experts = []
    pipe.last_step_seconds = []

    lat_bf16_b2 = torch.empty((2, int(app.config.in_channels), f_lat, h_lat, w_lat), device=device, dtype=dtype) if enc_b2 is not None else None

    for step_idx, ts in enumerate(timesteps):
        t0 = time.perf_counter()
        expert_name, r, scale = step_experts[step_idx]
        pipe.last_step_experts.append(expert_name)

        mod_pair = mods_by_runner[id(r)]
        step_mods = mod_pair[0][step_idx] if mod_pair is not None else None
        step_out_mod = mod_pair[1][step_idx] if mod_pair is not None else None

        if scale > 1.0 and r.use_batcfg and uncond_gpu is not None:
            ws = ws_by_runner_bs[(id(r), 2)]
            lat_b1 = latents_gpu.to(dtype)
            lat_bf16_b2[0:1].copy_(lat_b1)
            lat_bf16_b2[1:2].copy_(lat_b1)
            ts_b2 = ts.to(device=device, dtype=torch.float32).reshape(1).expand(2)
            pred_b2 = r.run_step(
                ws, lat_bf16_b2, ts_b2, step_mods, step_out_mod,
                None if ws["use_xattn_kv"] else enc_b2,
                allow_graph=allow_graph,
            )
            uncond_p = pred_b2[0:1].float()
            cond_p = pred_b2[1:2].float()
            noise_pred = uncond_p + scale * (cond_p - uncond_p)
            pipe._count_forwards(expert_name, 2)
            WAN_OPT_HITS["batched_cfg"] += 1
        else:
            ws = ws_by_runner_bs[(id(r), 1)]
            lat_b1 = latents_gpu.to(dtype)
            ts_b1 = ts.to(device=device, dtype=torch.float32).reshape(1)
            if scale > 1.0 and ws["use_xattn_kv"] and id(r) in uncond_ws_by_runner:
                kv_pair = uncond_ws_by_runner[id(r)]
                for idx in range(r.num_layers):
                    ws["xattn_k"][idx].copy_(kv_pair["cond_k"][idx])
                    ws["xattn_v"][idx].copy_(kv_pair["cond_v"][idx])
            cond_p = r.run_step(
                ws, lat_b1, ts_b1, step_mods, step_out_mod,
                None if ws["use_xattn_kv"] else cond_gpu,
                allow_graph=allow_graph,
            ).float().clone()
            if scale > 1.0 and uncond_gpu is not None:
                if ws["use_xattn_kv"] and id(r) in uncond_ws_by_runner:
                    kv_pair = uncond_ws_by_runner[id(r)]
                    for idx in range(r.num_layers):
                        ws["xattn_k"][idx].copy_(kv_pair["uncond_k"][idx])
                        ws["xattn_v"][idx].copy_(kv_pair["uncond_v"][idx])
                uncond_p = r.run_step(
                    ws, lat_b1, ts_b1, step_mods, step_out_mod,
                    None if ws["use_xattn_kv"] else uncond_gpu,
                    allow_graph=allow_graph,
                ).float()
                noise_pred = uncond_p + scale * (cond_p - uncond_p)
                pipe._count_forwards(expert_name, 2)
            else:
                noise_pred = cond_p
                pipe._count_forwards(expert_name, 1)

        latents_gpu = scheduler.step(noise_pred, ts, latents_gpu, return_dict=False)[0]
        pipe.last_step_seconds.append(time.perf_counter() - t0)

    # Emit one concise runtime-hit line per generation for serving route verification
    primary_runner = active_runners[0]
    primary_ws = next(iter(ws_by_runner_bs.values()))
    used_batcfg = any(
        sc > 1.0 and sr.use_batcfg and uncond_gpu is not None for _, sr, sc in step_experts
    )
    print(
        "[difflet wan candidate] runtime_hit "
        f"fast_load={WAN_OPT_HITS['fast_load'] > 0} "
        f"batched_cfg={used_batcfg} "
        f"xattn_kv={primary_ws['use_xattn_kv']} "
        f"cudagraph={primary_ws['use_cudagraph'] and allow_graph} "
        f"pack_qkv_halfsplit={primary_runner.use_pack_qkv and primary_runner.can_exact_tile} "
        f"dbl_fuse={primary_runner.use_dbl_fuse and primary_runner.can_exact_tile} "
        f"cublaslt_gelu={primary_ws['use_cublaslt_gelu']} "
        f"gpu_loop=True "
        f"vae_fast={output_type != 'latent'}",
        flush=True,
    )

    if output_type == "latent":
        return latents_gpu.cpu()

    # 4. GPU VAE denorm + decode + pinned host copy
    vae_wrap = app.vae_decoder
    vae = getattr(vae_wrap, "vae", None)
    if vae is not None:
        v_cfg = vae.config
        v_dtype = vae.dtype
        lat_dec = latents_gpu.to(dtype=v_dtype)
        mean = getattr(v_cfg, "latents_mean", None)
        std = getattr(v_cfg, "latents_std", None)
        if mean is not None and std is not None and len(mean) > 0 and len(std) > 0:
            mean_t = torch.tensor(mean, dtype=v_dtype, device=device).view(1, -1, 1, 1, 1)
            std_t = torch.tensor(std, dtype=v_dtype, device=device).view(1, -1, 1, 1, 1)
            lat_dec = lat_dec * std_t + mean_t
        frames_gpu = vae.decode(lat_dec, return_dict=False)[0].float()
        host_buf = torch.empty(frames_gpu.shape, dtype=torch.float32, pin_memory=True)
        host_buf.copy_(frames_gpu, non_blocking=True)
        torch.cuda.synchronize(device)
        WAN_OPT_HITS["vae_fast"] += 1
        return host_buf

    return pipe._decode_latents(latents_gpu.cpu())
