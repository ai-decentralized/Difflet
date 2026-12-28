"""SM100 (B200) fused Triton kernels, text-padding trim + cuDNN FlashAttention,
AdaLN modulation table precompute, and full-DiT CUDA Graph runner for
HunyuanVideo 1.0 (20 dual-stream + 40 single-stream blocks, dim=3072, 24 heads x 128).

Master kill-switch:
- ``DIFFLET_HV10_OPT=1`` (default): enable all accepted candidate optimizations.
- ``DIFFLET_HV10_OPT=0``: disable every candidate optimization and execute exact
  unmodified Baseline 2 behavior.

Individual sub-switches (active only when ``DIFFLET_HV10_OPT=1``) for LOO ablation:
- ``DIFFLET_HV10_TRIM_CUDNN`` (default 1): trim padded text tokens after
  ``context_embedder`` (``S_t = valid_txt``, ``attention_mask=None``) and dispatch
  mask-free ``SDPBackend.CUDNN_ATTENTION``.
- ``DIFFLET_HV10_FUSED_QK_ROPE`` (default 1): packed QKV + single-CTA fused Triton
  RMSNorm + video-only 3D interleaved RoPE + V gather writing contiguous ``[1, H, S, D]``
  (BHSD) directly for cuDNN FlashAttention across all 60 blocks.
- ``DIFFLET_HV10_TRITON_ADALN`` (default 1): fused Triton AdaLN / GatedResidual
  (``num_warps=4`` on SM100) across all 60 blocks and ``norm_out``.
- ``DIFFLET_HV10_DOUBLE_FUSED_ADALN`` (default 1): double-fused
  ``gated_residual_adaln`` combining block residual add with next LayerNorm+AdaLN.
- ``DIFFLET_HV10_FUSED_GELU`` (default 1): cuBLASLt fused Linear + GELU(tanh)
  epilogue (``torch._addmm_activation``) on all 60 video/joint MLP up-projections.
- ``DIFFLET_HV10_ZERO_CONCAT_PROJ_OUT`` (default 1): zero-concat two-GEMM accumulate
  for all 40 single-stream ``proj_out`` layers (eliminates 315 MB/block concat copy).
- ``DIFFLET_HV10_MOD_TABLE`` (default 1): precompute ``time_text_embed`` and all 81
  AdaLN modulation linears once at ``M=num_steps`` (6.8 GB weights read once vs 50x).
- ``DIFFLET_HV10_CUDAGRAPH`` (default 1): full-DiT CUDA Graph replay covering
  ``x_embedder``, ``context_embedder``, text trim, 20 dual + 40 single blocks,
  ``norm_out``, ``proj_out``, and unpatchify.
- ``DIFFLET_HV10_FAST_POSTPROC`` (default 1): GPU-side ``[-1, 1]`` clamp +
  pre-allocated pinned CPU tensor D2H (eliminates double permute/rescale + unpinned bounce).
"""

from __future__ import annotations

import math
import os
import weakref
from collections import OrderedDict

import torch
import torch.nn.functional as F
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


def opt_enabled() -> bool:
    return os.environ.get("DIFFLET_HV10_OPT", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def sub_enabled(name: str, default: bool = True) -> bool:
    if not opt_enabled():
        return False
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in {"0", "false", "no", "off"}


def fast_postproc_enabled() -> bool:
    return sub_enabled("DIFFLET_HV10_FAST_POSTPROC", True)


if HAS_TRITON:

    @triton.jit
    def _adaln_kernel(
        x_ptr,
        sh_ptr,
        sc_ptr,
        out_ptr,
        N: tl.constexpr,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        norm = xc * rstd
        sh = tl.load(sh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = norm * (1.0 + sc) + sh
        tl.store(out_ptr + base, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gated_residual_kernel(
        h_ptr,
        u_ptr,
        g_ptr,
        out_ptr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        h = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (h + (u * g).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + base, y, mask=mask)

    @triton.jit
    def _gated_residual_adaln_kernel(
        h_ptr,
        u_ptr,
        g_ptr,
        sh_ptr,
        sc_ptr,
        out_h_ptr,
        out_n_ptr,
        N: tl.constexpr,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        base = row * N + offs
        h = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        new_h_bf16 = (h + (u * g).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(out_h_ptr + base, new_h_bf16, mask=mask)
        x = new_h_bf16.to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        norm = xc * rstd
        sh = tl.load(sh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = norm * (1.0 + sc) + sh
        tl.store(out_n_ptr + base, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dual_qk_norm_rope_bhsd_kernel(
        qkv_v_ptr,
        qkv_t_ptr,
        w_qv_ptr,
        w_kv_ptr,
        w_qt_ptr,
        w_kt_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        vo_ptr,
        s_v,
        s_tot,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        eps,
    ):
        """Dual-stream packed QKV -> RMSNorm + video-only 3D RoPE + V gather in contiguous BHSD."""
        tok = tl.program_id(0)
        hb = tl.program_id(1)
        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        d_offs = tl.arange(0, HEAD_DIM)
        hd_offs = tl.arange(0, HALF_DIM)
        inner = H * HEAD_DIM
        out_off = h_offs[:, None] * (s_tot * HEAD_DIM) + tok * HEAD_DIM + d_offs[None, :]

        if tok < s_v:
            base = tok * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
            q_raw = tl.load(qkv_v_ptr + base).to(tl.float32)
            k_raw = tl.load(qkv_v_ptr + base + inner).to(tl.float32)
            v_raw = tl.load(qkv_v_ptr + base + 2 * inner)
            wq = tl.load(w_qv_ptr + d_offs).to(tl.float32)
            wk = tl.load(w_kv_ptr + d_offs).to(tl.float32)
            c = tl.load(cos_ptr + tok * HALF_DIM + hd_offs).to(tl.float32)[None, :]
            s = tl.load(sin_ptr + tok * HALF_DIM + hd_offs).to(tl.float32)[None, :]

            tl.store(vo_ptr + out_off, v_raw)

            q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM + eps)
            qn = (
                (q_raw * q_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wq[None, :]
            ).to(tl.bfloat16).to(tl.float32)
            q0, q1 = tl.split(tl.reshape(qn, (BLOCK_H, HALF_DIM, 2)))
            qy = tl.reshape(
                tl.join(q0 * c - q1 * s, q0 * s + q1 * c), (BLOCK_H, HEAD_DIM)
            ).to(tl.bfloat16)
            tl.store(qo_ptr + out_off, qy)

            k_rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM + eps)
            kn = (
                (k_raw * k_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wk[None, :]
            ).to(tl.bfloat16).to(tl.float32)
            k0, k1 = tl.split(tl.reshape(kn, (BLOCK_H, HALF_DIM, 2)))
            ky = tl.reshape(
                tl.join(k0 * c - k1 * s, k0 * s + k1 * c), (BLOCK_H, HEAD_DIM)
            ).to(tl.bfloat16)
            tl.store(ko_ptr + out_off, ky)
        else:
            lt = tok - s_v
            base = lt * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
            q_raw = tl.load(qkv_t_ptr + base).to(tl.float32)
            k_raw = tl.load(qkv_t_ptr + base + inner).to(tl.float32)
            v_raw = tl.load(qkv_t_ptr + base + 2 * inner)
            wq = tl.load(w_qt_ptr + d_offs).to(tl.float32)
            wk = tl.load(w_kt_ptr + d_offs).to(tl.float32)

            tl.store(vo_ptr + out_off, v_raw)

            q_rstd_t = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM + eps)
            qn_t = (
                (q_raw * q_rstd_t[:, None]).to(tl.bfloat16).to(tl.float32) * wq[None, :]
            ).to(tl.bfloat16)
            tl.store(qo_ptr + out_off, qn_t)

            k_rstd_t = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM + eps)
            kn_t = (
                (k_raw * k_rstd_t[:, None]).to(tl.bfloat16).to(tl.float32) * wk[None, :]
            ).to(tl.bfloat16)
            tl.store(ko_ptr + out_off, kn_t)

    @triton.jit
    def _single_qk_norm_rope_bhsd_kernel(
        qkv_ptr,
        w_q_ptr,
        w_k_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        vo_ptr,
        s_v,
        s_tot,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        eps,
    ):
        """Single-stream packed QKV -> RMSNorm + video-only 3D RoPE + V gather in contiguous BHSD."""
        tok = tl.program_id(0)
        hb = tl.program_id(1)
        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        d_offs = tl.arange(0, HEAD_DIM)
        hd_offs = tl.arange(0, HALF_DIM)
        inner = H * HEAD_DIM
        base = tok * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
        out_off = h_offs[:, None] * (s_tot * HEAD_DIM) + tok * HEAD_DIM + d_offs[None, :]

        q_raw = tl.load(qkv_ptr + base).to(tl.float32)
        k_raw = tl.load(qkv_ptr + base + inner).to(tl.float32)
        v_raw = tl.load(qkv_ptr + base + 2 * inner)
        wq = tl.load(w_q_ptr + d_offs).to(tl.float32)
        wk = tl.load(w_k_ptr + d_offs).to(tl.float32)
        tl.store(vo_ptr + out_off, v_raw)

        q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM + eps)
        qn_bf = (
            (q_raw * q_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wq[None, :]
        ).to(tl.bfloat16)
        k_rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM + eps)
        kn_bf = (
            (k_raw * k_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wk[None, :]
        ).to(tl.bfloat16)

        if tok < s_v:
            c = tl.load(cos_ptr + tok * HALF_DIM + hd_offs).to(tl.float32)[None, :]
            s = tl.load(sin_ptr + tok * HALF_DIM + hd_offs).to(tl.float32)[None, :]
            qn = qn_bf.to(tl.float32)
            q0, q1 = tl.split(tl.reshape(qn, (BLOCK_H, HALF_DIM, 2)))
            qy = tl.reshape(
                tl.join(q0 * c - q1 * s, q0 * s + q1 * c), (BLOCK_H, HEAD_DIM)
            ).to(tl.bfloat16)
            tl.store(qo_ptr + out_off, qy)
            kn = kn_bf.to(tl.float32)
            k0, k1 = tl.split(tl.reshape(kn, (BLOCK_H, HALF_DIM, 2)))
            ky = tl.reshape(
                tl.join(k0 * c - k1 * s, k0 * s + k1 * c), (BLOCK_H, HEAD_DIM)
            ).to(tl.bfloat16)
            tl.store(ko_ptr + out_off, ky)
        else:
            tl.store(qo_ptr + out_off, qn_bf)
            tl.store(ko_ptr + out_off, kn_bf)


def adaln(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    s, n = x.shape[1], x.shape[2]
    out = torch.empty_like(x)
    block_n = triton.next_power_of_2(n)
    _adaln_kernel[(s,)](x, shift, scale, out, N=n, eps=float(eps), BLOCK_N=block_n, num_warps=4)
    return out


def gated_residual(h: torch.Tensor, u: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not h.is_contiguous():
        h = h.contiguous()
    if not u.is_contiguous():
        u = u.contiguous()
    s, n = h.shape[1], h.shape[2]
    out = torch.empty_like(h)
    block_n = triton.next_power_of_2(n)
    _gated_residual_kernel[(s,)](h, u, gate, out, N=n, BLOCK_N=block_n, num_warps=4)
    return out


def gated_residual_adaln(
    h: torch.Tensor,
    u: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not h.is_contiguous():
        h = h.contiguous()
    if not u.is_contiguous():
        u = u.contiguous()
    s, n = h.shape[1], h.shape[2]
    out_h = torch.empty_like(h)
    out_n = torch.empty_like(h)
    block_n = triton.next_power_of_2(n)
    _gated_residual_adaln_kernel[(s,)](
        h, u, gate, shift, scale, out_h, out_n, N=n, eps=float(eps), BLOCK_N=block_n, num_warps=4
    )
    return out_h, out_n


def linear_gelu_tanh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    m = x.shape[1]
    if m == 0:
        return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)
    if m >= 64 and bias is not None and hasattr(torch, "_addmm_activation"):
        out = torch._addmm_activation(
            bias, x.reshape(-1, x.shape[-1]), weight.t(), use_gelu=True
        )
        return out.reshape(*x.shape[:-1], weight.shape[0])
    return F.gelu(F.linear(x, weight, bias), approximate="tanh")


class _GraphEntry:
    __slots__ = (
        "graph",
        "static_hs",
        "static_ts",
        "static_enc",
        "static_enc_mask",
        "static_mod_dv",
        "static_mod_dt",
        "static_mod_sng",
        "static_mod_out",
        "static_cos",
        "static_sin",
        "static_attn_mask",
        "static_out",
    )

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        static_hs: torch.Tensor,
        static_ts: torch.Tensor,
        static_enc: torch.Tensor,
        static_enc_mask: torch.Tensor,
        static_mod_dv: torch.Tensor,
        static_mod_dt: torch.Tensor,
        static_mod_sng: torch.Tensor,
        static_mod_out: torch.Tensor,
        static_cos: torch.Tensor,
        static_sin: torch.Tensor,
        static_attn_mask: torch.Tensor | None,
        static_out: torch.Tensor,
    ):
        self.graph = graph
        self.static_hs = static_hs
        self.static_ts = static_ts
        self.static_enc = static_enc
        self.static_enc_mask = static_enc_mask
        self.static_mod_dv = static_mod_dv
        self.static_mod_dt = static_mod_dt
        self.static_mod_sng = static_mod_sng
        self.static_mod_out = static_mod_out
        self.static_cos = static_cos
        self.static_sin = static_sin
        self.static_attn_mask = static_attn_mask
        self.static_out = static_out


class FastHunyuanVideoRunner:
    """SM100 fused runner for HunyuanVideo 1.0 (20 dual + 40 single blocks + CUDA Graph)."""

    def __init__(self, module, *, mode_label: str):
        self.module = module
        self.mode_label = mode_label
        self._scheduler_ref = None

        self.use_trim_cudnn = sub_enabled("DIFFLET_HV10_TRIM_CUDNN", True)
        self.use_fused_qk_rope = sub_enabled("DIFFLET_HV10_FUSED_QK_ROPE", True)
        self.use_triton_adaln = sub_enabled("DIFFLET_HV10_TRITON_ADALN", True)
        self.use_double_fused_adaln = sub_enabled("DIFFLET_HV10_DOUBLE_FUSED_ADALN", True)
        self.use_fused_gelu = sub_enabled("DIFFLET_HV10_FUSED_GELU", True)
        self.use_zero_concat_proj_out = sub_enabled("DIFFLET_HV10_ZERO_CONCAT_PROJ_OUT", True)
        self.use_mod_table = sub_enabled("DIFFLET_HV10_MOD_TABLE", True)
        self.use_cudagraph = sub_enabled("DIFFLET_HV10_CUDAGRAPH", True)
        self.max_graphs = 8

        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cudagraph else None
        self._graphs: OrderedDict[tuple, _GraphEntry] = OrderedDict()
        self._rope_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        # Precomputed per-request modulation tables
        self._mod_cache_key = None
        self._ts_to_idx: dict[float, int] = {}
        self._mod_dv_table: torch.Tensor | None = None  # [N_steps, 20, 18432]
        self._mod_dt_table: torch.Tensor | None = None  # [N_steps, 20, 18432]
        self._mod_sng_table: torch.Tensor | None = None  # [N_steps, 40, 9216]
        self._mod_out_table: torch.Tensor | None = None  # [N_steps, 6144]

        self._dual_blocks = list(module.transformer_blocks)
        self._single_blocks = list(module.single_transformer_blocks)
        self._num_dual = len(self._dual_blocks)
        self._num_single = len(self._single_blocks)
        self._heads = int(module.config.num_attention_heads)
        self._head_dim = int(module.config.attention_head_dim)
        self._inner = self._heads * self._head_dim
        self._scale = 1.0 / math.sqrt(self._head_dim)
        self._eps = 1e-6

        # Pack QKV weights and split single-stream proj_out weights once at load time
        self._dual_packed_qkv = []
        self._dual_qk_weights = []
        self._single_packed_qkv = []
        self._single_qk_weights = []
        self._single_proj_out_split = []
        with torch.no_grad():
            for blk in self._dual_blocks:
                a = blk.attn
                wv = torch.cat([a.to_q.weight.data, a.to_k.weight.data, a.to_v.weight.data], dim=0).contiguous()
                bv = (
                    torch.cat([a.to_q.bias.data, a.to_k.bias.data, a.to_v.bias.data], dim=0).contiguous()
                    if a.to_q.bias is not None
                    else None
                )
                wt = torch.cat(
                    [a.add_q_proj.weight.data, a.add_k_proj.weight.data, a.add_v_proj.weight.data],
                    dim=0,
                ).contiguous()
                bt = (
                    torch.cat(
                        [a.add_q_proj.bias.data, a.add_k_proj.bias.data, a.add_v_proj.bias.data],
                        dim=0,
                    ).contiguous()
                    if a.add_q_proj.bias is not None
                    else None
                )
                self._dual_packed_qkv.append((wv, bv, wt, bt))
                self._dual_qk_weights.append(
                    (
                        a.norm_q.weight.data.contiguous(),
                        a.norm_k.weight.data.contiguous(),
                        a.norm_added_q.weight.data.contiguous(),
                        a.norm_added_k.weight.data.contiguous(),
                    )
                )

            for blk in self._single_blocks:
                a = blk.attn
                w = torch.cat([a.to_q.weight.data, a.to_k.weight.data, a.to_v.weight.data], dim=0).contiguous()
                b = (
                    torch.cat([a.to_q.bias.data, a.to_k.bias.data, a.to_v.bias.data], dim=0).contiguous()
                    if a.to_q.bias is not None
                    else None
                )
                self._single_packed_qkv.append((w, b))
                self._single_qk_weights.append(
                    (a.norm_q.weight.data.contiguous(), a.norm_k.weight.data.contiguous())
                )
                po = blk.proj_out
                wa = po.weight.data[:, : self._inner].contiguous()
                wm = po.weight.data[:, self._inner :].contiguous()
                bp = po.bias.data.contiguous() if po.bias is not None else None
                self._single_proj_out_split.append((wa, wm, bp))

        self._logged_hits: set[str] = set()

    def bind_scheduler(self, scheduler) -> None:
        self._scheduler_ref = weakref.ref(scheduler) if scheduler is not None else None

    def _log_once(self, tag: str, msg: str) -> None:
        if tag not in self._logged_hits:
            self._logged_hits.add(tag)
            print(f"[difflet hv10 candidate] runtime_hit {msg}", flush=True)

    @torch.no_grad()
    def _ensure_mod_table(
        self,
        timestep: torch.Tensor,
        pooled_projections: torch.Tensor,
        guidance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mod_dv[20,18432], mod_dt[20,18432], mod_sng[40,9216], mod_out[6144])."""
        if self.use_mod_table and self._scheduler_ref is not None:
            sched = self._scheduler_ref()
            timesteps_all = getattr(sched, "timesteps", None) if sched is not None else None
            if timesteps_all is not None and timesteps_all.numel() > 1:
                ts_val = float(timestep.item())
                # Key by exact pooled tensor data_ptr + shape + guidance + timesteps fingerprint
                ts_cpu = timesteps_all.detach().float().cpu().tolist()
                key = (
                    int(pooled_projections.data_ptr()),
                    float(pooled_projections.reshape(-1)[0].item()),
                    float(pooled_projections.reshape(-1)[-1].item()),
                    float(guidance.item()),
                    len(ts_cpu),
                    ts_cpu[0],
                    ts_cpu[-1],
                )
                if key != self._mod_cache_key:
                    dev = pooled_projections.device
                    dtype = pooled_projections.dtype
                    ts_f32 = timesteps_all.to(device=dev, dtype=torch.float32)
                    n_steps = ts_f32.shape[0]
                    tte = self.module.time_text_embed
                    t_proj = tte.time_proj(ts_f32)
                    t_emb = tte.timestep_embedder(t_proj.to(dtype=dtype))
                    p_emb = tte.text_embedder(pooled_projections)
                    if tte.guidance_embedder is not None:
                        g_emb = tte.guidance_embedder(tte.time_proj(guidance).to(dtype=dtype))
                        temb_all = t_emb + g_emb + p_emb
                    else:
                        temb_all = t_emb + p_emb
                    silu_all = F.silu(temb_all)

                    mod_dv = torch.empty((n_steps, self._num_dual, 6 * self._inner), device=dev, dtype=dtype)
                    mod_dt = torch.empty((n_steps, self._num_dual, 6 * self._inner), device=dev, dtype=dtype)
                    for i, blk in enumerate(self._dual_blocks):
                        mod_dv[:, i, :] = F.linear(silu_all, blk.norm1.linear.weight, blk.norm1.linear.bias)
                        mod_dt[:, i, :] = F.linear(
                            silu_all, blk.norm1_context.linear.weight, blk.norm1_context.linear.bias
                        )
                    mod_sng = torch.empty((n_steps, self._num_single, 3 * self._inner), device=dev, dtype=dtype)
                    for i, blk in enumerate(self._single_blocks):
                        mod_sng[:, i, :] = F.linear(silu_all, blk.norm.linear.weight, blk.norm.linear.bias)
                    no = self.module.norm_out
                    mod_out = F.linear(silu_all, no.linear.weight, no.linear.bias)

                    self._mod_cache_key = key
                    self._ts_to_idx = {float(v): idx for idx, v in enumerate(ts_cpu)}
                    self._mod_dv_table = mod_dv
                    self._mod_dt_table = mod_dt
                    self._mod_sng_table = mod_sng
                    self._mod_out_table = mod_out
                    self._log_once(
                        "mod_table",
                        f"mod_table_precompute=True steps={n_steps} mode={self.mode_label}",
                    )
                idx = self._ts_to_idx.get(ts_val)
                if idx is not None:
                    return (
                        self._mod_dv_table[idx],
                        self._mod_dt_table[idx],
                        self._mod_sng_table[idx],
                        self._mod_out_table[idx],
                    )

        # Fallback: single-step M=1 computation
        temb, _ = self.module.time_text_embed(timestep, pooled_projections, guidance)
        silu_t = F.silu(temb)
        dev, dtype = silu_t.device, silu_t.dtype
        mod_dv = torch.empty((self._num_dual, 6 * self._inner), device=dev, dtype=dtype)
        mod_dt = torch.empty((self._num_dual, 6 * self._inner), device=dev, dtype=dtype)
        for i, blk in enumerate(self._dual_blocks):
            mod_dv[i] = F.linear(silu_t, blk.norm1.linear.weight, blk.norm1.linear.bias)[0]
            mod_dt[i] = F.linear(silu_t, blk.norm1_context.linear.weight, blk.norm1_context.linear.bias)[0]
        mod_sng = torch.empty((self._num_single, 3 * self._inner), device=dev, dtype=dtype)
        for i, blk in enumerate(self._single_blocks):
            mod_sng[i] = F.linear(silu_t, blk.norm.linear.weight, blk.norm.linear.bias)[0]
        no = self.module.norm_out
        mod_out = F.linear(silu_t, no.linear.weight, no.linear.bias)[0]
        return mod_dv, mod_dt, mod_sng, mod_out

    def _get_rope_half(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, nf, h, w = hidden_states.shape
        key = (nf, h, w)
        entry = self._rope_cache.get(key)
        if entry is None:
            cos_full, sin_full = self.module.rope(hidden_states)
            cos_half = cos_full[:, 0::2].to(device=hidden_states.device, dtype=torch.float32).contiguous()
            sin_half = sin_full[:, 1::2].to(device=hidden_states.device, dtype=torch.float32).contiguous()
            if len(self._rope_cache) >= 16:
                self._rope_cache.clear()
            entry = (cos_half, sin_half)
            self._rope_cache[key] = entry
        return entry

    def _do_adaln(self, x, shift, scale):
        if self.use_triton_adaln and HAS_TRITON:
            return adaln(x, shift, scale, self._eps)
        return F.layer_norm(x, (self._inner,), eps=self._eps) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def _do_gated_res(self, h, u, gate):
        if self.use_triton_adaln and HAS_TRITON:
            return gated_residual(h, u, gate)
        return h + u * gate.unsqueeze(1)

    def _do_gated_res_adaln(self, h, u, gate, shift, scale):
        if self.use_triton_adaln and HAS_TRITON:
            if self.use_double_fused_adaln:
                return gated_residual_adaln(h, u, gate, shift, scale, self._eps)
            nh = gated_residual(h, u, gate)
            return nh, adaln(nh, shift, scale, self._eps)
        nh = h + u * gate.unsqueeze(1)
        nn_ = F.layer_norm(nh, (self._inner,), eps=self._eps) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return nh, nn_

    def _do_sdpa(self, q_bhsd, k_bhsd, v_bhsd, attn_mask):
        if attn_mask is None and self.use_trim_cudnn:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(
                    q_bhsd, k_bhsd, v_bhsd, attn_mask=None, dropout_p=0.0, is_causal=False, scale=self._scale
                )
        return F.scaled_dot_product_attention(
            q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self._scale
        )

    def _do_dual_attn(self, idx, blk, norm_h, norm_c, cos_half, sin_half, attn_mask):
        s_v = norm_h.shape[1]
        s_t = norm_c.shape[1]
        s_tot = s_v + s_t
        if self.use_fused_qk_rope and HAS_TRITON:
            wv, bv, wt, bt = self._dual_packed_qkv[idx]
            qkv_v = F.linear(norm_h, wv, bv)
            qkv_t = F.linear(norm_c, wt, bt)
            w_qv, w_kv, w_qt, w_kt = self._dual_qk_weights[idx]
            qo = torch.empty((1, self._heads, s_tot, self._head_dim), device=norm_h.device, dtype=norm_h.dtype)
            ko = torch.empty_like(qo)
            vo = torch.empty_like(qo)
            block_h = 8
            _dual_qk_norm_rope_bhsd_kernel[(s_tot, self._heads // block_h)](
                qkv_v,
                qkv_t,
                w_qv,
                w_kv,
                w_qt,
                w_kt,
                cos_half,
                sin_half,
                qo,
                ko,
                vo,
                s_v,
                s_tot,
                self._heads,
                self._head_dim,
                self._head_dim // 2,
                block_h,
                self._eps,
                num_warps=4,
            )
        else:
            a = blk.attn
            qv = a.norm_q(a.to_q(norm_h).view(1, s_v, self._heads, self._head_dim))
            kv = a.norm_k(a.to_k(norm_h).view(1, s_v, self._heads, self._head_dim))
            vv = a.to_v(norm_h).view(1, s_v, self._heads, self._head_dim)
            qt = a.norm_added_q(a.add_q_proj(norm_c).view(1, s_t, self._heads, self._head_dim))
            kt = a.norm_added_k(a.add_k_proj(norm_c).view(1, s_t, self._heads, self._head_dim))
            vt = a.add_v_proj(norm_c).view(1, s_t, self._heads, self._head_dim)
            c = cos_half.unsqueeze(0).unsqueeze(2)
            s = sin_half.unsqueeze(0).unsqueeze(2)
            q1, q2 = qv.unflatten(-1, (-1, 2)).unbind(-1)
            qv_r = torch.empty_like(qv)
            qv_r[..., 0::2] = (q1 * c - q2 * s).to(qv.dtype)
            qv_r[..., 1::2] = (q1 * s + q2 * c).to(qv.dtype)
            k1, k2 = kv.unflatten(-1, (-1, 2)).unbind(-1)
            kv_r = torch.empty_like(kv)
            kv_r[..., 0::2] = (k1 * c - k2 * s).to(kv.dtype)
            kv_r[..., 1::2] = (k1 * s + k2 * c).to(kv.dtype)
            qo = torch.cat([qv_r, qt], dim=1).permute(0, 2, 1, 3).contiguous()
            ko = torch.cat([kv_r, kt], dim=1).permute(0, 2, 1, 3).contiguous()
            vo = torch.cat([vv, vt], dim=1).permute(0, 2, 1, 3).contiguous()

        out = self._do_sdpa(qo, ko, vo, attn_mask)
        out = out.transpose(1, 2).reshape(1, s_tot, self._inner)
        a = blk.attn
        v_out = F.linear(out[:, :s_v, :], a.to_out[0].weight, a.to_out[0].bias)
        t_out = F.linear(out[:, s_v:, :], a.to_add_out.weight, a.to_add_out.bias)
        return v_out, t_out

    def _do_single_attn(self, idx, blk, norm_x, s_v, cos_half, sin_half, attn_mask):
        s_tot = norm_x.shape[1]
        if self.use_fused_qk_rope and HAS_TRITON:
            w, b = self._single_packed_qkv[idx]
            qkv = F.linear(norm_x, w, b)
            wq, wk = self._single_qk_weights[idx]
            qo = torch.empty((1, self._heads, s_tot, self._head_dim), device=norm_x.device, dtype=norm_x.dtype)
            ko = torch.empty_like(qo)
            vo = torch.empty_like(qo)
            block_h = 8
            _single_qk_norm_rope_bhsd_kernel[(s_tot, self._heads // block_h)](
                qkv,
                wq,
                wk,
                cos_half,
                sin_half,
                qo,
                ko,
                vo,
                s_v,
                s_tot,
                self._heads,
                self._head_dim,
                self._head_dim // 2,
                block_h,
                self._eps,
                num_warps=4,
            )
        else:
            a = blk.attn
            q = a.norm_q(a.to_q(norm_x).view(1, s_tot, self._heads, self._head_dim))
            k = a.norm_k(a.to_k(norm_x).view(1, s_tot, self._heads, self._head_dim))
            v = a.to_v(norm_x).view(1, s_tot, self._heads, self._head_dim)
            qv, qt = q[:, :s_v], q[:, s_v:]
            kv, kt = k[:, :s_v], k[:, s_v:]
            c = cos_half.unsqueeze(0).unsqueeze(2)
            s = sin_half.unsqueeze(0).unsqueeze(2)
            q1, q2 = qv.unflatten(-1, (-1, 2)).unbind(-1)
            qv_r = torch.empty_like(qv)
            qv_r[..., 0::2] = (q1 * c - q2 * s).to(qv.dtype)
            qv_r[..., 1::2] = (q1 * s + q2 * c).to(qv.dtype)
            k1, k2 = kv.unflatten(-1, (-1, 2)).unbind(-1)
            kv_r = torch.empty_like(kv)
            kv_r[..., 0::2] = (k1 * c - k2 * s).to(kv.dtype)
            kv_r[..., 1::2] = (k1 * s + k2 * c).to(kv.dtype)
            qo = torch.cat([qv_r, qt], dim=1).permute(0, 2, 1, 3).contiguous()
            ko = torch.cat([kv_r, kt], dim=1).permute(0, 2, 1, 3).contiguous()
            vo = v.permute(0, 2, 1, 3).contiguous()

        out = self._do_sdpa(qo, ko, vo, attn_mask)
        return out.transpose(1, 2).reshape(1, s_tot, self._inner)

    def _do_dual_mlp(self, ff, x):
        proj0 = ff.net[0].proj
        if self.use_fused_gelu:
            h = linear_gelu_tanh(x, proj0.weight, proj0.bias)
        else:
            h = F.gelu(F.linear(x, proj0.weight, proj0.bias), approximate="tanh")
        proj2 = ff.net[2]
        return F.linear(h, proj2.weight, proj2.bias)

    def _run_body(
        self,
        hs_in: torch.Tensor,
        ts_in: torch.Tensor,
        enc_in: torch.Tensor,
        enc_mask_in: torch.Tensor,
        mod_dv: torch.Tensor,
        mod_dt: torch.Tensor,
        mod_sng: torch.Tensor,
        mod_out: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        attn_mask: torch.Tensor | None,
        valid_txt: int,
    ) -> torch.Tensor:
        m = self.module
        batch_size, _, num_frames, height, width = hs_in.shape
        p, p_t = m.config.patch_size, m.config.patch_size_t
        pf, ph, pw = num_frames // p_t, height // p, width // p

        h = m.x_embedder(hs_in).contiguous()
        c = m.context_embedder(enc_in, ts_in, enc_mask_in)
        if self.use_trim_cudnn:
            c = c[:, :valid_txt, :].contiguous()
        else:
            c = c.contiguous()
        s_v = h.shape[1]

        # Dual-stream blocks 0..19
        s1, sc1, g1, s2, sc2, g2 = mod_dv[0:1].chunk(6, dim=1)
        cs1, csc1, cg1, cs2, csc2, cg2 = mod_dt[0:1].chunk(6, dim=1)
        norm_h = self._do_adaln(h, s1, sc1)
        norm_c = self._do_adaln(c, cs1, csc1)

        for i in range(self._num_dual):
            blk = self._dual_blocks[i]
            v_attn, t_attn = self._do_dual_attn(i, blk, norm_h, norm_c, cos_half, sin_half, attn_mask)
            h, norm_h = self._do_gated_res_adaln(h, v_attn, g1, s2, sc2)
            c, norm_c = self._do_gated_res_adaln(c, t_attn, cg1, cs2, csc2)

            mlp_h = self._do_dual_mlp(blk.ff, norm_h)
            mlp_c = self._do_dual_mlp(blk.ff_context, norm_c)

            if i + 1 < self._num_dual:
                prev_g2, prev_cg2 = g2, cg2
                s1, sc1, g1, s2, sc2, g2 = mod_dv[i + 1 : i + 2].chunk(6, dim=1)
                cs1, csc1, cg1, cs2, csc2, cg2 = mod_dt[i + 1 : i + 2].chunk(6, dim=1)
                h, norm_h = self._do_gated_res_adaln(h, mlp_h, prev_g2, s1, sc1)
                c, norm_c = self._do_gated_res_adaln(c, mlp_c, prev_cg2, cs1, csc1)
            else:
                h = self._do_gated_res(h, mlp_h, g2)
                c = self._do_gated_res(c, mlp_c, cg2)

        # Single-stream blocks 0..39 on continuous [vid | txt]
        x = torch.cat([h, c], dim=1)
        ss, ssc, sg = mod_sng[0:1].chunk(3, dim=1)
        norm_x = self._do_adaln(x, ss, ssc)

        for i in range(self._num_single):
            blk = self._single_blocks[i]
            if self.use_fused_gelu:
                mlp_x = linear_gelu_tanh(norm_x, blk.proj_mlp.weight, blk.proj_mlp.bias)
            else:
                mlp_x = F.gelu(F.linear(norm_x, blk.proj_mlp.weight, blk.proj_mlp.bias), approximate="tanh")

            attn_x = self._do_single_attn(i, blk, norm_x, s_v, cos_half, sin_half, attn_mask)

            if self.use_zero_concat_proj_out:
                wa, wm, bp = self._single_proj_out_split[i]
                s_tot = norm_x.shape[1]
                if bp is not None:
                    proj = torch.addmm(bp, attn_x.reshape(-1, self._inner), wa.t())
                else:
                    proj = torch.mm(attn_x.reshape(-1, self._inner), wa.t())
                proj.addmm_(mlp_x.reshape(-1, mlp_x.shape[-1]), wm.t(), beta=1.0, alpha=1.0)
                proj = proj.view(1, s_tot, self._inner)
            else:
                proj = blk.proj_out(torch.cat([attn_x, mlp_x], dim=-1))

            if i + 1 < self._num_single:
                prev_sg = sg
                ss, ssc, sg = mod_sng[i + 1 : i + 2].chunk(3, dim=1)
                x, norm_x = self._do_gated_res_adaln(x, proj, prev_sg, ss, ssc)
            else:
                # Last block: only video tokens survive into norm_out / proj_out
                h_vid = self._do_gated_res(x[:, :s_v, :].contiguous(), proj[:, :s_v, :].contiguous(), sg)

        # Output head: AdaLayerNormContinuous uses (scale, shift) order!
        out_scale, out_shift = mod_out.unsqueeze(0).chunk(2, dim=1)
        h_vid = self._do_adaln(h_vid, out_shift, out_scale)
        h_vid = m.proj_out(h_vid)

        h_vid = h_vid.reshape(batch_size, pf, ph, pw, -1, p_t, p, p)
        h_vid = h_vid.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return h_vid.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def _run_body_graphed(
        self,
        shape_key: tuple,
        hs_in: torch.Tensor,
        ts_in: torch.Tensor,
        enc_in: torch.Tensor,
        enc_mask_in: torch.Tensor,
        mod_dv: torch.Tensor,
        mod_dt: torch.Tensor,
        mod_sng: torch.Tensor,
        mod_out: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        attn_mask: torch.Tensor | None,
        valid_txt: int,
    ) -> torch.Tensor:
        entry = self._graphs.get(shape_key)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                torch.cuda.current_stream(hs_in.device).synchronize()
                self._graphs.popitem(last=False)
            static_hs = hs_in.clone()
            static_ts = ts_in.clone()
            static_enc = enc_in.clone()
            static_enc_mask = enc_mask_in.clone()
            static_mod_dv = mod_dv.clone()
            static_mod_dt = mod_dt.clone()
            static_mod_sng = mod_sng.clone()
            static_mod_out = mod_out.clone()
            static_cos = cos_half.clone()
            static_sin = sin_half.clone()
            static_attn_mask = attn_mask.clone() if attn_mask is not None else None

            s = torch.cuda.Stream(device=hs_in.device)
            s.wait_stream(torch.cuda.current_stream(hs_in.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._run_body(
                        static_hs,
                        static_ts,
                        static_enc,
                        static_enc_mask,
                        static_mod_dv,
                        static_mod_dt,
                        static_mod_sng,
                        static_mod_out,
                        static_cos,
                        static_sin,
                        static_attn_mask,
                        valid_txt,
                    )
            torch.cuda.current_stream(hs_in.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                static_out = self._run_body(
                    static_hs,
                    static_ts,
                    static_enc,
                    static_enc_mask,
                    static_mod_dv,
                    static_mod_dt,
                    static_mod_sng,
                    static_mod_out,
                    static_cos,
                    static_sin,
                    static_attn_mask,
                    valid_txt,
                )
            g.replay()
            entry = _GraphEntry(
                g,
                static_hs,
                static_ts,
                static_enc,
                static_enc_mask,
                static_mod_dv,
                static_mod_dt,
                static_mod_sng,
                static_mod_out,
                static_cos,
                static_sin,
                static_attn_mask,
                static_out,
            )
            self._graphs[shape_key] = entry
            self._log_once(
                "cudagraph",
                f"cudagraph_replay=True mode={self.mode_label} key={shape_key[:6]}",
            )
        else:
            self._graphs.move_to_end(shape_key)
            entry.static_hs.copy_(hs_in)
            entry.static_ts.copy_(ts_in)
            entry.static_enc.copy_(enc_in)
            entry.static_enc_mask.copy_(enc_mask_in)
            entry.static_mod_dv.copy_(mod_dv)
            entry.static_mod_dt.copy_(mod_dt)
            entry.static_mod_sng.copy_(mod_sng)
            entry.static_mod_out.copy_(mod_out)
            if entry.static_attn_mask is not None and attn_mask is not None:
                entry.static_attn_mask.copy_(attn_mask)
            entry.graph.replay()
        return entry.static_out.clone()

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        pooled_projections: torch.Tensor,
        guidance: torch.Tensor | None = None,
        attention_kwargs: dict | None = None,
        return_dict: bool = True,
    ):
        m = self.module
        if (
            hidden_states.shape[0] != 1
            or m.cp_degree != 1
            or m.sp_enabled
            or guidance is None
            or hidden_states.dtype != torch.bfloat16
        ):
            return m._orig_forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask,
                pooled_projections,
                guidance=guidance,
                attention_kwargs=attention_kwargs,
                return_dict=return_dict,
            )

        valid_txt = int(encoder_attention_mask[0].sum().item())
        # Verify prefix contiguity when trimming padded text tokens
        if self.use_trim_cudnn:
            if valid_txt <= 0 or not bool(encoder_attention_mask[0, :valid_txt].all().item()):
                return m._orig_forward(
                    hidden_states,
                    timestep,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    pooled_projections,
                    guidance=guidance,
                    attention_kwargs=attention_kwargs,
                    return_dict=return_dict,
                )
            attn_mask = None
            self._log_once(
                "trim_cudnn",
                f"trim_cudnn_attention=True valid_txt={valid_txt}/{encoder_hidden_states.shape[1]}",
            )
        else:
            p, p_t = m.config.patch_size, m.config.patch_size_t
            _, _, nf, hh, ww = hidden_states.shape
            s_v = (nf // p_t) * (hh // p) * (ww // p)
            s_t = encoder_hidden_states.shape[1]
            s_tot = s_v + s_t
            keep = torch.ones((1, s_tot), device=hidden_states.device, dtype=torch.bool)
            if valid_txt < s_t:
                keep[:, s_v + valid_txt :] = False
            attn_mask = torch.zeros((1, 1, 1, s_tot), device=hidden_states.device, dtype=hidden_states.dtype)
            attn_mask.masked_fill_(~keep.unsqueeze(1).unsqueeze(1), float("-inf"))

        if self.use_fused_qk_rope:
            self._log_once("fused_qk", f"fused_qk_norm_rope_bhsd=True mode={self.mode_label}")
        if self.use_triton_adaln:
            self._log_once(
                "triton_adaln",
                f"triton_adaln=True double_fused={self.use_double_fused_adaln}",
            )
        if self.use_fused_gelu:
            self._log_once("fused_gelu", "cublaslt_fused_gelu_tanh=True")
        if self.use_zero_concat_proj_out:
            self._log_once("zero_concat", "single_zero_concat_proj_out=True")

        cos_half, sin_half = self._get_rope_half(hidden_states)
        mod_dv, mod_dt, mod_sng, mod_out = self._ensure_mod_table(
            timestep, pooled_projections, guidance
        )

        if self.use_cudagraph:
            _, _, nf, hh, ww = hidden_states.shape
            shape_key = (
                nf,
                hh,
                ww,
                encoder_hidden_states.shape[1],
                valid_txt if self.use_trim_cudnn else -1,
                self.use_trim_cudnn,
                hidden_states.dtype,
            )
            out = self._run_body_graphed(
                shape_key,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask,
                mod_dv,
                mod_dt,
                mod_sng,
                mod_out,
                cos_half,
                sin_half,
                attn_mask,
                valid_txt,
            )
        else:
            out = self._run_body(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask,
                mod_dv,
                mod_dt,
                mod_sng,
                mod_out,
                cos_half,
                sin_half,
                attn_mask,
                valid_txt,
            )

        if not return_dict:
            return (out,)
        return Transformer2DModelOutput(sample=out)


def install_hv10_fast_runner(module, *, mode_label: str) -> FastHunyuanVideoRunner | None:
    if not opt_enabled():
        return None
    if getattr(module, "_hv10_fast_runner", None) is not None:
        return module._hv10_fast_runner
    runner = FastHunyuanVideoRunner(module, mode_label=mode_label)
    module._orig_forward = module.forward
    module._hv10_fast_runner = runner
    module.forward = runner.forward
    return runner
