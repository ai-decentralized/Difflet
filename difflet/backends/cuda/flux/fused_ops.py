"""SM100 (B200) fused Triton kernels, AdaLN table precompute, and full-DiT CUDA Graph
runner for FLUX.1-dev (19 dual-stream + 38 single-stream blocks, dim=3072, 24 heads x 128).

Master kill-switch:
- ``DIFFLET_FLUX_OPT=1`` (default): enable all accepted candidate optimizations.
- ``DIFFLET_FLUX_OPT=0``: disable every candidate optimization and execute exact
  unmodified Baseline 2 behavior.

Individual sub-switches (active only when ``DIFFLET_FLUX_OPT=1``) for LOO ablation:
- ``DIFFLET_FLUX_FUSED_QK_ROPE`` (default 1): packed QKV + fused Triton RMSNorm +
  interleaved RoPE + V gather writing contiguous ``[1, H, S, D]`` (BHSD).
- ``DIFFLET_FLUX_TRITON_ADALN`` (default 1): fused Triton AdaLN / gated residual
  across all 57 blocks and ``norm_out``.
- ``DIFFLET_FLUX_DOUBLE_FUSED_ADALN`` (default 0 after LOO prune): gated residual +
  next AdaLN in one kernel. Disabling it cost only +8.1 ms and raised PSNR vs
  Baseline 2 Eager from 41.91 dB to 43.02 dB.
- ``DIFFLET_FLUX_FUSED_GELU`` (default 1): cuBLASLt fused Linear + GELU(tanh)
  epilogue on MLP up-projections.
- ``DIFFLET_FLUX_MOD_TABLE`` (default 1): precompute ``time_text_embed`` and every
  AdaLN modulation linear once per request at ``M=num_steps``.
- ``DIFFLET_FLUX_CUDAGRAPH`` (default 1): full-DiT CUDA Graph replay.
"""

from __future__ import annotations

import math
import os
import types
import weakref
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


def opt_enabled() -> bool:
    return os.environ.get("DIFFLET_FLUX_OPT", "1").strip().lower() not in {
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
        qkv_img_ptr,
        qkv_txt_ptr,
        w_qi_ptr,
        w_ki_ptr,
        w_qt_ptr,
        w_kt_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        vo_ptr,
        s_txt,
        s_tot,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        eps,
    ):
        """Dual-stream packed QKV -> RMSNorm + interleaved RoPE, joint order [txt || img]."""
        tok = tl.program_id(0)
        hb = tl.program_id(1)
        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        d_offs = tl.arange(0, HEAD_DIM)
        hd_offs = tl.arange(0, HALF_DIM)
        inner = H * HEAD_DIM
        out_off = h_offs[:, None] * (s_tot * HEAD_DIM) + tok * HEAD_DIM + d_offs[None, :]
        c = tl.load(cos_ptr + tok * HEAD_DIM + d_offs).to(tl.float32)[None, :]
        s = tl.load(sin_ptr + tok * HEAD_DIM + d_offs).to(tl.float32)[None, :]

        if tok < s_txt:
            base = tok * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
            q_raw = tl.load(qkv_txt_ptr + base).to(tl.float32)
            k_raw = tl.load(qkv_txt_ptr + base + inner).to(tl.float32)
            v_raw = tl.load(qkv_txt_ptr + base + 2 * inner)
            wq = tl.load(w_qt_ptr + d_offs).to(tl.float32)
            wk = tl.load(w_kt_ptr + d_offs).to(tl.float32)
        else:
            img_tok = tok - s_txt
            base = img_tok * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
            q_raw = tl.load(qkv_img_ptr + base).to(tl.float32)
            k_raw = tl.load(qkv_img_ptr + base + inner).to(tl.float32)
            v_raw = tl.load(qkv_img_ptr + base + 2 * inner)
            wq = tl.load(w_qi_ptr + d_offs).to(tl.float32)
            wk = tl.load(w_ki_ptr + d_offs).to(tl.float32)

        tl.store(vo_ptr + out_off, v_raw)

        q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM + eps)
        qn = ((q_raw * q_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wq[None, :]).to(
            tl.bfloat16
        ).to(tl.float32)
        q0, q1 = tl.split(tl.reshape(qn, (BLOCK_H, HALF_DIM, 2)))
        c0, c1 = tl.split(tl.reshape(c, (1, HALF_DIM, 2)))
        s0, s1 = tl.split(tl.reshape(s, (1, HALF_DIM, 2)))
        qy = tl.reshape(tl.join(q0 * c0 - q1 * s0, q0 * s1 + q1 * c1), (BLOCK_H, HEAD_DIM)).to(
            tl.bfloat16
        )
        tl.store(qo_ptr + out_off, qy)

        k_rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM + eps)
        kn = ((k_raw * k_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wk[None, :]).to(
            tl.bfloat16
        ).to(tl.float32)
        k0, k1 = tl.split(tl.reshape(kn, (BLOCK_H, HALF_DIM, 2)))
        ky = tl.reshape(tl.join(k0 * c0 - k1 * s0, k0 * s1 + k1 * c1), (BLOCK_H, HEAD_DIM)).to(
            tl.bfloat16
        )
        tl.store(ko_ptr + out_off, ky)

    @triton.jit
    def _single_qk_norm_rope_bhsd_kernel(
        qkv_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        vo_ptr,
        s_tot,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        eps,
    ):
        tok = tl.program_id(0)
        hb = tl.program_id(1)
        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        d_offs = tl.arange(0, HEAD_DIM)
        inner = H * HEAD_DIM
        out_off = h_offs[:, None] * (s_tot * HEAD_DIM) + tok * HEAD_DIM + d_offs[None, :]
        base = tok * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
        q_raw = tl.load(qkv_ptr + base).to(tl.float32)
        k_raw = tl.load(qkv_ptr + base + inner).to(tl.float32)
        v_raw = tl.load(qkv_ptr + base + 2 * inner)
        wq = tl.load(wq_ptr + d_offs).to(tl.float32)
        wk = tl.load(wk_ptr + d_offs).to(tl.float32)
        c = tl.load(cos_ptr + tok * HEAD_DIM + d_offs).to(tl.float32)[None, :]
        s = tl.load(sin_ptr + tok * HEAD_DIM + d_offs).to(tl.float32)[None, :]
        tl.store(vo_ptr + out_off, v_raw)

        q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM + eps)
        qn = ((q_raw * q_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wq[None, :]).to(
            tl.bfloat16
        ).to(tl.float32)
        q0, q1 = tl.split(tl.reshape(qn, (BLOCK_H, HEAD_DIM // 2, 2)))
        c0, c1 = tl.split(tl.reshape(c, (1, HEAD_DIM // 2, 2)))
        s0, s1 = tl.split(tl.reshape(s, (1, HEAD_DIM // 2, 2)))
        qy = tl.reshape(tl.join(q0 * c0 - q1 * s0, q0 * s1 + q1 * c1), (BLOCK_H, HEAD_DIM)).to(
            tl.bfloat16
        )
        tl.store(qo_ptr + out_off, qy)

        k_rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM + eps)
        kn = ((k_raw * k_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wk[None, :]).to(
            tl.bfloat16
        ).to(tl.float32)
        k0, k1 = tl.split(tl.reshape(kn, (BLOCK_H, HEAD_DIM // 2, 2)))
        ky = tl.reshape(tl.join(k0 * c0 - k1 * s0, k0 * s1 + k1 * c1), (BLOCK_H, HEAD_DIM)).to(
            tl.bfloat16
        )
        tl.store(ko_ptr + out_off, ky)


def adaln(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    s, n = x.shape[1], x.shape[2]
    out = torch.empty_like(x)
    block_n = triton.next_power_of_2(n)
    _adaln_kernel[(s,)](x, shift, scale, out, N=n, eps=float(eps), BLOCK_N=block_n, num_warps=8)
    return out


def gated_residual(h: torch.Tensor, u: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    s, n = h.shape[1], h.shape[2]
    out = torch.empty_like(h)
    block_n = triton.next_power_of_2(n)
    _gated_residual_kernel[(s,)](h, u, gate, out, N=n, BLOCK_N=block_n, num_warps=8)
    return out


def gated_residual_adaln(
    h: torch.Tensor,
    u: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    s, n = h.shape[1], h.shape[2]
    out_h = torch.empty_like(h)
    out_n = torch.empty_like(h)
    block_n = triton.next_power_of_2(n)
    _gated_residual_adaln_kernel[(s,)](
        h, u, gate, shift, scale, out_h, out_n, N=n, eps=float(eps), BLOCK_N=block_n, num_warps=8
    )
    return out_h, out_n


def linear_gelu_tanh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    m = x.shape[1]
    if m >= 64 and bias is not None and hasattr(torch, "_addmm_activation"):
        out = torch._addmm_activation(bias, x.reshape(-1, x.shape[-1]), weight.t(), use_gelu=True)
        return out.reshape(*x.shape[:-1], weight.shape[0])
    return F.gelu(F.linear(x, weight, bias), approximate="tanh")


def _as_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def _apply_flux_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)
    return (x.float() * cos + x_rotated.float() * sin).to(x.dtype)


class _GraphEntry:
    __slots__ = (
        "graph",
        "static_h",
        "static_c",
        "static_mod_dv",
        "static_mod_dt",
        "static_mod_sng",
        "static_mod_out",
        "static_cos",
        "static_sin",
        "static_out",
    )

    def __init__(self, graph, static_h, static_c, static_mod_dv, static_mod_dt, static_mod_sng, static_mod_out, static_cos, static_sin, static_out):
        self.graph = graph
        self.static_h = static_h
        self.static_c = static_c
        self.static_mod_dv = static_mod_dv
        self.static_mod_dt = static_mod_dt
        self.static_mod_sng = static_mod_sng
        self.static_mod_out = static_mod_out
        self.static_cos = static_cos
        self.static_sin = static_sin
        self.static_out = static_out


class FastFluxRunner:
    """Fused 19+38 block + output-head runner with AdaLN table precompute and CUDA Graph replay."""

    def __init__(self, module, *, mode_label: str):
        self.module = module
        self.mode_label = mode_label
        self._scheduler_ref = None

        self.use_fused_qk_rope = sub_enabled("DIFFLET_FLUX_FUSED_QK_ROPE", True)
        self.use_triton_adaln = sub_enabled("DIFFLET_FLUX_TRITON_ADALN", True)
        self.use_double_fused_adaln = sub_enabled("DIFFLET_FLUX_DOUBLE_FUSED_ADALN", False)
        self.use_fused_gelu = sub_enabled("DIFFLET_FLUX_FUSED_GELU", True)
        self.use_mod_table = sub_enabled("DIFFLET_FLUX_MOD_TABLE", True)
        self.use_cudagraph = sub_enabled("DIFFLET_FLUX_CUDAGRAPH", True)
        self.max_graphs = 4

        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cudagraph else None
        self._graphs: OrderedDict[tuple, _GraphEntry] = OrderedDict()

        self._mod_cache_key = None
        self._ts_to_idx: dict[float, int] = {}
        self._mod_dv_table = None
        self._mod_dt_table = None
        self._mod_sng_table = None
        self._mod_out_table = None

        self._dual_blocks = list(module.transformer_blocks)
        self._single_blocks = list(module.single_transformer_blocks)
        self._num_dual = len(self._dual_blocks)
        self._num_single = len(self._single_blocks)
        self._heads = int(module.config.num_attention_heads)
        self._head_dim = int(module.config.attention_head_dim)
        self._inner = self._heads * self._head_dim
        self._scale = 1.0 / math.sqrt(self._head_dim)
        self._eps = 1e-6
        self._qk_eps = float(self._dual_blocks[0].attn.norm_q.eps)

        self._dual_packed_qkv = []
        self._dual_qk_weights = []
        self._single_packed_qkv = []
        self._single_qk_weights = []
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

        self._logged_hits: set[str] = set()

    def bind_scheduler(self, scheduler) -> None:
        self._scheduler_ref = weakref.ref(scheduler) if scheduler is not None else None

    def _log_once(self, tag: str, msg: str) -> None:
        if tag not in self._logged_hits:
            self._logged_hits.add(tag)
            print(f"[difflet flux candidate] runtime_hit {msg}", flush=True)

    @torch.no_grad()
    def _ensure_mod_table(
        self,
        timestep: torch.Tensor,
        pooled_projections: torch.Tensor,
        guidance: torch.Tensor,
    ):
        ts_scaled = timestep.to(dtype=pooled_projections.dtype) * 1000
        g_scaled = guidance.to(dtype=pooled_projections.dtype) * 1000 if guidance is not None and guidance.numel() else guidance

        if self.use_mod_table and self._scheduler_ref is not None:
            sched = self._scheduler_ref()
            timesteps_all = getattr(sched, "timesteps", None) if sched is not None else None
            if timesteps_all is not None and timesteps_all.numel() > 1:
                ts_val = float(timestep.reshape(-1)[0].item())
                # Match FluxPipeline + Difflet modeling: scheduler t -> bf16, /1000 into the
                # DiT, then modeling multiplies by 1000 in the DiT dtype.
                dtype = pooled_projections.dtype
                dit_ts = timesteps_all.to(device=pooled_projections.device, dtype=dtype) / 1000
                ts_cpu = [float(v) for v in dit_ts.detach().float().cpu().tolist()]
                key = (
                    int(pooled_projections.data_ptr()),
                    float(pooled_projections.reshape(-1)[0].item()),
                    float(pooled_projections.reshape(-1)[-1].item()),
                    float(guidance.reshape(-1)[0].item()) if guidance is not None and guidance.numel() else 0.0,
                    len(ts_cpu),
                    ts_cpu[0],
                    ts_cpu[-1],
                )
                if key != self._mod_cache_key:
                    dev = pooled_projections.device
                    n_steps = int(dit_ts.shape[0])
                    tte = self.module.time_text_embed
                    pooled_b = pooled_projections.expand(n_steps, -1).contiguous()
                    if getattr(tte, "guidance_embedder", None) is not None:
                        g_b = guidance.reshape(-1)[:1].to(device=dev, dtype=dtype).expand(n_steps)
                        temb_all = tte(dit_ts * 1000, g_b * 1000, pooled_b)
                    else:
                        temb_all = tte(dit_ts * 1000, pooled_b)
                    silu_all = F.silu(temb_all)

                    mod_dv = torch.empty((n_steps, self._num_dual, 6 * self._inner), device=dev, dtype=dtype)
                    mod_dt = torch.empty((n_steps, self._num_dual, 6 * self._inner), device=dev, dtype=dtype)
                    for i, blk in enumerate(self._dual_blocks):
                        mod_dv[:, i, :] = _as_tensor(blk.norm1.linear(blk.norm1.silu(temb_all)))
                        mod_dt[:, i, :] = _as_tensor(
                            blk.norm1_context.linear(blk.norm1_context.silu(temb_all))
                        )
                    mod_sng = torch.empty((n_steps, self._num_single, 3 * self._inner), device=dev, dtype=dtype)
                    for i, blk in enumerate(self._single_blocks):
                        mod_sng[:, i, :] = _as_tensor(blk.norm.linear(blk.norm.silu(temb_all)))
                    no = self.module.norm_out
                    mod_out = _as_tensor(no.linear(no.silu(temb_all)))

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
                if idx is None:
                    # timestep tensors can be bf16; match the closest recorded step.
                    idx = min(self._ts_to_idx.items(), key=lambda kv: abs(kv[0] - ts_val))[1]
                return (
                    self._mod_dv_table[idx],
                    self._mod_dt_table[idx],
                    self._mod_sng_table[idx],
                    self._mod_out_table[idx],
                )

        temb = (
            self.module.time_text_embed(ts_scaled, pooled_projections)
            if g_scaled is None or (isinstance(g_scaled, torch.Tensor) and g_scaled.numel() == 0)
            else self.module.time_text_embed(ts_scaled, g_scaled, pooled_projections)
        )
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

    def _do_sdpa(self, q_bhsd, k_bhsd, v_bhsd):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(
                q_bhsd, k_bhsd, v_bhsd, attn_mask=None, dropout_p=0.0, is_causal=False, scale=self._scale
            )

    def _do_dual_attn(self, idx, blk, norm_h, norm_c, cos, sin):
        s_img = norm_h.shape[1]
        s_txt = norm_c.shape[1]
        s_tot = s_txt + s_img
        if self.use_fused_qk_rope and HAS_TRITON:
            wv, bv, wt, bt = self._dual_packed_qkv[idx]
            qkv_img = F.linear(norm_h, wv, bv)
            qkv_txt = F.linear(norm_c, wt, bt)
            w_qi, w_ki, w_qt, w_kt = self._dual_qk_weights[idx]
            qo = torch.empty((1, self._heads, s_tot, self._head_dim), device=norm_h.device, dtype=norm_h.dtype)
            ko = torch.empty_like(qo)
            vo = torch.empty_like(qo)
            block_h = 8
            _dual_qk_norm_rope_bhsd_kernel[(s_tot, self._heads // block_h)](
                qkv_img,
                qkv_txt,
                w_qi,
                w_ki,
                w_qt,
                w_kt,
                cos,
                sin,
                qo,
                ko,
                vo,
                s_txt,
                s_tot,
                self._heads,
                self._head_dim,
                self._head_dim // 2,
                block_h,
                self._qk_eps,
                num_warps=4,
            )
        else:
            a = blk.attn
            qi = a.norm_q(a.to_q(norm_h).view(1, s_img, self._heads, self._head_dim))
            ki = a.norm_k(a.to_k(norm_h).view(1, s_img, self._heads, self._head_dim))
            vi = a.to_v(norm_h).view(1, s_img, self._heads, self._head_dim)
            qt = a.norm_added_q(a.add_q_proj(norm_c).view(1, s_txt, self._heads, self._head_dim))
            kt = a.norm_added_k(a.add_k_proj(norm_c).view(1, s_txt, self._heads, self._head_dim))
            vt = a.add_v_proj(norm_c).view(1, s_txt, self._heads, self._head_dim)
            cos_b = cos[None, None]
            sin_b = sin[None, None]
            q = _apply_flux_rope(torch.cat([qt, qi], dim=1).permute(0, 2, 1, 3), cos_b, sin_b)
            k = _apply_flux_rope(torch.cat([kt, ki], dim=1).permute(0, 2, 1, 3), cos_b, sin_b)
            v = torch.cat([vt, vi], dim=1).permute(0, 2, 1, 3).contiguous()
            qo, ko, vo = q, k, v

        out = self._do_sdpa(qo, ko, vo)
        out = out.transpose(1, 2).reshape(1, s_tot, self._inner)
        a = blk.attn
        t_out = _as_tensor(a.to_add_out(out[:, :s_txt, :]))
        v_out = _as_tensor(a.to_out[0](out[:, s_txt:, :]))
        return v_out, t_out

    def _do_single_attn(self, idx, blk, norm_x, cos, sin):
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
                cos,
                sin,
                qo,
                ko,
                vo,
                s_tot,
                self._heads,
                self._head_dim,
                self._head_dim // 2,
                block_h,
                self._qk_eps,
                num_warps=4,
            )
        else:
            a = blk.attn
            q = a.norm_q(a.to_q(norm_x).view(1, s_tot, self._heads, self._head_dim)).permute(0, 2, 1, 3)
            k = a.norm_k(a.to_k(norm_x).view(1, s_tot, self._heads, self._head_dim)).permute(0, 2, 1, 3)
            v = a.to_v(norm_x).view(1, s_tot, self._heads, self._head_dim).permute(0, 2, 1, 3).contiguous()
            qo = _apply_flux_rope(q, cos[None, None], sin[None, None])
            ko = _apply_flux_rope(k, cos[None, None], sin[None, None])
            vo = v

        out = self._do_sdpa(qo, ko, vo)
        return out.transpose(1, 2).reshape(1, s_tot, self._inner)

    def _do_mlp(self, ff, x):
        proj0 = ff.net[0].proj
        if self.use_fused_gelu:
            h = linear_gelu_tanh(x, proj0.weight, proj0.bias)
        else:
            h = F.gelu(F.linear(x, proj0.weight, proj0.bias), approximate="tanh")
        proj2 = ff.net[2]
        return _as_tensor(proj2(h))

    def _run_body(
        self,
        hs_in: torch.Tensor,
        enc_in: torch.Tensor,
        mod_dv: torch.Tensor,
        mod_dt: torch.Tensor,
        mod_sng: torch.Tensor,
        mod_out: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        m = self.module
        h = _as_tensor(m.x_embedder(hs_in)).contiguous()
        c = _as_tensor(m.context_embedder(enc_in)).contiguous()

        s1, sc1, g1, s2, sc2, g2 = mod_dv[0:1].chunk(6, dim=1)
        cs1, csc1, cg1, cs2, csc2, cg2 = mod_dt[0:1].chunk(6, dim=1)
        norm_h = self._do_adaln(h, s1, sc1)
        norm_c = self._do_adaln(c, cs1, csc1)

        for i in range(self._num_dual):
            blk = self._dual_blocks[i]
            v_attn, t_attn = self._do_dual_attn(i, blk, norm_h, norm_c, cos, sin)
            h, norm_h = self._do_gated_res_adaln(h, v_attn, g1, s2, sc2)
            c, norm_c = self._do_gated_res_adaln(c, t_attn, cg1, cs2, csc2)

            mlp_h = self._do_mlp(blk.ff, norm_h)
            mlp_c = self._do_mlp(blk.ff_context, norm_c)

            if i + 1 < self._num_dual:
                prev_g2, prev_cg2 = g2, cg2
                s1, sc1, g1, s2, sc2, g2 = mod_dv[i + 1 : i + 2].chunk(6, dim=1)
                cs1, csc1, cg1, cs2, csc2, cg2 = mod_dt[i + 1 : i + 2].chunk(6, dim=1)
                h, norm_h = self._do_gated_res_adaln(h, mlp_h, prev_g2, s1, sc1)
                c, norm_c = self._do_gated_res_adaln(c, mlp_c, prev_cg2, cs1, csc1)
            else:
                h = self._do_gated_res(h, mlp_h, g2)
                c = self._do_gated_res(c, mlp_c, cg2)

        x = torch.cat([c, h], dim=1)
        ss, ssc, sg = mod_sng[0:1].chunk(3, dim=1)
        norm_x = self._do_adaln(x, ss, ssc)

        for i in range(self._num_single):
            blk = self._single_blocks[i]
            if self.use_fused_gelu:
                mlp_x = linear_gelu_tanh(norm_x, blk.proj_mlp.weight, blk.proj_mlp.bias)
            else:
                mlp_x = F.gelu(F.linear(norm_x, blk.proj_mlp.weight, blk.proj_mlp.bias), approximate="tanh")
            attn_x = self._do_single_attn(i, blk, norm_x, cos, sin)
            out_attn, bias = blk.proj_out_attn(attn_x)
            out_mlp = _as_tensor(blk.proj_out_mlp(mlp_x))
            proj = out_attn + out_mlp
            if bias is not None:
                proj = proj + bias
            if i + 1 < self._num_single:
                prev_sg = sg
                ss, ssc, sg = mod_sng[i + 1 : i + 2].chunk(3, dim=1)
                x, norm_x = self._do_gated_res_adaln(x, proj, prev_sg, ss, ssc)
            else:
                x = self._do_gated_res(x, proj, sg)

        h_img = x[:, enc_in.shape[1] :, :]
        out_scale, out_shift = mod_out.unsqueeze(0).chunk(2, dim=1)
        h_img = self._do_adaln(h_img, out_shift, out_scale)
        return _as_tensor(m.proj_out(h_img))

    def _run_body_graphed(self, shape_key, hs_in, enc_in, mod_dv, mod_dt, mod_sng, mod_out, cos, sin):
        entry = self._graphs.get(shape_key)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                torch.cuda.current_stream(hs_in.device).synchronize()
                self._graphs.popitem(last=False)
            static_h = hs_in.clone()
            static_c = enc_in.clone()
            static_mod_dv = mod_dv.clone()
            static_mod_dt = mod_dt.clone()
            static_mod_sng = mod_sng.clone()
            static_mod_out = mod_out.clone()
            static_cos = cos.clone()
            static_sin = sin.clone()

            s = torch.cuda.Stream(device=hs_in.device)
            s.wait_stream(torch.cuda.current_stream(hs_in.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._run_body(
                        static_h, static_c, static_mod_dv, static_mod_dt, static_mod_sng, static_mod_out, static_cos, static_sin
                    )
            torch.cuda.current_stream(hs_in.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                static_out = self._run_body(
                    static_h, static_c, static_mod_dv, static_mod_dt, static_mod_sng, static_mod_out, static_cos, static_sin
                )
            g.replay()
            entry = _GraphEntry(
                g, static_h, static_c, static_mod_dv, static_mod_dt, static_mod_sng, static_mod_out, static_cos, static_sin, static_out
            )
            self._graphs[shape_key] = entry
            self._log_once("cudagraph", f"cudagraph_replay=True mode={self.mode_label}")
        else:
            self._graphs.move_to_end(shape_key)
            entry.static_h.copy_(hs_in)
            entry.static_c.copy_(enc_in)
            entry.static_mod_dv.copy_(mod_dv)
            entry.static_mod_dt.copy_(mod_dt)
            entry.static_mod_sng.copy_(mod_sng)
            entry.static_mod_out.copy_(mod_out)
            entry.static_cos.copy_(cos)
            entry.static_sin.copy_(sin)
            entry.graph.replay()
        return entry.static_out.clone()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.Tensor = None,
        guidance: torch.Tensor = None,
        image_rotary_emb: torch.Tensor = None,
        joint_attention_kwargs=None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        controlnet_blocks_repeat: bool = False,
    ):
        m = self.module
        if (
            hidden_states.shape[0] != 1
            or getattr(m, "context_parallel_enabled", False)
            or getattr(m, "sp_enabled", False)
            or controlnet_block_samples is not None
            or hidden_states.dtype != torch.bfloat16
            or image_rotary_emb is None
        ):
            return m._orig_forward(
                hidden_states,
                encoder_hidden_states,
                pooled_projections,
                timestep,
                guidance,
                image_rotary_emb,
                joint_attention_kwargs,
                controlnet_block_samples,
                controlnet_single_block_samples,
                controlnet_blocks_repeat,
            )

        if not self._logged_hits:
            self._log_once("packed_qkv", f"packed_qkv=True mode={self.mode_label}")
            if self.use_triton_adaln:
                self._log_once("fused_adaln", f"fused_adaln=True mode={self.mode_label}")
            if self.use_fused_gelu:
                self._log_once("fused_gelu", f"fused_gelu=True mode={self.mode_label}")
            if self.use_fused_qk_rope:
                self._log_once("fused_qk_rope", f"fused_qk_rope=True mode={self.mode_label}")

        timestep = timestep.to(hidden_states.dtype)
        if guidance is not None and guidance.numel() > 0:
            guidance = guidance.to(hidden_states.dtype)
        else:
            guidance = torch.zeros(1, device=hidden_states.device, dtype=hidden_states.dtype)

        mod_dv, mod_dt, mod_sng, mod_out = self._ensure_mod_table(timestep, pooled_projections, guidance)
        cos, sin = image_rotary_emb.unbind(-1)
        cos = cos.contiguous()
        sin = sin.contiguous()
        hs = hidden_states.contiguous()
        enc = encoder_hidden_states.contiguous()

        if self.use_cudagraph and not torch.is_grad_enabled():
            shape_key = (int(hs.shape[1]), int(enc.shape[1]), hs.dtype)
            return self._run_body_graphed(shape_key, hs, enc, mod_dv, mod_dt, mod_sng, mod_out, cos, sin)
        return self._run_body(hs, enc, mod_dv, mod_dt, mod_sng, mod_out, cos, sin)


def install_fast_runner(module, *, mode_label: str) -> FastFluxRunner | None:
    if not HAS_TRITON or not opt_enabled():
        return None
    if getattr(module, "context_parallel_enabled", False) or getattr(module, "sp_enabled", False):
        return None
    w0 = module.transformer_blocks[0].norm1.linear.weight
    if not (w0.is_cuda and w0.dtype == torch.bfloat16):
        return None
    runner = FastFluxRunner(module, mode_label=mode_label)
    module._orig_forward = module.forward
    module._fast_runner = runner
    module.forward = types.MethodType(lambda self, *args, **kwargs: self._fast_runner.forward(*args, **kwargs), module)
    return runner


__all__ = [
    "HAS_TRITON",
    "opt_enabled",
    "sub_enabled",
    "FastFluxRunner",
    "install_fast_runner",
]
