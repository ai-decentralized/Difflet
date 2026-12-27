"""SM100 (B200) fused Triton kernels, AdaLN table precompute, and full-body CUDA Graph
runner for Qwen-Image (60-layer MMDiT, dim=3072, 24 heads x 128).

Master kill-switch:
- ``DIFFLET_QWEN_OPT=1`` (default): enable all accepted Round 1 optimizations.
- ``DIFFLET_QWEN_OPT=0``: disable every candidate optimization and execute exact
  unmodified Baseline 2 behavior.

Individual sub-switches (active only when ``DIFFLET_QWEN_OPT=1``):
- ``DIFFLET_QWEN_FUSED_GELU`` (default 1): cuBLASLt fused Linear + GELU(tanh) epilogue
  on image MLP up-projections (M >= 64).
- ``DIFFLET_QWEN_FUSED_QK_ROPE`` (default 1): single-kernel packed-QKV -> RMSNorm +
  interleaved complex RoPE + V gather in ``[txt || img]`` order.
- ``DIFFLET_QWEN_MOD_TABLE`` (default 1): precompute ``time_text_embed`` and all 120
  AdaLN modulation linears once at ``M=num_steps`` (bit-exact vs ``50 x M=1``).
- ``DIFFLET_QWEN_CUDAGRAPH`` (default 1): full 60-block + ``norm_out`` + ``proj_out``
  CUDA Graph replay with shape-safe cache key and owned RoPE buffers.
"""

from __future__ import annotations

import math
import os
import types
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
    return os.environ.get("DIFFLET_QWEN_OPT", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _sub_enabled(name: str, default: bool = True) -> bool:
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
        y = (h + u * g).to(tl.bfloat16)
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
        new_h_bf16 = (h + u * g).to(tl.bfloat16)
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
    def _qwen_joint_qk_norm_rope_kernel(
        qkv_txt_ptr,
        qkv_img_ptr,
        w_qt_ptr,
        w_kt_ptr,
        w_qi_ptr,
        w_ki_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        vo_ptr,
        s_txt,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        eps,
    ):
        """Fused packed-QKV -> RMSNorm + interleaved complex RoPE + V gather in ``[txt || img]``."""
        tok = tl.program_id(0)
        hb = tl.program_id(1)
        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        d_offs = tl.arange(0, HEAD_DIM)
        hd_offs = tl.arange(0, HALF_DIM)
        inner = H * HEAD_DIM
        out_off = tok * inner + h_offs[:, None] * HEAD_DIM + d_offs[None, :]

        c = tl.load(cos_ptr + tok * HALF_DIM + hd_offs).to(tl.float32)[None, :]
        s = tl.load(sin_ptr + tok * HALF_DIM + hd_offs).to(tl.float32)[None, :]

        if tok < s_txt:
            base = tok * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
            q_raw = tl.load(qkv_txt_ptr + base).to(tl.float32)
            k_raw = tl.load(qkv_txt_ptr + base + inner).to(tl.float32)
            v_raw = tl.load(qkv_txt_ptr + base + 2 * inner)
            wq = tl.load(w_qt_ptr + d_offs).to(tl.float32)
            wk = tl.load(w_kt_ptr + d_offs).to(tl.float32)
        else:
            lt = tok - s_txt
            base = lt * (3 * inner) + h_offs[:, None] * HEAD_DIM + d_offs[None, :]
            q_raw = tl.load(qkv_img_ptr + base).to(tl.float32)
            k_raw = tl.load(qkv_img_ptr + base + inner).to(tl.float32)
            v_raw = tl.load(qkv_img_ptr + base + 2 * inner)
            wq = tl.load(w_qi_ptr + d_offs).to(tl.float32)
            wk = tl.load(w_ki_ptr + d_offs).to(tl.float32)

        tl.store(vo_ptr + out_off, v_raw)

        # Match diffusers RMSNorm exact cast order: (x * rsqrt(var+eps)).to(bf16) * w
        q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / HEAD_DIM + eps)
        qn = (
            (q_raw * q_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wq[None, :]
        ).to(tl.bfloat16).to(tl.float32)
        q0, q1 = tl.split(tl.reshape(qn, (BLOCK_H, HALF_DIM, 2)))
        qy = tl.reshape(
            tl.join(q0 * c - q1 * s, q1 * c + q0 * s), (BLOCK_H, HEAD_DIM)
        ).to(tl.bfloat16)
        tl.store(qo_ptr + out_off, qy)

        k_rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / HEAD_DIM + eps)
        kn = (
            (k_raw * k_rstd[:, None]).to(tl.bfloat16).to(tl.float32) * wk[None, :]
        ).to(tl.bfloat16).to(tl.float32)
        k0, k1 = tl.split(tl.reshape(kn, (BLOCK_H, HALF_DIM, 2)))
        ky = tl.reshape(
            tl.join(k0 * c - k1 * s, k1 * c + k0 * s), (BLOCK_H, HEAD_DIM)
        ).to(tl.bfloat16)
        tl.store(ko_ptr + out_off, ky)


def adaln(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    s, n = x.shape[1], x.shape[2]
    out = torch.empty_like(x)
    block_n = triton.next_power_of_2(n)
    _adaln_kernel[(s,)](x, shift, scale, out, N=n, eps=float(eps), BLOCK_N=block_n, num_warps=8)
    return out


def gated_residual(
    h: torch.Tensor, u: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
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


def fused_qwen_qk_norm_rope(
    qkv_txt: torch.Tensor,
    qkv_img: torch.Tensor,
    w_qt: torch.Tensor,
    w_kt: torch.Tensor,
    w_qi: torch.Tensor,
    w_ki: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s_txt = qkv_txt.shape[1]
    s_img = qkv_img.shape[1]
    s_total = s_txt + s_img
    block_h = 8 if heads % 8 == 0 else (4 if heads % 4 == 0 else 1)
    qo = torch.empty((1, s_total, heads, head_dim), dtype=qkv_img.dtype, device=qkv_img.device)
    ko = torch.empty_like(qo)
    vo = torch.empty_like(qo)
    _qwen_joint_qk_norm_rope_kernel[(s_total, heads // block_h)](
        qkv_txt,
        qkv_img,
        w_qt,
        w_kt,
        w_qi,
        w_ki,
        cos_half,
        sin_half,
        qo,
        ko,
        vo,
        s_txt,
        heads,
        head_dim,
        head_dim // 2,
        block_h,
        float(eps),
        num_warps=4,
    )
    return qo, ko, vo


def linear_gelu_tanh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """cuBLASLt fused Linear + GELU(tanh) epilogue on large-M activations (M >= 64)."""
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
        "static_h",
        "static_c",
        "static_temb",
        "static_mod_img",
        "static_mod_txt",
        "static_cos",
        "static_sin",
        "static_out",
    )

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        static_h: torch.Tensor,
        static_c: torch.Tensor,
        static_temb: torch.Tensor,
        static_mod_img: torch.Tensor,
        static_mod_txt: torch.Tensor,
        static_cos: torch.Tensor,
        static_sin: torch.Tensor,
        static_out: torch.Tensor,
    ):
        self.graph = graph
        self.static_h = static_h
        self.static_c = static_c
        self.static_temb = static_temb
        self.static_mod_img = static_mod_img
        self.static_mod_txt = static_mod_txt
        self.static_cos = static_cos
        self.static_sin = static_sin
        self.static_out = static_out


class FastQwenImageRunner:
    """Fused 60-block + output-head runner with AdaLN table precompute and CUDA Graph replay."""

    def __init__(self, trace_module, *, mode_label: str):
        self.trace_module = trace_module
        self.transformer = trace_module.transformer
        self.mode_label = mode_label

        self.use_fused_gelu = _sub_enabled("DIFFLET_QWEN_FUSED_GELU", True)
        self.use_fused_qk_rope = _sub_enabled("DIFFLET_QWEN_FUSED_QK_ROPE", True)
        self.use_mod_table = _sub_enabled("DIFFLET_QWEN_MOD_TABLE", True)
        self.use_cudagraph = _sub_enabled("DIFFLET_QWEN_CUDAGRAPH", True)
        self.max_graphs = 8

        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cudagraph else None
        self._graphs: OrderedDict[tuple[int, int, int, int, torch.dtype], _GraphEntry] = (
            OrderedDict()
        )
        self._rope_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        # Precomputed modulation tables keyed by exact BF16 timestep float value
        self._ts_to_idx: dict[float, int] = {}
        self._temb_table: torch.Tensor | None = None  # [N_steps, 3072]
        self._mod_img_table: torch.Tensor | None = None  # [N_steps, 60, 18432]
        self._mod_txt_table: torch.Tensor | None = None  # [N_steps, 60, 18432]

        # Pack QKV weights and cache per-block references
        self._blocks = list(self.transformer.transformer_blocks)
        self._num_blocks = len(self._blocks)
        self._heads = int(self._blocks[0].attn.heads)
        self._head_dim = int(self._blocks[0].attn.norm_q.weight.shape[0])
        self._scale = 1.0 / math.sqrt(self._head_dim)
        self._eps = float(self._blocks[0].img_norm1.eps)
        self._qk_eps = float(self._blocks[0].attn.norm_q.eps)

        self._packed_qkv = []
        self._qk_weights = []
        with torch.no_grad():
            for blk in self._blocks:
                attn = blk.attn
                w_img = torch.cat(
                    [attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0
                ).contiguous()
                b_img = (
                    torch.cat(
                        [attn.to_q.bias.data, attn.to_k.bias.data, attn.to_v.bias.data], dim=0
                    ).contiguous()
                    if attn.to_q.bias is not None
                    else None
                )
                w_txt = torch.cat(
                    [
                        attn.add_q_proj.weight.data,
                        attn.add_k_proj.weight.data,
                        attn.add_v_proj.weight.data,
                    ],
                    dim=0,
                ).contiguous()
                b_txt = (
                    torch.cat(
                        [
                            attn.add_q_proj.bias.data,
                            attn.add_k_proj.bias.data,
                            attn.add_v_proj.bias.data,
                        ],
                        dim=0,
                    ).contiguous()
                    if attn.add_q_proj.bias is not None
                    else None
                )
                self._packed_qkv.append((w_img, b_img, w_txt, b_txt))
                self._qk_weights.append(
                    (
                        attn.norm_added_q.weight.data.contiguous(),
                        attn.norm_added_k.weight.data.contiguous(),
                        attn.norm_q.weight.data.contiguous(),
                        attn.norm_k.weight.data.contiguous(),
                    )
                )

        # One-time runtime hit flags for EvoInfer route verification
        self._logged_packed_qkv = False
        self._logged_fused_adaln = False
        self._logged_fused_gelu = False
        self._logged_fused_qk = False
        self._logged_mod_table = False
        self._logged_cudagraph = False

    @torch.no_grad()
    def precompute_modulation_table(self, timesteps_raw: torch.Tensor) -> None:
        """Precompute ``time_text_embed`` and all 120 AdaLN modulation linears once at M=steps."""
        if not self.use_mod_table:
            return
        w0 = self._blocks[0].img_mod[1].weight
        dev, dtype = w0.device, w0.dtype
        # Match QwenImageOrchestrator._denoise line 326 exactly: (ts.to(dtype) / 1000.0).to(dtype)
        ts_norm = (timesteps_raw.to(device=dev, dtype=dtype) / 1000.0).to(dtype=dtype)
        dummy_hs = torch.empty((1,), device=dev, dtype=dtype)
        temb_all = self.transformer.time_text_embed(ts_norm, dummy_hs, None)  # [N, 3072]
        silu_all = F.silu(temb_all)
        n_steps = ts_norm.shape[0]
        mod_dim = w0.shape[0]
        mod_img = torch.empty((n_steps, self._num_blocks, mod_dim), device=dev, dtype=dtype)
        mod_txt = torch.empty((n_steps, self._num_blocks, mod_dim), device=dev, dtype=dtype)
        for i, blk in enumerate(self._blocks):
            m_img = blk.img_mod[1]
            m_txt = blk.txt_mod[1]
            mod_img[:, i, :] = F.linear(silu_all, m_img.weight, m_img.bias)
            mod_txt[:, i, :] = F.linear(silu_all, m_txt.weight, m_txt.bias)
        ts_vals = ts_norm.float().cpu().tolist()
        self._ts_to_idx = {float(v): idx for idx, v in enumerate(ts_vals)}
        self._temb_table = temb_all
        self._mod_img_table = mod_img
        self._mod_txt_table = mod_txt
        if not self._logged_mod_table:
            self._logged_mod_table = True
            print(
                f"[difflet qwen candidate] runtime_hit mod_table_precompute=True "
                f"steps={n_steps} mode={self.mode_label}",
                flush=True,
            )

    def _compute_mod_step_fallback(
        self, temb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        silu_t = F.silu(temb)
        mod_dim = self._blocks[0].img_mod[1].weight.shape[0]
        mod_img = torch.empty((self._num_blocks, mod_dim), device=temb.device, dtype=temb.dtype)
        mod_txt = torch.empty((self._num_blocks, mod_dim), device=temb.device, dtype=temb.dtype)
        for i, blk in enumerate(self._blocks):
            m_img = blk.img_mod[1]
            m_txt = blk.txt_mod[1]
            mod_img[i] = F.linear(silu_t, m_img.weight, m_img.bias)[0]
            mod_txt[i] = F.linear(silu_t, m_txt.weight, m_txt.bias)[0]
        return mod_img, mod_txt

    def _get_rope_half_tables(
        self, ph: int, pw: int, s_txt: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (ph, pw, s_txt)
        entry = self._rope_cache.get(key)
        if entry is None:
            pos_embed = self.transformer.pos_embed
            (img_cos, img_sin), (txt_cos, txt_sin) = pos_embed(
                [[(1, ph, pw)]], max_txt_seq_len=s_txt, device=device
            )
            # [txt || img] half-dim complex RoPE tables in FP32
            cos_half = torch.cat(
                [txt_cos[:s_txt, 0::2], img_cos[:, 0::2]], dim=0
            ).to(device=device, dtype=torch.float32).contiguous()
            sin_half = torch.cat(
                [txt_sin[:s_txt, 0::2], img_sin[:, 0::2]], dim=0
            ).to(device=device, dtype=torch.float32).contiguous()
            if len(self._rope_cache) >= 16:
                self._rope_cache.clear()
            entry = (cos_half, sin_half)
            self._rope_cache[key] = entry
        return entry

    def _run_block_attn(
        self,
        blk_idx: int,
        attn,
        norm_h: torch.Tensor,
        norm_c: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        *,
        need_txt_out: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        w_img, b_img, w_txt, b_txt = self._packed_qkv[blk_idx]
        qkv_img = F.linear(norm_h, w_img, b_img)
        qkv_txt = F.linear(norm_c, w_txt, b_txt)
        w_qt, w_kt, w_qi, w_ki = self._qk_weights[blk_idx]

        if self.use_fused_qk_rope:
            q, k, v = fused_qwen_qk_norm_rope(
                qkv_txt,
                qkv_img,
                w_qt,
                w_kt,
                w_qi,
                w_ki,
                cos_half,
                sin_half,
                heads=self._heads,
                head_dim=self._head_dim,
                eps=self._qk_eps,
            )
        else:
            inner = self._heads * self._head_dim
            qi, ki, vi = [
                t.unflatten(-1, (self._heads, self._head_dim))
                for t in qkv_img.split([inner] * 3, dim=-1)
            ]
            qt, kt, vt = [
                t.unflatten(-1, (self._heads, self._head_dim))
                for t in qkv_txt.split([inner] * 3, dim=-1)
            ]
            qi, ki = attn.norm_q(qi), attn.norm_k(ki)
            qt, kt = attn.norm_added_q(qt), attn.norm_added_k(kt)
            s_txt = norm_c.shape[1]
            cf = cos_half.repeat_interleave(2, dim=-1)
            sf = sin_half.repeat_interleave(2, dim=-1)
            from difflet.models.qwen_image.modeling_qwen_image import _apply_qwen_rope_real

            qt = _apply_qwen_rope_real(qt, (cf[:s_txt], sf[:s_txt]))
            kt = _apply_qwen_rope_real(kt, (cf[:s_txt], sf[:s_txt]))
            qi = _apply_qwen_rope_real(qi, (cf[s_txt:], sf[s_txt:]))
            ki = _apply_qwen_rope_real(ki, (cf[s_txt:], sf[s_txt:]))
            q = torch.cat([qt, qi], dim=1)
            k = torch.cat([kt, ki], dim=1)
            v = torch.cat([vt, vi], dim=1)

        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            out = F.scaled_dot_product_attention(
                q.permute(0, 2, 1, 3),
                k.permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self._scale,
                enable_gqa=False,
            ).permute(0, 2, 1, 3)

        out = out.flatten(2, 3)
        s_txt = norm_c.shape[1]
        img_out = F.linear(out[:, s_txt:, :], attn.to_out[0].weight, attn.to_out[0].bias)
        if not need_txt_out:
            return img_out, None
        txt_out = F.linear(out[:, :s_txt, :], attn.to_add_out.weight, attn.to_add_out.bias)
        return img_out, txt_out

    def _run_mlp(self, mlp, x: torch.Tensor) -> torch.Tensor:
        proj0 = mlp.net[0].proj
        if self.use_fused_gelu:
            h = linear_gelu_tanh(x, proj0.weight, proj0.bias)
        else:
            h = F.gelu(F.linear(x, proj0.weight, proj0.bias), approximate="tanh")
        proj2 = mlp.net[2]
        return F.linear(h, proj2.weight, proj2.bias)

    def _run_body(
        self,
        h_raw: torch.Tensor,
        c_raw: torch.Tensor,
        temb: torch.Tensor,
        mod_img: torch.Tensor,
        mod_txt: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
    ) -> torch.Tensor:
        """Execute img_in + txt_norm/txt_in + 60 double-fused blocks + norm_out + proj_out."""
        t = self.transformer
        h = t.img_in(h_raw)
        c = t.txt_in(t.txt_norm(c_raw))

        s1, sc1, g1, s2, sc2, g2 = mod_img[0:1].chunk(6, dim=1)
        cs1, csc1, cg1, cs2, csc2, cg2 = mod_txt[0:1].chunk(6, dim=1)

        norm_h = adaln(h, s1, sc1, self._eps)
        norm_c = adaln(c, cs1, csc1, self._eps)

        n_blocks = self._num_blocks
        for i in range(n_blocks):
            blk = self._blocks[i]
            is_last = i + 1 == n_blocks
            attn_h, attn_c = self._run_block_attn(
                i, blk.attn, norm_h, norm_c, cos_half, sin_half, need_txt_out=not is_last
            )
            h, norm_h = gated_residual_adaln(h, attn_h, g1, s2, sc2, self._eps)
            mlp_h = self._run_mlp(blk.img_mlp, norm_h)

            if not is_last:
                c, norm_c = gated_residual_adaln(c, attn_c, cg1, cs2, csc2, self._eps)
                mlp_c = self._run_mlp(blk.txt_mlp, norm_c)
                prev_g2, prev_cg2 = g2, cg2
                s1, sc1, g1, s2, sc2, g2 = mod_img[i + 1 : i + 2].chunk(6, dim=1)
                cs1, csc1, cg1, cs2, csc2, cg2 = mod_txt[i + 1 : i + 2].chunk(6, dim=1)
                h, norm_h = gated_residual_adaln(h, mlp_h, prev_g2, s1, sc1, self._eps)
                c, norm_c = gated_residual_adaln(c, mlp_c, prev_cg2, cs1, csc1, self._eps)
            else:
                # Last block: encoder_hidden_states is discarded before norm_out/proj_out.
                h = gated_residual(h, mlp_h, g2)

        return t.proj_out(t.norm_out(h, temb))

    def _run_body_graphed(
        self,
        shape_key: tuple[int, int, int, int, torch.dtype],
        h_raw: torch.Tensor,
        c_raw: torch.Tensor,
        temb: torch.Tensor,
        mod_img: torch.Tensor,
        mod_txt: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
    ) -> torch.Tensor:
        entry = self._graphs.get(shape_key)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                torch.cuda.current_stream(h_raw.device).synchronize()
                self._graphs.popitem(last=False)
            static_h = h_raw.clone()
            static_c = c_raw.clone()
            static_temb = temb.clone()
            static_mod_img = mod_img.clone()
            static_mod_txt = mod_txt.clone()
            static_cos = cos_half.clone()
            static_sin = sin_half.clone()

            s = torch.cuda.Stream(device=h_raw.device)
            s.wait_stream(torch.cuda.current_stream(h_raw.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._run_body(
                        static_h,
                        static_c,
                        static_temb,
                        static_mod_img,
                        static_mod_txt,
                        static_cos,
                        static_sin,
                    )
            torch.cuda.current_stream(h_raw.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                static_out = self._run_body(
                    static_h,
                    static_c,
                    static_temb,
                    static_mod_img,
                    static_mod_txt,
                    static_cos,
                    static_sin,
                )
            g.replay()
            entry = _GraphEntry(
                g,
                static_h,
                static_c,
                static_temb,
                static_mod_img,
                static_mod_txt,
                static_cos,
                static_sin,
                static_out,
            )
            self._graphs[shape_key] = entry
            if not self._logged_cudagraph:
                self._logged_cudagraph = True
                print(
                    f"[difflet qwen candidate] runtime_hit cudagraph_replay=True "
                    f"mode={self.mode_label} shape={shape_key[:4]}",
                    flush=True,
                )
        else:
            self._graphs.move_to_end(shape_key)
            entry.static_h.copy_(h_raw)
            entry.static_c.copy_(c_raw)
            entry.static_temb.copy_(temb)
            entry.static_mod_img.copy_(mod_img)
            entry.static_mod_txt.copy_(mod_txt)
            entry.graph.replay()
        return entry.static_out.clone()

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        guidance: torch.Tensor | None = None,
        *,
        text_valid_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tm = self.trace_module
        if (
            hidden_states.shape[0] != 1
            or tm.context_parallel_enabled
            or tm.sp_enabled
            or tm.guidance_embeds
            or getattr(self.transformer, "zero_cond_t", False)
            or text_valid_len is not None
        ):
            return tm._orig_forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                guidance,
                text_valid_len=text_valid_len,
            )

        # Trim text padding identically to _QwenImageTransformerTraceModule
        mask_arg = encoder_hidden_states_mask
        if tm.apply_text_mask and tm.trim_text_padding and mask_arg is not None:
            from difflet.models.qwen_image.modeling_qwen_image import _trim_text_padding

            encoder_hidden_states, mask_arg = _trim_text_padding(
                encoder_hidden_states, mask_arg
            )

        # Ragged/masked batch or all-False mask -> fall back to unmodified forward
        if mask_arg is not None:
            return tm._orig_forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                mask_arg,
                guidance,
                text_valid_len=text_valid_len,
            )

        if not self._logged_packed_qkv:
            self._logged_packed_qkv = True
            print(
                f"[difflet qwen candidate] runtime_hit packed_qkv=True mode={self.mode_label}",
                flush=True,
            )
        if not self._logged_fused_adaln:
            self._logged_fused_adaln = True
            print(
                f"[difflet qwen candidate] runtime_hit fused_adaln=True "
                f"double_fused=True mode={self.mode_label}",
                flush=True,
            )
        if self.use_fused_gelu and not self._logged_fused_gelu:
            self._logged_fused_gelu = True
            print(
                f"[difflet qwen candidate] runtime_hit fused_gelu=True mode={self.mode_label}",
                flush=True,
            )
        if self.use_fused_qk_rope and not self._logged_fused_qk:
            self._logged_fused_qk = True
            print(
                f"[difflet qwen candidate] runtime_hit fused_qk_rope=True mode={self.mode_label}",
                flush=True,
            )

        seq_len = int(hidden_states.shape[1])
        ph, pw = tm._packed_by_seq.get(
            seq_len, (int(tm.img_shapes[0][0][1]), int(tm.img_shapes[0][0][2]))
        )
        s_txt = int(encoder_hidden_states.shape[1])
        cos_half, sin_half = self._get_rope_half_tables(ph, pw, s_txt, hidden_states.device)

        ts = timestep.to(dtype=hidden_states.dtype)
        step_idx = None
        if self._mod_img_table is not None and self._ts_to_idx:
            ts_val = float(ts[0].item())
            step_idx = self._ts_to_idx.get(ts_val)
        if step_idx is not None:
            temb = self._temb_table[step_idx : step_idx + 1]
            mod_img = self._mod_img_table[step_idx]
            mod_txt = self._mod_txt_table[step_idx]
        else:
            temb = self.transformer.time_text_embed(ts, hidden_states, None)
            mod_img, mod_txt = self._compute_mod_step_fallback(temb)

        h_in = hidden_states.contiguous()
        c_in = encoder_hidden_states.contiguous()

        if self.use_cudagraph and not torch.is_grad_enabled():
            shape_key = (ph, pw, seq_len, s_txt, h_in.dtype)
            return self._run_body_graphed(
                shape_key, h_in, c_in, temb, mod_img, mod_txt, cos_half, sin_half
            )
        return self._run_body(h_in, c_in, temb, mod_img, mod_txt, cos_half, sin_half)


def install_fast_runner(trace_module, *, mode_label: str) -> FastQwenImageRunner | None:
    """Install ``FastQwenImageRunner`` on ``CudaQwenImageTransformer``."""
    if not HAS_TRITON or not opt_enabled():
        return None
    if trace_module.context_parallel_enabled or trace_module.sp_enabled:
        return None
    if int(getattr(trace_module.config, "tp_degree", 1)) != 1:
        return None
    w0 = trace_module.transformer.transformer_blocks[0].img_mod[1].weight
    if not (w0.is_cuda and w0.dtype == torch.bfloat16):
        return None
    runner = FastQwenImageRunner(trace_module, mode_label=mode_label)
    trace_module._orig_forward = trace_module.forward
    trace_module._fast_runner = runner
    trace_module.precompute_modulation_table = runner.precompute_modulation_table
    trace_module.forward = types.MethodType(
        lambda self, *args, **kwargs: self._fast_runner.forward(*args, **kwargs), trace_module
    )
    return runner


__all__ = [
    "HAS_TRITON",
    "opt_enabled",
    "adaln",
    "gated_residual",
    "gated_residual_adaln",
    "fused_qwen_qk_norm_rope",
    "linear_gelu_tanh",
    "FastQwenImageRunner",
    "install_fast_runner",
]
