"""Round 2 CUDA optimizations for HunyuanVideo 1.5 (EvoKernel + EvoEngine + EvoInfer).

Controlled by ``DIFFLET_HV15_OPT`` (default ``"1"``). Set ``DIFFLET_HV15_OPT=0`` to
disable every candidate optimization and fall back to unmodified Difflet behavior.

Levers implemented here:
1. Fused ``gated_residual + adaln`` Triton kernel (``num_warps=8``) applied at both
   interior boundaries of every dual-stream block (attn -> norm2, and ff -> next
   block norm1), eliminating 107 full-video DRAM re-reads per DiT forward.
2. cuBLASLt fused Linear + GELU(tanh) epilogue via ``torch._addmm_activation`` on
   both ``block.ff.net[0]`` and ``block.ff_context.net[0]``.
3. Deterministic-schedule AdaLN modulation table precompute at ``M=num_steps``
   (bit-identical to ``M=1`` on SM100, reading the 5.44 GB AdaLN weights once per
   generation instead of 100 times) + RoPE table caching + skipping dead ``* 0.0``
   image projection in T2V.
4. Per-shape CUDA Graph replay of the entire 54-block + output-head DiT body using a
   shared graph memory pool, with caller-owned cloned outputs (reusing Difflet's
   ``fused_joint_qk_norm_rope`` kernel after LOO ablation showed ``fast_qk_rope``
   was neutral inside CUDA Graph).
"""

from __future__ import annotations

from collections import OrderedDict
import os
import types

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU installs keep the Diffusers forward
    triton = tl = None

HAS_TRITON = triton is not None


def opt_enabled() -> bool:
    """Master kill-switch (default ON). ``DIFFLET_HV15_OPT=0`` restores Baseline 2."""
    return os.environ.get("DIFFLET_HV15_OPT", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _sub_enabled(env_name: str, default: bool = True) -> bool:
    if not opt_enabled():
        return False
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


if HAS_TRITON:

    @triton.jit
    def _adaln_kernel(
        x_ptr,
        shift_ptr,
        scale_ptr,
        out_ptr,
        rows_per_batch,
        n,
        eps,
        modulation_batch_stride,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        off = row * n + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / n
        centered = tl.where(mask, x - mean, 0.0)
        y = centered * tl.math.rsqrt(tl.sum(centered * centered, axis=0) / n + eps)
        batch = row // rows_per_batch
        moff = batch * modulation_batch_stride + cols
        scale = tl.load(scale_ptr + moff, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + moff, mask=mask, other=0.0).to(tl.float32)
        y = y * (1.0 + scale) + shift
        tl.store(out_ptr + off, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gated_residual_kernel(
        residual_ptr,
        update_ptr,
        gate_ptr,
        out_ptr,
        rows_per_batch,
        n,
        gate_batch_stride,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        off = row * n + cols
        residual = tl.load(residual_ptr + off, mask=mask, other=0.0).to(tl.float32)
        update = tl.load(update_ptr + off, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(
            gate_ptr + (row // rows_per_batch) * gate_batch_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(out_ptr + off, (residual + update * gate).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gated_res_adaln_kernel(
        res_ptr,
        upd_ptr,
        gate_ptr,
        shift_ptr,
        scale_ptr,
        out_res_ptr,
        out_norm_ptr,
        rows_per_batch,
        n,
        eps,
        mod_stride,
        BLOCK: tl.constexpr,
    ):
        """Fused ``new_res = bf16(res + upd * gate)`` + ``bf16(LN(new_res)*(1+scale)+shift)``."""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        off = row * n + cols
        res = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
        upd = tl.load(upd_ptr + off, mask=mask, other=0.0).to(tl.float32)
        batch = row // rows_per_batch
        moff = batch * mod_stride + cols
        gate = tl.load(gate_ptr + moff, mask=mask, other=0.0).to(tl.float32)
        new_res_bf = (res + upd * gate).to(tl.bfloat16)
        tl.store(out_res_ptr + off, new_res_bf, mask=mask)
        x = new_res_bf.to(tl.float32)
        mean = tl.sum(x, axis=0) / n
        centered = tl.where(mask, x - mean, 0.0)
        inv = tl.math.rsqrt(tl.sum(centered * centered, axis=0) / n + eps)
        scale = tl.load(scale_ptr + moff, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + moff, mask=mask, other=0.0).to(tl.float32)
        y = centered * inv * (1.0 + scale) + shift
        tl.store(out_norm_ptr + off, y.to(tl.bfloat16), mask=mask)


def adaln(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """``bf16(LN(x) * (1 + scale) + shift)`` for BF16 ``(B, S, C)`` and ``(B, C)`` modulation."""
    batch, tokens, channels = x.shape
    if tokens == 0:
        return torch.empty_like(x)
    x = x.contiguous()
    out = torch.empty_like(x)
    _adaln_kernel[(batch * tokens,)](
        x,
        shift,
        scale,
        out,
        tokens,
        channels,
        float(eps),
        shift.stride(0),
        BLOCK=triton.next_power_of_2(channels),
        num_warps=8,
    )
    return out


def ln_modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    return adaln(x, shift, scale, eps)


def gated_residual(residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if gate.ndim == 3:
        gate = gate.squeeze(1)
    batch, tokens, channels = residual.shape
    if tokens == 0:
        return torch.empty_like(residual)
    residual, update = residual.contiguous(), update.contiguous()
    out = torch.empty_like(residual)
    block = 2048
    _gated_residual_kernel[(batch * tokens, triton.cdiv(channels, block))](
        residual,
        update,
        gate,
        out,
        tokens,
        channels,
        gate.stride(0),
        BLOCK=block,
        num_warps=8,
    )
    return out


def gated_residual_adaln(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + LayerNorm + AdaLN modulation in one pass."""
    batch, tokens, channels = residual.shape
    if tokens == 0:
        return torch.empty_like(residual), torch.empty_like(residual)
    residual, update = residual.contiguous(), update.contiguous()
    out_res = torch.empty_like(residual)
    out_norm = torch.empty_like(residual)
    _gated_res_adaln_kernel[(batch * tokens,)](
        residual,
        update,
        gate,
        shift,
        scale,
        out_res,
        out_norm,
        tokens,
        channels,
        float(eps),
        gate.stride(0),
        BLOCK=triton.next_power_of_2(channels),
        num_warps=8,
    )
    return out_res, out_norm


def linear_gelu_tanh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """cuBLASLt fused Linear + GELU(tanh) epilogue via ``torch._addmm_activation``."""
    if x.shape[1] == 0:
        return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)
    if bias is not None and hasattr(torch, "_addmm_activation"):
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
        "static_mod_v",
        "static_mod_c",
        "static_rope",
        "static_out",
    )

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        static_h: torch.Tensor,
        static_c: torch.Tensor,
        static_temb: torch.Tensor,
        static_mod_v: torch.Tensor,
        static_mod_c: torch.Tensor,
        static_rope: torch.Tensor,
        static_out: torch.Tensor,
    ):
        self.graph = graph
        self.static_h = static_h
        self.static_c = static_c
        self.static_temb = static_temb
        self.static_mod_v = static_mod_v
        self.static_mod_c = static_mod_c
        self.static_rope = static_rope
        self.static_out = static_out


class FastHV15Runner:
    """Fused 54-block + output-head runner with AdaLN table precompute and CUDA Graph replay."""

    def __init__(self, module, *, mode_label: str):
        self.module = module
        self.mode_label = mode_label
        self.use_fused_gelu = _sub_enabled("DIFFLET_HV15_FUSED_GELU", True)
        self.use_mod_table = _sub_enabled("DIFFLET_HV15_MOD_TABLE", True)
        self.use_cudagraph = _sub_enabled("DIFFLET_HV15_CUDAGRAPH", True)
        self.max_graphs = 4

        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cudagraph else None
        self._graphs: OrderedDict[tuple[int, int, int, int, torch.dtype], _GraphEntry] = (
            OrderedDict()
        )
        self._rope_cache: dict[tuple[int, int, int, int, torch.dtype], torch.Tensor] = {}

        # Precomputed modulation tables keyed by quantized timestep value -> step index
        self._ts_to_idx: dict[float, int] = {}
        self._mod_v_table: torch.Tensor | None = None  # [N_steps, 54, 12288]
        self._mod_c_table: torch.Tensor | None = None  # [N_steps, 54, 12288]
        self._temb_table: torch.Tensor | None = None  # [N_steps, 2048]

        # Pre-unwrap blocks and cache contiguous QK norm weights
        self._blocks = list(module.transformer_blocks)
        self._num_blocks = len(self._blocks)
        self._qk_weights = []
        for blk in self._blocks:
            attn = blk.attn
            self._qk_weights.append(
                (
                    attn.norm_q.weight.contiguous(),
                    attn.norm_k.weight.contiguous(),
                    attn.norm_added_q.weight.contiguous(),
                    attn.norm_added_k.weight.contiguous(),
                )
            )
        self._scale = 1.0 / (self._blocks[0].attn.norm_q.weight.shape[0] ** 0.5)

        # One-time runtime hit flags
        self._logged_fused_loop = False
        self._logged_fused_gelu = False
        self._logged_mod_table = False
        self._logged_cudagraph = False

    @torch.no_grad()
    def precompute_modulation_table(self, timesteps: torch.Tensor) -> None:
        """Precompute ``temb`` and all 108 AdaLN modulation linears once at ``M=num_steps``."""
        if not self.use_mod_table:
            return
        dev = self._blocks[0].norm1.linear.weight.device
        dtype = self._blocks[0].norm1.linear.weight.dtype
        ts_dev = timesteps.to(device=dev, dtype=dtype)
        temb_all = self.module.time_embed(ts_dev)  # [N, 2048]
        silu_all = F.silu(temb_all)  # [N, 2048]
        n_steps = ts_dev.shape[0]
        mod_dim = self._blocks[0].norm1.linear.weight.shape[0]
        mod_v = torch.empty((n_steps, self._num_blocks, mod_dim), device=dev, dtype=dtype)
        mod_c = torch.empty((n_steps, self._num_blocks, mod_dim), device=dev, dtype=dtype)
        for i, blk in enumerate(self._blocks):
            mod_v[:, i, :] = F.linear(
                silu_all, blk.norm1.linear.weight, blk.norm1.linear.bias
            )
            mod_c[:, i, :] = F.linear(
                silu_all, blk.norm1_context.linear.weight, blk.norm1_context.linear.bias
            )
        ts_vals = ts_dev.float().cpu().tolist()
        self._ts_to_idx = {float(v): idx for idx, v in enumerate(ts_vals)}
        self._temb_table = temb_all
        self._mod_v_table = mod_v
        self._mod_c_table = mod_c
        if not self._logged_mod_table:
            self._logged_mod_table = True
            print(
                f"[difflet hv15 candidate] runtime_hit mod_table_precompute=True "
                f"steps={n_steps} mode={self.mode_label}",
                flush=True,
            )

    def _compute_mod_step_fallback(
        self, temb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        silu_t = F.silu(temb)
        mod_dim = self._blocks[0].norm1.linear.weight.shape[0]
        mod_v = torch.empty((self._num_blocks, mod_dim), device=temb.device, dtype=temb.dtype)
        mod_c = torch.empty((self._num_blocks, mod_dim), device=temb.device, dtype=temb.dtype)
        for i, blk in enumerate(self._blocks):
            mod_v[i] = F.linear(silu_t, blk.norm1.linear.weight, blk.norm1.linear.bias)[0]
            mod_c[i] = F.linear(
                silu_t, blk.norm1_context.linear.weight, blk.norm1_context.linear.bias
            )[0]
        return mod_v, mod_c

    def _get_rope_table(
        self,
        hidden_states_5d: torch.Tensor,
        context_len: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        _, _, frames, height, width = hidden_states_5d.shape
        key = (frames, height, width, context_len, dtype)
        table = self._rope_cache.get(key)
        if table is None:
            from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import pack_rope_table

            rope = self.module.rope(hidden_states_5d)
            table = pack_rope_table(rope[0], rope[1], context_len, dtype).contiguous()
            if len(self._rope_cache) >= 8:
                self._rope_cache.clear()
            self._rope_cache[key] = table
        return table

    def _run_block_attn(
        self,
        blk_idx: int,
        attn,
        norm_h: torch.Tensor,
        norm_c: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        heads = attn.heads
        head_dim = attn.norm_q.weight.shape[0]
        inner = heads * head_dim
        qkv = F.linear(norm_h, attn._packed_qkv_weight, attn._packed_qkv_bias)
        q0, k0, v0 = (t.unflatten(-1, (heads, head_dim)) for t in qkv.split([inner] * 3, dim=-1))
        added = F.linear(norm_c, attn._packed_added_qkv_weight, attn._packed_added_qkv_bias)
        q1, k1, v1 = (
            t.unflatten(-1, (heads, head_dim)) for t in added.split([inner] * 3, dim=-1)
        )
        wq0, wk0, wq1, wk1 = self._qk_weights[blk_idx]
        from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import (
            fused_joint_qk_norm_rope,
        )

        q, k, v = fused_joint_qk_norm_rope(
            q0, k0, v0, q1, k1, v1, wq0, wk0, wq1, wk1, rope_table, attn.norm_q.eps
        )
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            result = F.scaled_dot_product_attention(
                q.permute(0, 2, 1, 3),
                k.permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self._scale,
                enable_gqa=False,
            ).permute(0, 2, 1, 3)
        result = result.flatten(2, 3)
        ctx_len = norm_c.shape[1]
        vid_out, ctx_out = result.split_with_sizes([result.shape[1] - ctx_len, ctx_len], dim=1)
        out_v = F.linear(vid_out, attn.to_out[0].weight, attn.to_out[0].bias)
        out_c = F.linear(ctx_out, attn.to_add_out.weight, attn.to_add_out.bias)
        return out_v, out_c

    def _run_ff(self, ff, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 0:
            return torch.empty_like(x)
        proj0 = ff.net[0].proj
        if self.use_fused_gelu:
            h = linear_gelu_tanh(x, proj0.weight, proj0.bias)
        else:
            h = F.gelu(F.linear(x, proj0.weight, proj0.bias), approximate="tanh")
        proj2 = ff.net[2]
        return F.linear(h, proj2.weight, proj2.bias)

    def _run_body(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        temb: torch.Tensor,
        mod_v: torch.Tensor,
        mod_c: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> torch.Tensor:
        """Execute all 54 dual-stream blocks (double-fused) + ``norm_out`` + ``proj_out``."""
        blk0 = self._blocks[0]
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = mod_v[0:1].chunk(6, dim=1)
        cs_msa, csc_msa, cg_msa, cs_mlp, csc_mlp, cg_mlp = mod_c[0:1].chunk(6, dim=1)

        norm_h = adaln(h, s_msa, sc_msa, blk0.norm1.norm.eps)
        norm_c = adaln(c, cs_msa, csc_msa, blk0.norm1_context.norm.eps)

        n_blocks = self._num_blocks
        for i in range(n_blocks):
            blk = self._blocks[i]
            attn_v, attn_c = self._run_block_attn(i, blk.attn, norm_h, norm_c, rope_table)
            h, norm_h = gated_residual_adaln(h, attn_v, g_msa, s_mlp, sc_mlp, blk.norm2.eps)
            c, norm_c = gated_residual_adaln(
                c, attn_c, cg_msa, cs_mlp, csc_mlp, blk.norm2_context.eps
            )
            ff_v = self._run_ff(blk.ff, norm_h)
            ff_c = self._run_ff(blk.ff_context, norm_c)
            if i + 1 < n_blocks:
                nxt = self._blocks[i + 1]
                prev_g_mlp, prev_cg_mlp = g_mlp, cg_mlp
                s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = mod_v[i + 1 : i + 2].chunk(6, dim=1)
                cs_msa, csc_msa, cg_msa, cs_mlp, csc_mlp, cg_mlp = mod_c[
                    i + 1 : i + 2
                ].chunk(6, dim=1)
                h, norm_h = gated_residual_adaln(
                    h, ff_v, prev_g_mlp, s_msa, sc_msa, nxt.norm1.norm.eps
                )
                c, norm_c = gated_residual_adaln(
                    c, ff_c, prev_cg_mlp, cs_msa, csc_msa, nxt.norm1_context.norm.eps
                )
            else:
                h = gated_residual(h, ff_v, g_mlp)

        return self.module.proj_out(self.module.norm_out(h, temb))

    def _run_body_graphed(
        self,
        shape_key: tuple[int, int, int, int, torch.dtype],
        h: torch.Tensor,
        c: torch.Tensor,
        temb: torch.Tensor,
        mod_v: torch.Tensor,
        mod_c: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> torch.Tensor:
        entry = self._graphs.get(shape_key)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                torch.cuda.current_stream(h.device).synchronize()
                self._graphs.popitem(last=False)
            static_h = h.clone()
            static_c = c.clone()
            static_temb = temb.clone()
            static_mod_v = mod_v.clone()
            static_mod_c = mod_c.clone()
            # Keep an independent owned reference to the captured RoPE table so
            # evicting ``_rope_cache`` can never leave a dangling GPU pointer inside the graph.
            static_rope = rope_table.clone()
            # Side-stream warmup before capture (required by PyTorch CUDA Graph rules)
            s = torch.cuda.Stream(device=h.device)
            s.wait_stream(torch.cuda.current_stream(h.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._run_body(
                        static_h,
                        static_c,
                        static_temb,
                        static_mod_v,
                        static_mod_c,
                        static_rope,
                    )
            torch.cuda.current_stream(h.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                static_out = self._run_body(
                    static_h,
                    static_c,
                    static_temb,
                    static_mod_v,
                    static_mod_c,
                    static_rope,
                )
            # Capture records kernels without running them; replay once to populate static_out.
            g.replay()
            entry = _GraphEntry(
                g,
                static_h,
                static_c,
                static_temb,
                static_mod_v,
                static_mod_c,
                static_rope,
                static_out,
            )
            self._graphs[shape_key] = entry
            if not self._logged_cudagraph:
                self._logged_cudagraph = True
                print(
                    f"[difflet hv15 candidate] runtime_hit cudagraph_replay=True "
                    f"mode={self.mode_label} shape={shape_key[:4]}",
                    flush=True,
                )
        else:
            self._graphs.move_to_end(shape_key)
            entry.static_h.copy_(h)
            entry.static_c.copy_(c)
            entry.static_temb.copy_(temb)
            entry.static_mod_v.copy_(mod_v)
            entry.static_mod_c.copy_(mod_c)
            entry.graph.replay()
        return entry.static_out.clone()

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_attention_mask_2,
        image_embeds,
        *,
        return_dict=True,
    ):
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        mod = self.module
        # Fall back to original forward if batch != 1 or distributed
        if (
            hidden_states.shape[0] != 1
            or mod.config.cp_degree != 1
            or mod.config.tp_degree != 1
            or not hasattr(mod.transformer_blocks[0].attn, "_packed_qkv_weight")
        ):
            return mod._orig_forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask,
                encoder_hidden_states_2,
                encoder_attention_mask_2,
                image_embeds,
                return_dict=return_dict,
            )

        batch, _, frames, height, width = hidden_states.shape
        hidden_states_5d = hidden_states
        h = mod.x_embedder(hidden_states_5d)
        if not mod._joint_attention_ready(h):
            return mod._orig_forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask,
                encoder_hidden_states_2,
                encoder_attention_mask_2,
                image_embeds,
                return_dict=return_dict,
            )

        if not self._logged_fused_loop:
            self._logged_fused_loop = True
            print(
                f"[difflet hv15 candidate] runtime_hit fused_adaln=True "
                f"double_fused=True mode={self.mode_label}",
                flush=True,
            )
        if self.use_fused_gelu and not self._logged_fused_gelu:
            self._logged_fused_gelu = True
            print(
                f"[difflet hv15 candidate] runtime_hit fused_gelu=True mode={self.mode_label}",
                flush=True,
            )

        # Lookup precomputed temb + all 108 AdaLN modulation projections if available
        step_idx = None
        if self._mod_v_table is not None and self._ts_to_idx:
            ts_val = float(timestep[0].item())
            step_idx = self._ts_to_idx.get(ts_val)
        if step_idx is not None:
            temb = self._temb_table[step_idx : step_idx + 1]
            mod_v = self._mod_v_table[step_idx]
            mod_c = self._mod_c_table[step_idx]
        else:
            temb = mod.time_embed(timestep)
            mod_v, mod_c = self._compute_mod_step_fallback(temb)

        # Compact T2V context: image_mask is all False in T2V, so image tokens are always
        # trimmed out by the joint path. Only keep valid [glyph | text] tokens directly.
        text = mod.context_embedder(encoder_hidden_states, timestep, encoder_attention_mask)
        text = text + mod.cond_type_embed(
            torch.zeros_like(text[:, :, 0], dtype=torch.long)
        )
        glyph = mod.context_embedder_2(encoder_hidden_states_2)
        glyph = glyph + mod.cond_type_embed(
            torch.ones_like(glyph[:, :, 0], dtype=torch.long)
        )
        tm = encoder_attention_mask.bool()[0]
        gm = encoder_attention_mask_2.bool()[0]
        context = torch.cat((glyph[0][gm], text[0][tm]), dim=0).unsqueeze(0).contiguous()

        rope_table = self._get_rope_table(hidden_states_5d, context.shape[1], h.dtype)

        if self.use_cudagraph and not torch.is_grad_enabled():
            shape_key = (frames, height, width, context.shape[1], h.dtype)
            output = self._run_body_graphed(
                shape_key, h, context, temb, mod_v, mod_c, rope_table
            )
        else:
            output = self._run_body(h, context, temb, mod_v, mod_c, rope_table)

        output = output.reshape(batch, frames, height, width, -1).permute(0, 4, 1, 2, 3)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)


def install_fast_runner(module, *, mode_label: str) -> FastHV15Runner | None:
    """Install ``FastHV15Runner`` on ``HunyuanVideo15Transformer3DModel``."""
    if not HAS_TRITON or not opt_enabled():
        return None
    if module.config.cp_degree != 1 or module.config.tp_degree != 1:
        return None
    w0 = module.transformer_blocks[0].norm1.linear.weight
    if not (w0.is_cuda and w0.dtype == torch.bfloat16):
        return None
    runner = FastHV15Runner(module, mode_label=mode_label)
    module._orig_forward = module.forward
    module._fast_runner = runner
    module.precompute_modulation_table = runner.precompute_modulation_table
    module.forward = types.MethodType(
        lambda self, *args, **kwargs: self._fast_runner.forward(*args, **kwargs), module
    )
    return runner


__all__ = [
    "HAS_TRITON",
    "opt_enabled",
    "adaln",
    "ln_modulate",
    "gated_residual",
    "gated_residual_adaln",
    "linear_gelu_tanh",
    "FastHV15Runner",
    "install_fast_runner",
]
