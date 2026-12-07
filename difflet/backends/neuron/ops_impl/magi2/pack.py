"""Pack MAGI-2 preview checkpoint tensors into the giga kernel's layouts (giga_contract.md section 6).

Host side (torch, CPU). ``Ckpt(dir).get(name)`` reads one tensor of the safetensors checkpoint; ``pack_glue``
returns the giga kernel's tensors for a list of checkpoint layers (in kernel order).
"""
from __future__ import annotations

import json
import os

import torch

from .giga_cfg import Magi2GigaCfg

P = 128


class Ckpt:
    """Lazy reader of a sharded safetensors checkpoint (``model.safetensors.index.json``)."""

    def __init__(self, root: str):
        from safetensors import safe_open

        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._open = safe_open
        self._files: dict[str, object] = {}

    def get(self, name: str) -> torch.Tensor:
        fn = self.weight_map[name]
        if fn not in self._files:
            self._files[fn] = self._open(os.path.join(self.root, fn), framework="pt")
        return self._files[fn].get_tensor(name)

    def get_slice(self, name: str):
        """safetensors slice handle of ``name`` (``[lo:hi]`` reads only those rows)."""
        fn = self.weight_map[name]
        if fn not in self._files:
            self._files[fn] = self._open(os.path.join(self.root, fn), framework="pt")
        return self._files[fn].get_slice(name)


def split_hi_lo(w: torch.Tensor) -> torch.Tensor:
    """fp32 -> [2, ...] bf16 (hi, lo) with hi + lo ~ w (16 mantissa bits)."""
    w = w.float()
    hi = w.bfloat16()
    lo = (w - hi.float()).bfloat16()
    return torch.stack([hi, lo])


def split_hi_mid_lo(w: torch.Tensor) -> torch.Tensor:
    """fp32 -> [3, ...] bf16 (hi, mid, lo) with hi + mid + lo = w to fp32 precision (24 mantissa bits)."""
    w = w.float()
    hi = w.bfloat16()
    r = w - hi.float()
    mid = r.bfloat16()
    lo = (r - mid.float()).bfloat16()
    return torch.stack([hi, mid, lo])


def _per_modality(t: torch.Tensor, width: int) -> list[torch.Tensor]:
    """A MultiModalityRMSNorm weight [M * width] -> 3 per-modality rows (MoE layers: the single row 3 times)."""
    t = t.float()
    m = t.numel() // width
    rows = [t[i * width:(i + 1) * width] for i in range(m)]
    return rows * 3 if m == 1 else rows


def kmajor_chunks(w_t: torch.Tensor) -> torch.Tensor:
    """[K, N] -> [P, K // P, N] with k = P j + p (the SBUF layout of a K-major moving operand)."""
    K, N = w_t.shape
    return w_t.reshape(K // P, P, N).permute(1, 0, 2).contiguous()


def pack_glue(cfg: Magi2GigaCfg, ck: Ckpt, layers: list[int]) -> dict[str, torch.Tensor]:
    """Glue tensors of checkpoint ``layers`` (kernel layer i = checkpoint layer layers[i])."""
    H, W, nc, ns = cfg.H, cfg.W, cfg.n_coef, cfg.n_streams
    assert len(layers) == cfg.n_layers
    s = cfg.mhc_scale
    phi = torch.zeros(cfg.n_layers, 2, P, W // P, 3 * 2 * nc, dtype=torch.bfloat16)
    coef = torch.zeros(cfg.n_layers, 2, 32, dtype=torch.float32)
    attn_gain = torch.zeros(cfg.n_layers, 4, H, dtype=torch.float32)
    mlp_gain = torch.zeros(cfg.n_layers, 4, H, dtype=torch.float32)
    for i, l in enumerate(layers):
        pre = f"block.layers.{l}."
        norm = _per_modality(ck.get(pre + "mhc_norm.weight"), W)
        for b, br in enumerate(("attn", "mlp")):
            ph = ck.get(pre + f"mhc_phi_fused_{br}").float()                         # [W, nc]
            for m in range(3):
                pm = (norm[m] + 1.0)[:, None] * ph                                     # fp32, as the reference
                hl = split_hi_lo(pm)                                                   # [2, W, nc]
                phi[i, b, :, :, 2 * m * nc:(2 * m + 1) * nc] = kmajor_chunks(hl[0])
                phi[i, b, :, :, (2 * m + 1) * nc:(2 * m + 2) * nc] = kmajor_chunks(hl[1])
            for k, c in enumerate(("pre", "post", "res")):
                coef[i, b, k] = (ck.get(pre + f"mhc_alpha_{c}_{br}").float() * s)[0]
            coef[i, b, 4:8] = ck.get(pre + f"mhc_bias_pre_{br}").float()
            coef[i, b, 8:12] = ck.get(pre + f"mhc_bias_post_{br}").float()
            coef[i, b, 12:12 + ns * ns] = ck.get(pre + f"mhc_bias_res_{br}").float().reshape(-1)
        for m, row in enumerate(_per_modality(ck.get(pre + "attention.pre_norm.weight"), H)):
            attn_gain[i, m] = row + 1.0
        for m, row in enumerate(_per_modality(ck.get(pre + "mlp.pre_norm.weight"), H)):
            mlp_gain[i, m] = row + 1.0
    out = {"mhc_phi": phi, "mhc_coef": coef, "attn_gain": attn_gain, "mlp_gain": mlp_gain}
    for key, name, ch in (("v", "video", cfg.video_ch), ("a", "audio", cfg.audio_ch)):
        w = ck.get(f"pre_adapter.{name}_embedder.weight").float()                      # [W, ch]
        b = ck.get(f"pre_adapter.{name}_embedder.bias").float()                        # [W]
        out[f"emb_{key}"] = split_hi_lo(w.t().contiguous())                            # [2, ch, W]
        out[f"emb_{key}b"] = split_hi_lo(b[None, :])                                   # [2, 1, W]
    head = torch.zeros(P, W // P, 4 * 64, dtype=torch.bfloat16)
    for m, (name, ch) in enumerate((("video", cfg.video_ch), ("audio", cfg.audio_ch))):
        g = ck.get(f"post_adapter.final_norm_{name}.weight").float() + 1.0            # [W]
        w = ck.get(f"post_adapter.final_linear_{name}.weight").float()                 # [ch, W]
        wt = torch.zeros(W, 64)
        wt[:, :ch] = g[:, None] * w.t()
        hl = split_hi_lo(wt)
        head[:, :, 2 * m * 64:(2 * m + 1) * 64] = kmajor_chunks(hl[0])
        head[:, :, (2 * m + 1) * 64:(2 * m + 2) * 64] = kmajor_chunks(hl[1])
    out["head_w"] = head
    return out


def text_embed_rows(ck: Ckpt, txt: torch.Tensor) -> torch.Tensor:
    """Reference text pre-adapter rows: bf16(fp32 Linear(txt)) [n, W] (the once-per-request x0_text part)."""
    w = ck.get("pre_adapter.text_embedder.weight").float()
    b = ck.get("pre_adapter.text_embedder.bias").float()
    return torch.nn.functional.linear(txt.float(), w, b).bfloat16()


def pack_text(cfg: Magi2GigaCfg, ck: Ckpt, c: int) -> dict[str, torch.Tensor]:
    """Text pre-adapter slice of CP index ``c`` (text_rows.py): w_txt [P, 5120 / P, 3, Wc] bf16 = hi / mid / lo of
    text_embedder.weight^T[:, c Wc:(c + 1) Wc] (K-major), b_txt [1, Wc] fp32."""
    wc = cfg.txt_cols
    w = ck.get("pre_adapter.text_embedder.weight").float()[c * wc:(c + 1) * wc]       # [Wc, 5120]
    b = ck.get("pre_adapter.text_embedder.bias").float()[c * wc:(c + 1) * wc]
    parts = split_hi_mid_lo(w.t().contiguous())                                       # [3, 5120, Wc]
    w_txt = torch.stack([kmajor_chunks(parts[i]) for i in range(3)], 2).contiguous()  # [P, 40, 3, Wc]
    return {"w_txt": w_txt, "b_txt": b[None, :].contiguous()}


def pack_dense_mlp(cfg: Magi2GigaCfg, ck: Ckpt, layers: list[int]) -> dict[str, torch.Tensor]:
    """Dense SwiGLU7 MLP slots 3d + m of the dense ``layers`` (checkpoint ids, in dense order d):
    dmlp_wug [3 n_dense, H, 2F] bf16 = up_gate_proj^T with columns de-interleaved to [gate F | up F]
    (gate = checkpoint rows ::2, up = 1::2), dmlp_wd [3 n_dense, F, H] bf16 = down_proj^T."""
    H, F = cfg.H, cfg.ffn_dense
    wug = torch.empty(3 * len(layers), H, 2 * F, dtype=torch.bfloat16)
    wd = torch.empty(3 * len(layers), F, H, dtype=torch.bfloat16)
    for d, l in enumerate(layers):
        ug = ck.get(f"block.layers.{l}.mlp.up_gate_proj.weight")          # [3 * 2F, H]
        dn = ck.get(f"block.layers.{l}.mlp.down_proj.weight")             # [3 * H, F]
        for m in range(3):
            blk = ug[m * 2 * F:(m + 1) * 2 * F]
            wug[3 * d + m] = torch.cat([blk[0::2], blk[1::2]], 0).t()
            wd[3 * d + m] = dn[m * H:(m + 1) * H].t()
    return {"dmlp_wug": wug, "dmlp_wd": wd}
