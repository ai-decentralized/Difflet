"""MAGI-2 preview DiT on the neuron device: the giga kernel's per-rank host wrapper.

The pipeline's DiT protocol (difflet/backends/neuron/magi2/pipeline.py):

- ``prepare(context [1, n, 5120] bf16 on the device, layout, rank)`` once per request: this rank's runtime
  tables (seg, row_mod, txt_idx; giga_cfg.rank_tables), its rope rows, and the branch's text rows on the device
  (``magi2_text_rows``: each CP rank embeds a column slice and the slices are all-gathered in the kernel);
- ``__call__(x [S, 64] fp32, timestep (t / 1000, 0-d fp32), step) -> v [S, 64] fp32``: one giga-kernel launch.

The time-embedding rows of a step come from a table built on the host from the schedule's fp32 t / 1000 values
(``set_timesteps``; exactly the reference's fp32 sinusoid, a constant of the schedule); without it, the
step's row is built from ``timestep`` on its first use (one device-to-host read per step index).

Weights are packed per rank straight from the checkpoint (giga_contract.md section 6) and uploaded once; the
MoE layers run the MoE block (expert parallel over all ranks: each rank holds its own experts).
``layers`` (checkpoint layer ids, default all 40) runs a truncated model for parity checks; ``debug_x`` makes the
call return (v, X) with X the final residual [S, 4 H] bf16; ``skip`` leaves blocks out (profiling only).
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

from . import giga_cfg as gc
from . import tables
from .giga_cfg import BranchLayout, Magi2GigaCfg
from ..magi2_moe_block import MOE_WEIGHTS

FULL_DENSE = (0, 1, 38, 39)

#: giga-kernel tensor arguments after the per-step / per-request ones, in signature order
WEIGHT_ARGS = ("emb_v", "emb_vb", "emb_a", "emb_ab", "mhc_phi", "mhc_coef", "attn_gain", "mlp_gain", "head_w",
               "attn_wqkv", "attn_wg", "attn_wo", "attn_qgain", "attn_kgain", "attn_sink", "attn_shift",
               "dmlp_wug", "dmlp_wd") + MOE_WEIGHTS
FP32_ARGS = {"mhc_coef", "attn_gain", "mlp_gain", "attn_qgain", "attn_kgain", "attn_sink", "attn_shift", "b_txt"}

_OPS: dict[str, tuple] = {}


def _lnc() -> int:
    try:
        from torch_neuronx.neuron_dynamo_backend.decompositions import get_logical_neuron_cores

        return int(get_logical_neuron_cores())
    except ImportError:
        return 1


def load_ops(cfg_name: str, skip: str = "", debug_x: bool = False):
    """(giga_op, text_op) for ``cfg_name``, registered once as ``difflet_neuron::magi2_giga_<cfg>[...]`` and
    ``difflet_neuron::magi2_text_rows_<cfg>`` (the static config is part of the op name)."""
    key = (cfg_name, skip, debug_x)
    if key in _OPS:
        return _OPS[key]
    from torch_neuronx import wrap_nki
    from torch_neuronx.nki_hop import nki_op

    from .giga import CFGS, magi2_giga_step
    from .text_rows import magi2_text_rows

    cfg = CFGS[cfg_name]
    giga_k, text_k = wrap_nki(magi2_giga_step), wrap_nki(magi2_text_rows)  # traceable; [grid] = LNC launch
    tag = cfg_name.replace("-", "_")
    gtag = tag + ("_skip_" + skip.replace(",", "_") if skip else "") + ("_dbg" if debug_x else "")

    def giga_fake(x_tok, *rest):
        v = torch.empty((cfg.S, 64), dtype=torch.float32, device=x_tok.device)
        if debug_x:
            return v, torch.empty((cfg.S, cfg.W), dtype=torch.bfloat16, device=x_tok.device)
        return v

    def giga_impl(x_tok, temb4, x0g, txt_idx, rope, seg, row_mod, ltab, emb_v, emb_vb, emb_a, emb_ab, mhc_phi,
                  mhc_coef, attn_gain, mlp_gain, head_w, attn_wqkv, attn_wg, attn_wo, attn_qgain, attn_kgain,
                  attn_sink, attn_shift, dmlp_wug, dmlp_wd, moe_wsplit, moe_wmerge, moe_router, moe_bias, moe_wg,
                  moe_wu, moe_wdn, moe_sh_w1, moe_sh_w2, moe_msh_w1, moe_msh_w2, moe_place):
        return giga_k[(_lnc(),)](
            x_tok, temb4, x0g, txt_idx, rope, seg, row_mod, ltab, emb_v, emb_vb, emb_a, emb_ab, mhc_phi,
            mhc_coef, attn_gain, mlp_gain, head_w, attn_wqkv, attn_wg, attn_wo, attn_qgain, attn_kgain,
            attn_sink, attn_shift, dmlp_wug, dmlp_wd, moe_wsplit, moe_wmerge, moe_router, moe_bias, moe_wg,
            moe_wu, moe_wdn, moe_sh_w1, moe_sh_w2, moe_msh_w1, moe_msh_w2, moe_place, cfg_name=cfg_name,
            rolled=True, debug_x=debug_x, skip=skip)

    if debug_x:
        @nki_op(f"difflet_neuron::magi2_giga_{gtag}", mutates_args={}, fake_fn=giga_fake)
        def giga(x_tok: torch.Tensor, temb4: torch.Tensor, x0g: torch.Tensor, txt_idx: torch.Tensor,
                 rope: torch.Tensor, seg: torch.Tensor, row_mod: torch.Tensor, ltab: torch.Tensor,
                 emb_v: torch.Tensor, emb_vb: torch.Tensor, emb_a: torch.Tensor, emb_ab: torch.Tensor,
                 mhc_phi: torch.Tensor, mhc_coef: torch.Tensor, attn_gain: torch.Tensor, mlp_gain: torch.Tensor,
                 head_w: torch.Tensor, attn_wqkv: torch.Tensor, attn_wg: torch.Tensor, attn_wo: torch.Tensor,
                 attn_qgain: torch.Tensor, attn_kgain: torch.Tensor, attn_sink: torch.Tensor,
                 attn_shift: torch.Tensor, dmlp_wug: torch.Tensor, dmlp_wd: torch.Tensor,
                 moe_wsplit: torch.Tensor, moe_wmerge: torch.Tensor, moe_router: torch.Tensor,
                 moe_bias: torch.Tensor, moe_wg: torch.Tensor, moe_wu: torch.Tensor, moe_wdn: torch.Tensor,
                 moe_sh_w1: torch.Tensor, moe_sh_w2: torch.Tensor, moe_msh_w1: torch.Tensor,
                 moe_msh_w2: torch.Tensor, moe_place: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return giga_impl(x_tok, temb4, x0g, txt_idx, rope, seg, row_mod, ltab, emb_v, emb_vb, emb_a, emb_ab,
                             mhc_phi, mhc_coef, attn_gain, mlp_gain, head_w, attn_wqkv, attn_wg, attn_wo,
                             attn_qgain, attn_kgain, attn_sink, attn_shift, dmlp_wug, dmlp_wd, moe_wsplit,
                             moe_wmerge, moe_router, moe_bias, moe_wg, moe_wu, moe_wdn, moe_sh_w1, moe_sh_w2,
                             moe_msh_w1, moe_msh_w2, moe_place)
    else:
        @nki_op(f"difflet_neuron::magi2_giga_{gtag}", mutates_args={}, fake_fn=giga_fake)
        def giga(x_tok: torch.Tensor, temb4: torch.Tensor, x0g: torch.Tensor, txt_idx: torch.Tensor,
                 rope: torch.Tensor, seg: torch.Tensor, row_mod: torch.Tensor, ltab: torch.Tensor,
                 emb_v: torch.Tensor, emb_vb: torch.Tensor, emb_a: torch.Tensor, emb_ab: torch.Tensor,
                 mhc_phi: torch.Tensor, mhc_coef: torch.Tensor, attn_gain: torch.Tensor, mlp_gain: torch.Tensor,
                 head_w: torch.Tensor, attn_wqkv: torch.Tensor, attn_wg: torch.Tensor, attn_wo: torch.Tensor,
                 attn_qgain: torch.Tensor, attn_kgain: torch.Tensor, attn_sink: torch.Tensor,
                 attn_shift: torch.Tensor, dmlp_wug: torch.Tensor, dmlp_wd: torch.Tensor,
                 moe_wsplit: torch.Tensor, moe_wmerge: torch.Tensor, moe_router: torch.Tensor,
                 moe_bias: torch.Tensor, moe_wg: torch.Tensor, moe_wu: torch.Tensor, moe_wdn: torch.Tensor,
                 moe_sh_w1: torch.Tensor, moe_sh_w2: torch.Tensor, moe_msh_w1: torch.Tensor,
                 moe_msh_w2: torch.Tensor, moe_place: torch.Tensor) -> torch.Tensor:
            return giga_impl(x_tok, temb4, x0g, txt_idx, rope, seg, row_mod, ltab, emb_v, emb_vb, emb_a, emb_ab,
                             mhc_phi, mhc_coef, attn_gain, mlp_gain, head_w, attn_wqkv, attn_wg, attn_wo,
                             attn_qgain, attn_kgain, attn_sink, attn_shift, dmlp_wug, dmlp_wd, moe_wsplit,
                             moe_wmerge, moe_router, moe_bias, moe_wg, moe_wu, moe_wdn, moe_sh_w1, moe_sh_w2,
                             moe_msh_w1, moe_msh_w2, moe_place)

    if ("text", cfg_name) not in _OPS:
        def text_fake(ctx, *rest):
            rows = cfg.text_max * (cfg.cp if cfg.cp > 1 else 1)
            return torch.empty((rows, cfg.txt_cols), dtype=torch.bfloat16, device=ctx.device)

        @nki_op(f"difflet_neuron::magi2_text_rows_{tag}", mutates_args={}, fake_fn=text_fake)
        def text(ctx: torch.Tensor, tinfo: torch.Tensor, w_txt: torch.Tensor, b_txt: torch.Tensor) -> torch.Tensor:
            return text_k[(_lnc(),)](ctx, tinfo, w_txt, b_txt, cfg_name=cfg_name)

        _OPS[("text", cfg_name)] = text
    _OPS[key] = (giga, _OPS[("text", cfg_name)])
    return _OPS[key]


def attn_subset(attn: dict, layers: list[int], dense: tuple) -> dict:
    """The packed attention tensors (all 40 layers) restricted to checkpoint ``layers``: slots of the dense
    layers in ``dense`` order (3 each), then one per MoE layer (the giga_cfg.attn_slot numbering)."""
    from ..magi2_attn_pack import attn_slots

    slots = [s for l in dense for s in attn_slots(l)] + [attn_slots(l)[0] for l in layers if l not in dense]
    return {k: (v[layers] if k in ("attn_sink", "attn_shift") else v[slots]) for k, v in attn.items()}


class _GigaCall(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, *args):
        return self.op(*args)


class Magi2GigaDiT:
    """Per-rank DiT of the 32-rank pipeline (see module doc). ``checkpoint_root``: the MAGI-2 model directory
    (with ``preview/``) or the DiT checkpoint directory itself."""

    def __init__(self, checkpoint_root: str | Path, *, cfg_name: str = "540p", device: str = "neuron",
                 video_thw: tuple[int, int, int] = (32, 32, 56), n_audio: int = 250,
                 timesteps: torch.Tensor | None = None, exec_mode: str = "compile",
                 layers: list[int] | None = None, debug_x: bool = False, skip: str = ""):
        root = Path(checkpoint_root)
        self.ckpt_dir = root / "preview" if (root / "preview").is_dir() else root
        from .giga import CFGS

        self.cfg_name = cfg_name
        self.cfg: Magi2GigaCfg = CFGS[cfg_name]
        self.device = torch.device(device)
        self.video_thw, self.n_audio = tuple(video_thw), int(n_audio)
        self.exec_mode, self.debug_x, self.skip = exec_mode, debug_x, skip
        self.layers = list(range(40)) if layers is None else list(layers)
        dense = tuple(l for l in FULL_DENSE if l in self.layers)
        assert len(self.layers) == self.cfg.n_layers and self.cfg.dense_layers == tuple(
            self.layers.index(l) for l in dense), (self.layers, self.cfg)
        self._dense_ck = dense
        self.rank: int | None = None
        self.w: dict[str, torch.Tensor] = {}
        self.temb: torch.Tensor | None = None
        self._temb_rows: dict[int, torch.Tensor] = {}
        self._bands: torch.Tensor | None = None
        self._req: dict[str, torch.Tensor] = {}
        self.timings: dict[str, float] = {}
        if timesteps is not None:
            self.set_timesteps(timesteps)

    # ------------------------------------------------------------------ load

    def load(self, rank: int) -> None:
        """Pack this rank's weights from the checkpoint and upload them (once per process). Host copies are
        dropped part by part (the MoE experts are ~6.8 GB per rank, read as this rank's rows only)."""
        from .pack import Ckpt, pack_glue, pack_text
        from ...magi2.mlp.dense_kernels import pack_dense_mlp
        from ..magi2_attn_pack import pack_attn
        from ..magi2_moe_block import pack_mlp_experts, pack_mlp_shared

        cfg = self.cfg
        self.rank = int(rank)
        ck = Ckpt(str(self.ckpt_dir))
        t_pack = t_up = 0.0

        def upload(host: dict) -> None:
            nonlocal t_up
            t0 = time.perf_counter()
            for k, v in host.items():
                if v.is_floating_point():
                    v = v.float() if k in FP32_ARGS or k == "moe_bias" else v.to(torch.bfloat16)
                self.w[k] = v.contiguous().to(self.device)
            t_up += time.perf_counter() - t0

        t0 = time.perf_counter()
        host: dict[str, torch.Tensor] = {}
        host.update(pack_glue(cfg, ck, self.layers))
        attn = pack_attn(ck.get, cfg, self.rank)
        host.update(attn if self.layers == list(range(40)) else attn_subset(attn, self.layers, self._dense_ck))
        host.update(pack_dense_mlp(cfg, ck, list(self._dense_ck)))
        host.update(pack_text(cfg, ck, self.rank % cfg.cp))
        self._bands = ck.get("pre_adapter.rope.bands").float()
        t_pack += time.perf_counter() - t0
        upload(host)
        del host, attn
        moe_ck = [l for l in self.layers if l not in FULL_DENSE]
        if moe_ck:
            for part in ("shared", "experts"):
                t0 = time.perf_counter()
                host = pack_mlp_shared(cfg, ck, moe_ck) if part == "shared" else \
                    pack_mlp_experts(cfg, ck, moe_ck, self.rank)
                t_pack += time.perf_counter() - t0
                upload(host)
                del host
        else:  # no MoE layer: the kernel ignores these inputs
            for k in MOE_WEIGHTS:
                dt = torch.int32 if k == "moe_place" else torch.float32 if k == "moe_bias" else torch.bfloat16
                self.w[k] = torch.zeros(1, 1, dtype=dt, device=self.device)
        self.w["ltab"] = torch.from_numpy(gc.layer_table(cfg)).to(self.device)
        self.timings["pack_s"], self.timings["upload_s"] = t_pack, t_up
        giga, text = load_ops(self.cfg_name, self.skip, self.debug_x)
        call = _GigaCall(giga)
        if self.exec_mode == "compile":
            backend = "neuron" if self.device.type == "neuron" else "aot_eager"
            call = torch.compile(call, backend=backend, fullgraph=True, dynamic=False)
        self._giga, self._text = call, text

    # ------------------------------------------------------------------ schedule

    def set_timesteps(self, t_norm: torch.Tensor) -> None:
        """The schedule's fp32 t / 1000 values [steps]: the per-step time-embedding table [steps, 4, 64] bf16."""
        self.temb = tables.time_table(t_norm.detach().float().cpu()).to(self.device)

    def _temb4(self, timestep: torch.Tensor, step: int) -> torch.Tensor:
        if self.temb is not None:
            return self.temb[step]
        if step not in self._temb_rows:
            self._temb_rows[step] = tables.time_table(timestep.detach().float().cpu().reshape(1))[0].to(self.device)
        return self._temb_rows[step]

    # ------------------------------------------------------------------ request

    def prepare(self, context: torch.Tensor, layout, rank: int) -> None:
        """Per request: this rank's tables, rope rows and the branch's text rows (device kernel)."""
        cfg = self.cfg
        if self.rank is None:
            self.load(rank)
        assert rank == self.rank, (rank, self.rank)
        n = int(context.shape[1])
        if (layout.rows, layout.cp) != (cfg.S, cfg.cp) or layout.text != n:
            raise ValueError(f"layout {layout} does not match the kernel ({cfg.S} x {cfg.cp}) / text {n}")
        br = BranchLayout(int(layout.video), int(layout.audio), n)
        vt, vh, vw = self.video_thw
        assert br.video == vt * vh * vw and br.audio == self.n_audio, (br, self.video_thw, self.n_audio)
        t0 = time.perf_counter()
        tabs = gc.rank_tables(cfg, rank, br)
        rope = tables.rank_rope(cfg, tables.fourier_rope(tables.branch_coords(self.video_thw, br.audio, n),
                                                         self._bands), rank % cfg.cp)
        req = {k: torch.from_numpy(tabs[k]).to(self.device) for k in ("seg", "row_mod", "txt_idx")}
        req["rope"] = rope.to(self.device)
        ctx = torch.zeros(cfg.text_max, cfg.text_ch, dtype=torch.bfloat16, device=self.device)
        ctx[:n] = context[0].to(device=self.device, dtype=torch.bfloat16)
        tinfo = torch.from_numpy(gc.text_info(cfg, n)).to(self.device)
        req["x0g"] = self._text(ctx, tinfo, self.w["w_txt"], self.w["b_txt"])
        self._req = req
        self.timings["prepare_s"] = time.perf_counter() - t0

    def __call__(self, x: torch.Tensor, timestep: torch.Tensor, step: int) -> torch.Tensor:
        r, w = self._req, self.w
        return self._giga(x, self._temb4(timestep, step), r["x0g"], r["txt_idx"], r["rope"], r["seg"],
                          r["row_mod"], w["ltab"], *(w[k] for k in WEIGHT_ARGS))


__all__ = ["Magi2GigaDiT", "load_ops"]
