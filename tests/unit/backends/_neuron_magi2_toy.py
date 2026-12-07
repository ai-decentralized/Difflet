"""A tiny Qwen3.5 language model for the MAGI-2 neuron text-encoder tests, and their gloo worker
(not a test module).

8 layers in Qwen3.5's pattern (three Gated DeltaNet layers, then one gated full-attention layer),
saved under MAGI-2's checkpoint keys (``model.language_model.*``) with the text config the
application reads. The application runs the first ``TE_LAYERS`` = 6 layers, transformers'
``hidden_states[-3]`` (MAGI-2's feature) of the 8.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

TE_LAYERS = 6
TEXT_CONFIG = dict(
    vocab_size=512,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=8,
    layer_types=["linear_attention"] * 3 + ["full_attention"]
    + ["linear_attention"] * 3 + ["full_attention"],
    rms_norm_eps=1e-6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    hidden_act="silu",
    attention_bias=False,
    attn_output_gate=True,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=6,
    rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default",
                     "rope_theta": 10000000, "partial_rotary_factor": 0.25},
)


def _reference_model():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    config = Qwen3_5TextConfig(**TEXT_CONFIG)
    config._attn_implementation = "eager"
    return Qwen3_5TextModel(config).eval()


def write_tiny_qwen35(root) -> Path:
    """Random weights (fp32, std 0.2; A_log and dt_bias as in a trained model's range), saved
    as MAGI-2's ``text_encoder`` directory (keys ``model.language_model.*``, one shard plus an
    index, ``config.json`` with ``text_config``)."""
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = _reference_model()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("A_log"):
                param.uniform_(-1.0, 1.0)
            elif name.endswith("dt_bias"):
                param.uniform_(-1.0, 1.0)
            else:
                param.normal_(0.0, 0.2)
    out = Path(root) / "text_encoder"
    out.mkdir(parents=True, exist_ok=True)
    state = {f"model.language_model.{k}": v.contiguous() for k, v in model.state_dict().items()}
    state["lm_head.weight"] = torch.zeros(4, 4)  # skipped on purpose by the application
    save_file(state, str(out / "model-00001-of-00001.safetensors"))
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in state}}))
    (out / "config.json").write_text(json.dumps({"model_type": "qwen3_5",
                                                 "text_config": TEXT_CONFIG}))
    torch.save(model.state_dict(), out / "reference_state.pt")
    return out


def te_ids(n: int, seed: int = 2) -> torch.Tensor:
    return torch.randint(1, TEXT_CONFIG["vocab_size"], (1, n),
                         generator=torch.Generator().manual_seed(seed))


def te_reference(encoder_dir, ids: torch.Tensor) -> torch.Tensor:
    """transformers' ``hidden_states[-3]`` (fp32, unpadded prompt)."""
    model = _reference_model()
    model.load_state_dict(torch.load(Path(encoder_dir) / "reference_state.pt"))
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-3]


def te_worker(rank: int, world_size: int, encoder_dir: str, exec_mode: str,
              lengths: tuple[int, ...]) -> dict:
    from difflet.backends.neuron.core.application_base import TorchNeuronApplicationBase
    from difflet.backends.neuron.magi2.text_encoder import NeuronMagi2TextEncoderApplication
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    app = NeuronMagi2TextEncoderApplication(
        model_path=encoder_dir, num_layers=TE_LAYERS, buckets=(64, 128),
        parallel=DiffletParallelConfig(tp_degree=world_size),
        dtype=torch.float32, exec_mode=exec_mode, device="cpu",
    )
    torch._dynamo.reset()
    TorchNeuronApplicationBase.load(app)  # the tiny snapshot has no tokenizer
    hidden = {n: app.encode_ids(te_ids(n)).tolist() for n in lengths}
    return {"hidden": hidden, "report": app.load_report,
            "layers": [layer.layer_type for layer in app.module.stage.layers],
            "vocab_rows": app.module.entry[0].rows, "blocks": app.compiled_blocks}


# --- sampler step over a cfg pair --------------------------------------------------------------

STEP_VIDEO_SHAPE = (2, 3, 4)  # 24 video tokens


def step_layouts():
    """cond / uncond layouts of the tiny case (different text lengths, as at 540p: 8 vs 429)."""
    from difflet.models.magi2.layout import Magi2RowLayout

    return (Magi2RowLayout(video=24, audio=5, text=3, rows=20, cp=2),
            Magi2RowLayout(video=24, audio=5, text=9, rows=20, cp=2))


def step_inputs(steps: int):
    gen = torch.Generator().manual_seed(3)
    video, audio = torch.randn(1, 48, *STEP_VIDEO_SHAPE, generator=gen), torch.randn(1, 5, 64, generator=gen)
    vels = [[(torch.randn(1, 48, *STEP_VIDEO_SHAPE, generator=gen), torch.randn(1, 5, 64, generator=gen))
             for _ in range(2)] for _ in range(steps)]  # [step][branch] -> (video v, audio v)
    return video, audio, vels


def step_worker(rank: int, world_size: int, exec_mode: str, steps: int) -> list:
    """4 ranks = cfg 2 x cp 2 (rank = c + 2 * branch); returns this rank's x rows after each step."""
    import torch.distributed as dist

    from difflet.backends.neuron.magi2.step import Magi2SamplerStep
    from difflet.models.magi2.unipc import FlowUniPCTable

    groups = [dist.new_group([c, c + 2]) for c in range(2)]
    c, branch = rank % 2, rank // 2
    layouts = step_layouts()
    video, audio, vels = step_inputs(steps)
    table = FlowUniPCTable.build(100, shift=7.0)
    x = layouts[branch].pack(video, audio)[c]
    last, m1, m2 = (torch.zeros_like(x) for _ in range(3))
    seg = layouts[branch].seg(c)
    step = Magi2SamplerStep(groups[c])
    if exec_mode == "compile":
        torch._dynamo.reset()
        step = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=False)
    out = []
    for i in range(steps):
        v = layouts[branch].pack(*vels[i][branch])[c]
        v[seg[0, 2]:] = float("nan")  # text and pad rows of the DiT output are ignored
        x, last, m1, m2 = step(x, last, m1, m2, v, seg, table.coeffs[i])
        out.append(x.tolist())
    return out


# --- row-parallel TurboVAE decoder --------------------------------------------------------------

def tiny_turbo_decoder():
    from difflet.models.magi2.turbo_vae import TurboDecoder3d

    torch.manual_seed(5)
    dec = TurboDecoder3d(latent_channels=4, out_channels=3, block_out_channels=(8, 8, 16, 16),
                         layers_per_block=(1, 1, 1, 1, 1), spatio_temporal_scaling=(False, True, True, True),
                         spatio_only=(False, True, False, False), patch_size=2)
    with torch.no_grad():
        for p in dec.parameters():
            p.normal_(0.0, 0.3)
    return dec.eval()


def tiny_turbo_latent():
    return torch.randn(1, 4, 3, 8, 6, generator=torch.Generator().manual_seed(6))


def turbo_rows_worker(rank: int, world_size: int, exec_mode: str) -> list:
    """Each rank decodes latent rows [rank * h, (rank + 1) * h) with the halo exchange."""
    import torch.distributed as dist

    from difflet.backends.neuron.magi2.halo import RowHalo
    from difflet.models.magi2.turbo_vae import set_row_halo

    dec = tiny_turbo_decoder()
    z = tiny_turbo_latent()
    rows = z.shape[3] // world_size
    assert set_row_halo(dec, RowHalo(dist.group.WORLD, world_size, rank, "cpu")) > 0
    run = dec
    if exec_mode == "compile":
        torch._dynamo.reset()
        run = torch.compile(dec, backend="aot_eager", fullgraph=True, dynamic=False)
    with torch.no_grad():
        out = [run(z[:, :, :, rank * rows:(rank + 1) * rows], is_first_chunk=first).tolist()
               for first in (True, False)]
    return out


class Magi2StubDiT:
    """Test double for the DiT: the perfect x0 predictor of fixed target latents, ``v = (x - target) / sigma_i`` on the
    video and audio rows (0 elsewhere), the same on both branches. The sampler then lands on the target, so the decoded
    video is the target's decode: an end-to-end check of the sampler, the latent gather, the decoders and the mux."""

    def __init__(self, video_target, audio_target, table, device) -> None:
        self.video_target, self.audio_target = video_target, audio_target
        self.sigmas = table.sigmas.to(device)
        self.device = torch.device(device)
        self.target = None

    def prepare(self, context, layout, rank: int) -> None:
        del context
        self.target = layout.pack(self.video_target, self.audio_target)[rank % layout.cp].to(self.device)

    def __call__(self, x, timestep, step: int):
        del timestep
        return (x - self.target) / self.sigmas[step]


#: ``video.pt,audio.pt`` for ``create_stub_dit`` (each with a ``latent`` entry).
STUB_LATENTS_ENV = "DIFFLET_MAGI2_STUB_LATENTS"


def create_stub_dit(model_path, parallel, device) -> Magi2StubDiT:
    """A DiT factory (``DIFFLET_MAGI2_DIT=tests.unit.backends._neuron_magi2_toy:create_stub_dit``): the stub aiming at
    the latents ``$DIFFLET_MAGI2_STUB_LATENTS`` names."""
    import os

    from difflet.models.magi2.unipc import FlowUniPCTable

    del model_path, parallel
    paths = [p for p in os.environ.get(STUB_LATENTS_ENV, "").split(",") if p]
    if len(paths) != 2:
        raise ValueError(f"{STUB_LATENTS_ENV} must name 'video.pt,audio.pt' (each with a 'latent')")
    video, audio = (torch.load(p, map_location="cpu")["latent"] for p in paths)
    return Magi2StubDiT(video, audio, FlowUniPCTable.build(100, shift=7.0), device)


# --- end-to-end pipeline with a stub DiT ------------------------------------------------------

PIPE_VIDEO_SHAPE = (1, 48, 2, 4, 3)  # 24 video tokens, 4 latent rows (one per rank at world 4)
PIPE_AUDIO_SHAPE = (1, 5, 64)
PIPE_TEXT = (3, 9)  # cond / uncond text lengths


def pipe_targets():
    """Target latents with |value| in [0.5, 1.5): their signs survive fp32 sampler rounding."""
    gen = torch.Generator().manual_seed(11)

    def away(shape):
        mag = torch.rand(*shape, generator=gen) + 0.5
        return torch.where(torch.rand(*shape, generator=gen) < 0.5, -mag, mag)

    return away(PIPE_VIDEO_SHAPE), away(PIPE_AUDIO_SHAPE)


def pipe_frames(latent: torch.Tensor) -> torch.Tensor:
    """The fake video decoder: ``[1, 48, T, h, W]`` -> uint8 ``[T, h, W, 3]`` (sign of channels 0-2)."""
    return ((latent[0, :3] > 0).to(torch.uint8) * 255).permute(1, 2, 3, 0).contiguous()


def pipe_raw_audio(latent: torch.Tensor) -> torch.Tensor:
    """The fake audio decoder: ``[1, T, 64]`` -> ``[32 T, 2]``."""
    return latent[0].reshape(-1, 2).float()


class _PipeText:
    def encode_pair(self, prompt, negative=None):
        del prompt, negative
        return torch.ones(1, PIPE_TEXT[0], 8), torch.full((1, PIPE_TEXT[1], 8), 2.0)


class _PipeDecoders:
    audio_rank = 0

    def __init__(self, rank: int, world: int) -> None:
        self.rank, self.world = rank, world

    def decode_video(self, latent):
        per = latent.shape[3] // self.world
        return pipe_frames(latent[:, :, :, self.rank * per:(self.rank + 1) * per])

    def decode_audio(self, latent):
        return pipe_raw_audio(latent)


def pipeline_worker(rank: int, world_size: int, exec_mode: str, steps: int) -> dict:
    """4 ranks = cfg 2 x cp 2; ``Magi2NeuronPipeline.generate`` with fake text / decoders and the
    stub DiT on the CPU. Returns the final latents' error and (rank 0) the frames and audio."""
    import torch.distributed as dist

    from difflet.backends.neuron.magi2.pipeline import Magi2NeuronPipeline

    cfg_groups = [dist.new_group([c, c + 2]) for c in range(2)]
    cp_groups = [dist.new_group([2 * b, 2 * b + 1]) for b in range(2)]
    c, branch = rank % 2, rank // 2
    video, audio = pipe_targets()
    pipe = Magi2NeuronPipeline("unused", parallel=None, exec_mode=exec_mode, steps=steps, device="cpu",
                               video_shape=PIPE_VIDEO_SHAPE, audio_shape=PIPE_AUDIO_SHAPE, rows=20, cp=2)
    pipe.dit = Magi2StubDiT(video, audio, pipe.table, "cpu")
    pipe.text, pipe.decoders = _PipeText(), _PipeDecoders(rank, world_size)
    if exec_mode == "compile":
        torch._dynamo.reset()
    pipe.load_sampler(cfg_groups[c], cp_groups[branch])
    times = [pipe.generate("a prompt", seed=7) for _ in range(2)]
    got_v, got_a = pipe.last_latents
    out = {"video_err": float((got_v - video).abs().max()), "audio_err": float((got_a - audio).abs().max()),
           "text_lengths": list(times[-1]["text_lengths"]), "keys": sorted(times[-1])}
    if rank == 0:
        out["frames"] = pipe.last_frames.numpy()
        out["audio"] = pipe.last_audio.numpy()
    return out
