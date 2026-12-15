"""LTX-2.0 audiovisual inference on the generic GPU flow."""

from difflet.models.ltx_2.defaults import (
    LTX_2_DEFAULT_HEIGHT,
    LTX_2_DEFAULT_NUM_FRAMES,
    LTX_2_DEFAULT_TEXT_SEQ_LEN,
    LTX_2_DEFAULT_WIDTH,
)
from difflet.models.spec import ModelSpec, PromptBudget

# The probe-free fixed cadence runs around the DiT adapter; the modes that need a calibration
# file or a per-step signal do not run on the GPU flow.
_TEACACHE = "(only --teacache-cadence runs here)"

SPEC = ModelSpec(
    model_type="ltx_2",
    display_name="LTX-2",
    short_name="ltx2",
    cli_model_ids=("Lightricks/LTX-2",),
    served_checkpoint_ids=("Lightricks/LTX-2",),
    output="video",
    default_height=LTX_2_DEFAULT_HEIGHT,
    default_width=LTX_2_DEFAULT_WIDTH,
    default_num_frames=LTX_2_DEFAULT_NUM_FRAMES,
    default_steps=40,
    guidance="cfg",
    default_guidance_scale=4.0,
    default_fps=24,
    accepts_cfg_parallel=True,
    # The degrees that divide both streams' 32 attention heads and their feed-forward columns.
    tp_degrees=(2, 4, 8),
    tp_beside_cfg_parallel=True,
    accepts_negative_prompt=True,
    refused_cli_flags=(
        ("guidance_scale_2", "--guidance-scale-2 (LTX-2 has one joint transformer)"),
        ("true_cfg_scale", "--true-cfg-scale (use --guidance-scale for LTX-2 true CFG)"),
        ("dual_expert", "--dual-expert (LTX-2 has one joint transformer)"),
        ("device_vae", "--device-vae (Neuron decoder placement)"),
        ("vae_in_process", "--vae-in-process (Neuron decoder placement)"),
        ("vae_dtype", "--vae-dtype (separate decoder precision)"),
        ("vae_exec_mode", "--vae-exec-mode (Neuron decoder execution)"),
        ("host_text_encoder", "--host-text-encoder (host text encoder placement)"),
        ("text_encoder_dtype", "--text-encoder-dtype (separate text encoder precision)"),
        ("device_text_encoder", "--device-text-encoder (Neuron text encoder placement)"),
        ("exec_mode", "--exec-mode (use --torch-compile for the GPU DiT)"),
        ("tp_reduce_dtype", "--tp-reduce-dtype (the GPU's tensor-parallel sums run in BF16)"),
        ("shapes", "--shapes (bucketed request shapes)"),
        ("teacache_speedup", f"--teacache-speedup {_TEACACHE}"),
        ("teacache_online_delta", f"--teacache-online-delta {_TEACACHE}"),
        ("teacache_calibration", f"--teacache-calibration {_TEACACHE}"),
        ("taef1", "--taef1 / --taef1-path (tiny VAE decoder)"),
        ("taef1_path", "--taef1 / --taef1-path (tiny VAE decoder)"),
        ("host_vae", "--host-vae (the VAE already runs in-process on the GPU)"),
    ),
    forwarded_cli_flags=("torch_compile", "teacache_cadence"),
    refused_serving_options=(
        ("teacache_speedup", "--teacache-speedup (adaptive TeaCache)"),
        ("host_vae", "--host-vae (the VAE already runs on the GPU)"),
    ),
    refused_video_fields=(
        ("guidance_scale_2", "LTX-2 uses one joint transformer; use guidance_scale"),
        ("boundary_ratio", "LTX-2 uses one joint transformer"),
        ("flow_shift", "the scheduler shift is the checkpoint's"),
        ("true_cfg_scale", "LTX-2 already uses true CFG; use guidance_scale"),
    ),
    refused_application_kwargs=(
        "shapes",
        "taef1",
        "taef1_path",
        "host_vae",
        "sp_enabled",
        "teacache_speedup",
        "teacache_calibration",
        "teacache_calibration_path",
        "teacache_online_delta_alpha",
        "teacache_fused",
    ),
    refused_application_kwargs_reason=(
        "one resident shape; of TeaCache, only the fixed teacache_cadence runs; no TAEF1, host "
        "VAE or SP"
    ),
    prompt_budgets=(
        PromptBudget(
            tokenizer_subdir="tokenizer",
            max_tokens=LTX_2_DEFAULT_TEXT_SEQ_LEN,
            too_long="LTX-2 {name} exceeds Gemma's 1024 tokens",
            applies_to_negative_prompt=True,
        ),
    ),
    application="difflet.backends.cuda.ltx_2.application:CudaLtx2Application",
)
