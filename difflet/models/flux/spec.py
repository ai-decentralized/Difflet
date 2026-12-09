"""Flux on the generic GPU flow."""

from difflet.models.spec import ModelSpec, PromptBudget

MAX_SEQUENCE_LENGTH = 512  # T5 prompt tokens (FluxPipeline's max_sequence_length)

# The probe-free fixed cadence runs around the DiT adapter; the modes that need a calibration
# file or a per-step signal do not run on the GPU flow.
_TEACACHE = "(only --teacache-cadence runs here)"

SPEC = ModelSpec(
    model_type="flux",
    display_name="Flux",
    short_name="flux",
    cli_model_ids=("black-forest-labs/FLUX.1-dev", "black-forest-labs/FLUX.1-schnell"),
    served_checkpoint_ids=("black-forest-labs/FLUX.1-dev",),
    output="image",
    default_height=1024,
    default_width=1024,
    default_num_frames=None,
    default_steps=28,  # FluxPipeline's default
    guidance="distilled",
    default_guidance_scale=3.5,  # FluxPipeline's default
    # The degrees that divide the DiT's 24 attention heads and its 64 output channels.
    tp_degrees=(2, 4, 8),
    accepts_sequence_parallel=True,
    sequence_token_pixels=16,  # the VAE's 8x downscale, then 2x2 latent patches
    # Ring needs joint_ring_attention, which raises on the GPU backends; gather-KV all-gathers
    # K and V in the modeling.
    cp_modes=("gather_kv", "ulysses"),
    refused_cli_flags=(
        ("shapes", "--shapes (bucketed request shapes)"),
        ("teacache_speedup", f"--teacache-speedup {_TEACACHE}"),
        ("teacache_online_delta", f"--teacache-online-delta {_TEACACHE}"),
        # main._validate_teacache lets a lone calibration file through and nothing forwards it
        # for Flux, so it would be dropped silently.
        ("teacache_calibration", f"--teacache-calibration {_TEACACHE}"),
        ("taef1", "--taef1 / --taef1-path (tiny VAE decoder)"),
        ("taef1_path", "--taef1 / --taef1-path (tiny VAE decoder)"),
        ("host_vae", "--host-vae (the VAE already runs in-process on the GPU)"),
    ),
    forwarded_cli_flags=("torch_compile", "teacache_cadence"),
    refused_serving_options=(("teacache_speedup", "--teacache-speedup (adaptive TeaCache)"),),
    refused_application_kwargs=(
        "taef1",
        "taef1_path",
        "shapes",
        "sp_enabled",
        "teacache_speedup",
        "teacache_calibration",
        "teacache_calibration_path",
        "teacache_online_delta_alpha",
        "teacache_fused",
    ),
    refused_application_kwargs_reason=(
        "one request shape; of TeaCache, only the fixed teacache_cadence runs; no TAEF1; SP is "
        "set in the parallel config (--sp)"
    ),
    prompt_budgets=(
        PromptBudget(
            tokenizer_subdir="tokenizer_2",
            max_tokens=MAX_SEQUENCE_LENGTH,
            too_long=f"Flux prompt exceeds T5's {MAX_SEQUENCE_LENGTH} tokens",
        ),
    ),
    application="difflet.backends.cuda.flux.application:CudaFluxApplication",
)
