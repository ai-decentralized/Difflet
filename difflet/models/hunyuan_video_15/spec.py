"""HunyuanVideo 1.5 text-to-video on the GPU flow."""

from difflet.models.spec import ModelSpec

MODEL_ID = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"

# The probe-free fixed cadence runs around the DiT adapter; the modes that need a calibration
# file or a per-step signal do not run on the GPU flow.
_TEACACHE = "(only --teacache-cadence runs here)"

SPEC = ModelSpec(
    model_type="hunyuan_video_15",
    display_name="HunyuanVideo 1.5",
    short_name="hunyuan15",
    cli_model_ids=(MODEL_ID,),
    served_checkpoint_ids=(MODEL_ID,),
    output="video",
    default_height=480,
    default_width=848,
    default_num_frames=121,
    default_steps=50,
    default_fps=24,
    guidance="cfg",
    default_guidance_scale=6.0,
    accepts_negative_prompt=True,
    accepts_cfg_parallel=True,
    # Gather-KV all-gathers K and V in the modeling; ring and Ulysses are the backend's joint ops.
    cp_modes=("gather_kv", "ring", "ulysses"),
    # The degrees that divide the DiT's 16 attention heads and its 8192 FFN columns.
    tp_degrees=(2, 4, 8),
    accepts_sequence_parallel=True,
    # The VAE's 16x spatial downscale with 1x1 patches: --sp needs each latent frame's tokens to
    # divide by the degree.
    sequence_token_pixels=16,
    tp_beside_cfg_parallel=True,
    refused_cli_flags=(
        ("shapes", "--shapes"),
        ("teacache_speedup", f"--teacache-speedup {_TEACACHE}"),
        ("teacache_online_delta", f"--teacache-online-delta {_TEACACHE}"),
        ("teacache_calibration", f"--teacache-calibration {_TEACACHE}"),
        ("host_vae", "--host-vae"),
        ("taef1", "--taef1"),
        ("taef1_path", "--taef1-path"),
        ("true_cfg_scale", "--true-cfg-scale"),
        ("guidance_scale_2", "--guidance-scale-2"),
    ),
    forwarded_cli_flags=("torch_compile", "teacache_cadence"),
    refused_serving_options=(
        ("teacache_speedup", "--teacache-speedup (adaptive TeaCache)"),
        ("host_vae", "--host-vae"),
    ),
    refused_video_fields=(
        ("true_cfg_scale", "use guidance_scale for standard CFG"),
        ("guidance_scale_2", "there is one transformer"),
        ("boundary_ratio", "there is one transformer"),
        ("flow_shift", "the scheduler configuration comes from the checkpoint"),
    ),
    refused_application_kwargs=(
        "shapes",
        "host_vae",
        "taef1",
        "taef1_path",
        "teacache_speedup",
        "teacache_calibration",
        "teacache_calibration_path",
        "teacache_online_delta_alpha",
        "teacache_fused",
    ),
    refused_application_kwargs_reason=(
        "one resident shape with standard CFG; of TeaCache, only the fixed teacache_cadence runs"
    ),
    # No prompt budgets: Diffusers' driver crops its own chat template and glyph text.
    smoke_prompt="a cat walking across a sunlit garden",
    application="difflet.backends.cuda.hunyuan_video_15.application:CudaHunyuanVideo15Application",
)
