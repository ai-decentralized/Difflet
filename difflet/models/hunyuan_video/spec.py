"""Original guidance-distilled HunyuanVideo on the generic GPU flow."""

from difflet.backends.cuda.hunyuan_video.prompt import LLAMA_CROP_START, LLAMA_TEMPLATE, TEXT_SEQ_LEN
from difflet.models.spec import ModelSpec, PromptBudget

# The probe-free fixed cadence runs around the DiT adapter; the modes that need a calibration
# file or a per-step signal do not run on the GPU flow.
_TEACACHE = "(only --teacache-cadence runs here)"

SPEC = ModelSpec(
    model_type="hunyuan_video",
    display_name="HunyuanVideo",
    short_name="hunyuan",
    cli_model_ids=("hunyuanvideo-community/HunyuanVideo",),
    served_checkpoint_ids=("hunyuanvideo-community/HunyuanVideo",),
    output="video",
    default_height=320,
    default_width=512,
    default_num_frames=61,
    default_steps=50,
    default_fps=24,
    guidance="distilled",
    default_guidance_scale=6.0,
    accepts_negative_prompt=False,
    accepts_cfg_parallel=False,
    # The degrees that divide the DiT's 24 attention heads and its 64 output channels.
    tp_degrees=(2, 4, 8),
    accepts_sequence_parallel=True,
    sequence_token_pixels=16,  # per frame: the VAE's 8x downscale, then 2x2 latent patches
    # Gather-KV all-gathers K and V in the modeling; ring and Ulysses are the backend's joint ops.
    cp_modes=("gather_kv", "ring", "ulysses"),
    refused_cli_flags=(
        ("shapes", "--shapes"),
        ("teacache_speedup", f"--teacache-speedup {_TEACACHE}"),
        ("teacache_online_delta", f"--teacache-online-delta {_TEACACHE}"),
        ("teacache_calibration", f"--teacache-calibration {_TEACACHE}"),
        ("host_vae", "--host-vae"),
        ("taef1", "--taef1"),
        ("taef1_path", "--taef1-path"),
    ),
    forwarded_cli_flags=("torch_compile", "teacache_cadence"),
    refused_serving_options=(
        ("teacache_speedup", "--teacache-speedup (adaptive TeaCache)"),
        ("host_vae", "--host-vae"),
    ),
    refused_video_fields=(
        ("negative_prompt", "only distilled guidance is supported"),
        ("true_cfg_scale", "only distilled guidance is supported"),
        ("guidance_scale_2", "there is one transformer"),
        ("boundary_ratio", "there is one transformer"),
        ("flow_shift", "the scheduler configuration comes from the checkpoint"),
    ),
    refused_application_kwargs=(
        "shapes",
        "host_vae",
        "taef1",
        "taef1_path",
        "clip_placement",
        "teacache_speedup",
        "teacache_calibration",
        "teacache_calibration_path",
        "teacache_online_delta_alpha",
        "teacache_fused",
    ),
    refused_application_kwargs_reason=(
        "one resident shape with distilled guidance; of TeaCache, only the fixed "
        "teacache_cadence runs"
    ),
    prompt_budgets=(
        PromptBudget(
            tokenizer_subdir="tokenizer",
            max_tokens=TEXT_SEQ_LEN,
            too_long="HunyuanVideo {name} exceeds Llama's 256 retained tokens",
            template=LLAMA_TEMPLATE,
            drop_prefix_tokens=LLAMA_CROP_START,
        ),
    ),
    smoke_prompt="a cat walking across a sunlit garden",
    application="difflet.backends.cuda.hunyuan_video.application:CudaHunyuanVideoApplication",
)
