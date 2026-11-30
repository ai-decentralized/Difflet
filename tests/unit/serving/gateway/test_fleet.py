from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from difflet.serving.gateway.fleet import FleetConfigError, Limits, Wait, load_fleet
from difflet.serving.model_registry import serving_output_modality

EXAMPLE = Path(__file__).resolve().parents[4] / "examples" / "serving" / "fleet.yaml"
FLUX = "black-forest-labs/FLUX.1-dev"
HV = "hunyuanvideo-community/HunyuanVideo"


def _entry(model_id=FLUX, devices=(0,), port=8100, serve_args=("--height", "1024", "--width", "1024"),
           **extra):
    devices = list(devices) if isinstance(devices, (list, tuple)) else devices
    first = devices[0] if isinstance(devices, list) and devices else devices
    return {"model_id": model_id, "devices": devices, "port": port,
            "cache_dir": f"/tmp/cache/{first}", "serve_args": list(serve_args), **extra}


def _load(tmp_path, *models, gateway=None):
    path = tmp_path / "fleet.yaml"
    path.write_text(yaml.safe_dump({"gateway": gateway or {"host": "0.0.0.0", "port": 8000},
                                    "runs_dir": str(tmp_path / "runs"),
                                    "models": list(models)}))
    return load_fleet(path)


def test_load_example_fleet():
    config = load_fleet(EXAMPLE)
    assert sorted(d for e in config.models for d in e.devices) == list(range(len(config.models)))
    videos = [e.model_id for e in config.models if e.kind == "video"]
    assert videos[0] == "hunyuanvideo-community/HunyuanVideo"  # the page lists in file order
    assert videos[-1] == "Wan-AI/Wan2.1-T2V-14B-Diffusers"  # the slowest last
    assert {e.kind for e in config.models} <= {"image", "video"}
    assert all(e.shapes for e in config.models)
    assert all(e.estimate for e in config.models)  # every example backend was measured
    assert (config.host, config.port) == ("127.0.0.1", 8000)  # behind a TLS proxy on the host
    assert config.cors_origins == ("https://difflet.yottalabs.ai",)
    assert config.limits == Limits(client_active=3, client_per_hour=20, ip_per_hour=2000)
    assert config.wait == Wait(notice_s=1800, suggest_s=1800, reject_s=10800)


def test_gateway_section_defaults(tmp_path):
    config = _load(tmp_path, _entry())
    assert config.cors_origins == ()
    assert config.limits == Limits(1, 20, 2000)
    assert config.wait == Wait(1800, 1800, 7200)


def test_gateway_section_loaded(tmp_path):
    config = _load(tmp_path, _entry(), gateway={
        "port": 8000, "cors_origins": ["https://a.example", "http://localhost:3000"],
        "limits": {"client_per_hour": 5}, "wait": {"notice_s": 60, "suggest_s": 60}})
    assert config.cors_origins == ("https://a.example", "http://localhost:3000")
    assert config.limits == Limits(client_active=1, client_per_hour=5, ip_per_hour=2000)
    assert config.wait == Wait(notice_s=60, suggest_s=60, reject_s=7200)


@pytest.mark.parametrize("gateway, field", [
    ({"cors_origins": "https://a.example"}, "cors_origins"),
    ({"cors_origins": ["https://a.example/"]}, "cors_origins"),  # an Origin never ends in /
    ({"cors_origins": ["a.example"]}, "cors_origins"),
    ({"limits": {"client_active": 0}}, "client_active"),
    ({"limits": {"client_per_hour": "5"}}, "client_per_hour"),
    ({"limits": {"per_day": 5}}, "per_day"),
    ({"limits": [1]}, "limits"),
    ({"wait": {"reject_s": 0}}, "reject_s"),
    ({"wait": {"notice_s": 2000}}, "notice_s <= suggest_s"),
    ({"wait": {"x": 1}}, "'x'"),
    ({"timeout": 5}, "timeout"),
])
def test_bad_gateway_section_rejected(tmp_path, gateway, field):
    with pytest.raises(FleetConfigError, match=field):
        _load(tmp_path, _entry(), gateway=gateway)


def test_estimate_loaded(tmp_path):
    (entry,) = _load(tmp_path, _entry(estimate={"base_s": 1.5, "per_step_s": 0.3})).models
    assert entry.estimate == (1.5, 0.3)
    (entry,) = _load(tmp_path, _entry()).models
    assert entry.estimate is None


@pytest.mark.parametrize("estimate", [{"base_s": 1}, {"base_s": "x", "per_step_s": 1},
                                      {"base_s": 1, "per_step_s": 0},
                                      {"base_s": -1, "per_step_s": 1},
                                      {"base_s": 1, "per_step_s": 1, "extra": 2}])
def test_bad_estimate_rejected(tmp_path, estimate):
    with pytest.raises(FleetConfigError, match="estimate"):
        _load(tmp_path, _entry(estimate=estimate))


def test_request_defaults_loaded(tmp_path):
    (entry,) = _load(tmp_path, _entry(defaults={"steps": 50, "guidance": 3.5})).models
    assert (entry.default_steps, entry.default_guidance) == (50, 3.5)
    (entry,) = _load(tmp_path, _entry(defaults={"steps": 50})).models
    assert (entry.default_steps, entry.default_guidance) == (50, None)
    (entry,) = _load(tmp_path, _entry()).models
    assert (entry.default_steps, entry.default_guidance) == (None, None)


@pytest.mark.parametrize("defaults", [{"steps": 0}, {"steps": 201}, {"steps": "50"},
                                      {"guidance": -1}, {"guidance": True},
                                      {"guidance": "high"}, {"steps": 50, "cfg": 2}])
def test_bad_request_defaults_rejected(tmp_path, defaults):
    with pytest.raises(FleetConfigError, match="defaults"):
        _load(tmp_path, _entry(defaults=defaults))


def test_negative_prompt_default_loaded_for_a_video_model(tmp_path):
    hv = _entry(model_id=HV, serve_args=("--height", "320", "--width", "512", "--num-frames", "61"),
                defaults={"negative_prompt": "static, blurry"})
    (entry,) = _load(tmp_path, hv).models
    assert entry.default_negative_prompt == "static, blurry"
    assert _load(tmp_path, _entry()).models[0].default_negative_prompt is None


@pytest.mark.parametrize("entry, match", [
    (_entry(defaults={"negative_prompt": "blurry"}), "only a video model's"),
    (_entry(model_id="MiniMaxAI/MiniMax-H3",
            serve_args=("--height", "256", "--width", "448", "--num-frames", "124"),
            defaults={"negative_prompt": "blurry"}), "takes no guidance scale"),
    (_entry(model_id=HV, serve_args=("--height", "320", "--width", "512", "--num-frames", "61"),
            defaults={"negative_prompt": " "}), "non-empty string"),
    (_entry(model_id=HV, serve_args=("--height", "320", "--width", "512", "--num-frames", "61"),
            defaults={"negative_prompt": ["blurry"]}), "non-empty string"),
])
def test_bad_negative_prompt_default_rejected(tmp_path, entry, match):
    with pytest.raises(FleetConfigError, match=match):
        _load(tmp_path, entry)


def test_guidance_default_refused_for_a_model_without_guidance(tmp_path):
    qwen = _entry(model_id="Qwen/Qwen-Image", defaults={"guidance": 4.0})

    with pytest.raises(FleetConfigError, match="takes no guidance scale"):
        _load(tmp_path, qwen)


def test_image_shape_from_height_width(tmp_path):
    config = _load(tmp_path, _entry())
    (entry,) = config.models
    assert entry.shapes == ((1024, 1024, None),)
    assert entry.kind == "image"
    assert entry.base_url == "http://127.0.0.1:8100"
    assert entry.slug == "black-forest-labs-flux-1-dev"


def test_video_shapes_from_shapes_flag(tmp_path):
    config = _load(tmp_path, _entry(HV, serve_args=["--shapes", "320x512x61,320x512x33"]))
    assert config.models[0].shapes == ((320, 512, 61), (320, 512, 33))
    assert config.video_entries() == config.models


@pytest.mark.parametrize("field", ["devices", "port", "model_id", "slug"])
def test_duplicate_device_port_or_model_rejected(tmp_path, field):
    first = _entry(slug="a")
    second = _entry(HV, devices=(1,), port=8101, slug="b",
                    serve_args=["--height", "320", "--width", "512", "--num-frames", "61"])
    second[field] = first[field]
    with pytest.raises(FleetConfigError, match=field):
        _load(tmp_path, first, second)


def test_gateway_port_collision_rejected(tmp_path):
    with pytest.raises(FleetConfigError, match="port"):
        _load(tmp_path, _entry(port=8000))


@pytest.mark.parametrize("flag", ["--host", "--port", "--model-id", "--cache-dir"])
def test_owned_flag_in_serve_args_rejected(tmp_path, flag):
    with pytest.raises(FleetConfigError, match=flag):
        _load(tmp_path, _entry(serve_args=["--height", "1024", "--width", "1024", flag, "x"]))
    with pytest.raises(FleetConfigError, match=flag):
        _load(tmp_path, _entry(serve_args=["--height", "1024", "--width", "1024", f"{flag}=x"]))


@pytest.mark.parametrize("serve_args", [[], ["--height", "1024"], ["--shapes", "1024xabc"]])
def test_missing_shape_rejected(tmp_path, serve_args):
    with pytest.raises(FleetConfigError, match="shape|--width"):
        _load(tmp_path, _entry(serve_args=serve_args))


def test_video_shape_without_frames_rejected(tmp_path):
    with pytest.raises(FleetConfigError, match="frame"):
        _load(tmp_path, _entry(HV, serve_args=["--height", "320", "--width", "512"]))


def test_unservable_model_rejected(tmp_path):
    # registered, but served nowhere (the native backend serves the 480p checkpoint only)
    with pytest.raises(FleetConfigError, match="720p_t2v' is not a servable checkpoint"):
        _load(tmp_path, _entry("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v"))


def test_entry_lookup_ignores_trailing_slash(tmp_path):
    config = _load(tmp_path, _entry("Qwen/Qwen-Image/"))
    assert config.entry("Qwen/Qwen-Image/") is config.entry("Qwen/Qwen-Image")
    assert config.entry("Qwen/Qwen-Image").model_id == "Qwen/Qwen-Image"
    assert config.entry("nope") is None


def test_slug_override_names_run_dir(tmp_path):
    config = _load(tmp_path, _entry(slug="flux"))
    (entry,) = config.models
    assert entry.slug == "flux"
    assert config.run_dir(entry) == tmp_path / "runs" / "flux"
    assert config.pid_file(entry) == tmp_path / "runs" / "flux" / "serve.pid"
    assert config.log_file(entry) == tmp_path / "runs" / "flux" / "serve.out"


@pytest.mark.parametrize("slug", ["../x", "a/b", "", "."])
def test_unsafe_slug_rejected(tmp_path, slug):
    with pytest.raises(FleetConfigError, match="slug"):
        _load(tmp_path, _entry(slug=slug))


def test_entry_env_loaded(tmp_path):
    config = _load(tmp_path, _entry(env={"HF_HUB_CACHE": "/hub", "N": 1}))
    assert dict(config.models[0].env) == {"HF_HUB_CACHE": "/hub", "N": "1"}
    assert dict(_load(tmp_path, _entry()).models[0].env) == {}


def test_unknown_field_rejected(tmp_path):
    with pytest.raises(FleetConfigError, match="serve_arg"):
        _load(tmp_path, _entry(serve_arg=[]))


@pytest.mark.parametrize("model_id", [FLUX, "Qwen/Qwen-Image", "Wan-AI/Wan2.1-T2V-14B-Diffusers",
                                      HV, "Lightricks/LTX-2", "MiniMaxAI/MiniMax-H3",
                                      # served only natively, whatever this process's backend
                                      "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"])
def test_serving_output_modality(model_id):
    expected = "image" if model_id in (FLUX, "Qwen/Qwen-Image") else "video"
    assert serving_output_modality(model_id) == expected
    assert serving_output_modality(model_id + "/") == expected


def test_serving_output_modality_unknown():
    with pytest.raises(ValueError):
        serving_output_modality("nobody/nothing")


WAN22 = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
_WAN_SHAPE = ("--height", "480", "--width", "832", "--num-frames", "81")


def test_an_entry_on_several_devices(tmp_path):
    (entry,) = _load(tmp_path, _entry(model_id=WAN22, devices=[6, 7], serve_args=_WAN_SHAPE)).models
    assert (entry.devices, entry.device_label) == ((6, 7), "6+7")
    (single,) = _load(tmp_path, _entry()).models  # devices: [0]
    assert (single.devices, single.device_label) == ((0,), "0")
    (bare,) = _load(tmp_path, _entry(devices=2)).models  # one device may be written bare
    assert bare.devices == (2,)


def test_the_old_device_key_names_its_replacement(tmp_path):
    raw = _entry()
    raw["device"] = raw.pop("devices")[0]
    with pytest.raises(FleetConfigError, match=r"device is now devices, a list \(devices: \[3\]\)"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("devices, match", [([], "empty list"), ([6, 6], "twice"),
                                            ([6, "7"], "devices")])
def test_bad_device_lists_rejected(tmp_path, devices, match):
    with pytest.raises(FleetConfigError, match=match):
        _load(tmp_path, _entry(model_id=WAN22, devices=devices, serve_args=_WAN_SHAPE))


def test_a_device_shared_by_two_entries_is_rejected(tmp_path):
    with pytest.raises(FleetConfigError, match="device 7 is in more than one backend's devices"):
        _load(tmp_path, _entry(model_id=WAN22, devices=[6, 7], serve_args=_WAN_SHAPE),
              _entry(devices=[7], port=8101))


def test_guidance_2_default_for_wan22_only(tmp_path):
    (entry,) = _load(tmp_path, _entry(model_id=WAN22, devices=[6, 7], serve_args=_WAN_SHAPE,
                                      defaults={"guidance_2": 3})).models
    assert entry.default_guidance_2 == 3.0
    assert entry.form_defaults == {"guidance_scale_2": "3.0"}
    wan21 = _entry(model_id="Wan-AI/Wan2.1-T2V-14B-Diffusers", serve_args=_WAN_SHAPE,
                   defaults={"guidance_2": 3.0})
    with pytest.raises(FleetConfigError, match="one denoising stage"):
        _load(tmp_path, wan21)
    with pytest.raises(FleetConfigError, match="guidance_2 must be a number"):
        _load(tmp_path, _entry(model_id=WAN22, serve_args=_WAN_SHAPE, defaults={"guidance_2": -1}))


def _replicated(model_id=WAN22, serve_args=_WAN_SHAPE, **extra):
    """An entry whose backends are ``replicas``: 6+7 (port 8106), 12+13 (8116), 14+15 (8126)."""
    return {"model_id": model_id, "slug": "wan22", "cache_dir": "/c/wan22",
            "serve_args": list(serve_args),
            "replicas": [{"devices": [6, 7], "port": 8106}, {"devices": [12, 13], "port": 8116},
                         {"devices": [14, 15], "port": 8126}], **extra}


def test_replicas_are_backends_of_one_model(tmp_path):
    config = _load(tmp_path, _entry(), _replicated(estimate={"base_s": 1, "per_step_s": 2}))
    backends = config.backends(WAN22)
    assert [b.slug for b in backends] == ["wan22", "wan22-r2", "wan22-r3"]
    assert [b.port for b in backends] == [8106, 8116, 8126]
    assert [b.devices for b in backends] == [(6, 7), (12, 13), (14, 15)]
    assert [b.replica for b in backends] == [0, 1, 2]
    # each keeps its own video storage; replicas share the first one's caches
    assert [str(b.cache_dir) for b in backends] == ["/c/wan22", "/c/wan22-r2", "/c/wan22-r3"]
    assert [b.shared_cache for b in backends] == [None, Path("/c/wan22"), Path("/c/wan22")]
    assert all(b.estimate == (1.0, 2.0) and b.serve_args == _WAN_SHAPE for b in backends)
    assert config.entry(WAN22) is backends[0]
    assert [e.model_id for e in config.model_entries()] == [FLUX, WAN22]
    assert config.devices_label(WAN22) == "6+7, 12+13, 14+15"
    assert config.devices_label(FLUX) == "0"
    assert len(config.models) == 4 and config.backends(FLUX) == (config.entry(FLUX),)


@pytest.mark.parametrize("change,message", [
    ({"devices": [6, 7]}, "give devices and port, or replicas"),
    ({"replicas": []}, "replicas: a non-empty list"),
    ({"replicas": [{"devices": [6, 7]}]}, r"replicas\[0\]\.port is required"),
    ({"replicas": [{"devices": [6, 7], "port": 8106, "slug": "x"}]}, "unknown field 'slug'"),
    ({"replicas": [{"devices": [6, 7], "port": 8106}, {"devices": [7], "port": 8116}]},
     "device 7 is in more than one backend's devices"),
    ({"replicas": [{"devices": [6, 7], "port": 8106}, {"devices": [8], "port": 8106}]},
     "port 8106 appears more than once"),
])
def test_bad_replicas_are_refused(tmp_path, change, message):
    with pytest.raises(FleetConfigError, match=message):
        _load(tmp_path, {**_replicated(), **change})


def test_a_model_in_two_entries_is_still_refused(tmp_path):
    with pytest.raises(FleetConfigError, match="model_id .* appears more than once"):
        _load(tmp_path, _entry(), _entry(devices=[1], port=8101))

