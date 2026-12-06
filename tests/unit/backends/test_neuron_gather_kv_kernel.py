"""gather_kv_attention: the gather-KV kernel takes a gather_kv CP call exactly where the graph
path would run const-max attention, with the graph path's shift; elsewhere it declines (None).
CPU only."""

import math

import pytest

torch = pytest.importorskip("torch")

from difflet.backends.cpu.ops_impl import attention as cpu_attention  # noqa: E402
from difflet.backends.neuron.ops_impl import attention as neuron_attention  # noqa: E402

B, H, S, D = 2, 3, 40, 128


def _qkv(dtype=torch.bfloat16, d=D):
    g = torch.Generator().manual_seed(0)
    return tuple(torch.randn(B, H, S, d, generator=g).to(dtype) for _ in range(3))


@pytest.fixture
def eligible(monkeypatch):
    """A compiled call on a CP4 mesh with the kernel op registered; returns the op's calls."""
    calls = []

    def op(q, k, v, scale, softmax_max):
        calls.append((q, k, v, scale, softmax_max))
        return q * 2  # [N, S, d]

    monkeypatch.setattr(neuron_attention, "_GATHER_KV_OP", op)
    monkeypatch.setattr(neuron_attention, "_GATHER_KV_CP", 4)
    monkeypatch.setattr(neuron_attention, "_const_max_shape_ok", lambda q, k, v, m: True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    return calls


def test_takes_an_eligible_call_with_the_graph_paths_shift(eligible):
    q, k, v = _qkv()
    sigma = torch.full((128, 1), 1.9)
    out = neuron_attention.gather_kv_attention(q, k, v, scale=0.25, constmax_sigma=sigma)
    (q3, k3, v3, scale, softmax_max), = eligible
    assert q3.shape == k3.shape == v3.shape == (B * H, S, D) and scale == 0.25
    # the graph path's rule, 0.88 sigma sqrt(2 ln Sk), at the gathered key length cp * S
    torch.testing.assert_close(softmax_max, sigma * (0.88 * math.sqrt(2 * math.log(4 * S))))
    assert torch.equal(out, (q * 2).reshape(B, H, S, D))


@pytest.mark.parametrize(
    "case", ["no_op", "no_sigma", "eager", "shapes_differ", "not_const_max_shape"])
def test_declines_where_the_graph_path_does_not_run_const_max(eligible, monkeypatch, case):
    q, k, v = _qkv()
    sigma = torch.full((128, 1), 1.9)
    if case == "no_op":
        monkeypatch.setattr(neuron_attention, "_GATHER_KV_OP", None)
    elif case == "no_sigma":
        sigma = None
    elif case == "eager":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    elif case == "shapes_differ":
        k = k[:, :, : S // 2]
    else:
        monkeypatch.setattr(neuron_attention, "_const_max_shape_ok", lambda q, k, v, m: False)
    assert neuron_attention.gather_kv_attention(q, k, v, scale=0.25, constmax_sigma=sigma) is None
    assert not eligible


class _Spec:
    def __init__(self, cp, groups):
        self._cp, self._groups = cp, groups

    def axis_size(self, axis):
        return self._cp if axis == "cp" else 1

    def axis_groups(self, axis):
        return self._groups


@pytest.mark.parametrize("ring_kernel", [True, False])
def test_registered_at_mesh_setup_independent_of_the_ring_switches(monkeypatch, ring_kernel):
    built = []
    monkeypatch.setattr(neuron_attention, "_CONSTMAX", True)
    monkeypatch.setattr(neuron_attention, "_GATHER_KV_KERNEL", True)
    monkeypatch.setattr(neuron_attention, "_RING_KERNEL", ring_kernel)
    monkeypatch.setattr(neuron_attention, "_gather_kv_op",
                        lambda rings: built.append(rings) or "op")
    monkeypatch.setattr(neuron_attention, "_joint_gather_kv_ops", lambda rings: ("u", "m"))
    for name in ("_ring_kernel_op", "_ring_const_max_op", "_joint_ring_op"):
        monkeypatch.setattr(neuron_attention, name, lambda rings: "ring")
    neuron_attention.prepare_ring_kernel(_Spec(4, [[0, 4, 8, 12], [1, 5, 9, 13]]))
    assert built == [((0, 4, 8, 12), (1, 5, 9, 13))]
    assert neuron_attention._GATHER_KV_OP == "op" and neuron_attention._GATHER_KV_CP == 4
    assert neuron_attention._JOINT_GATHER_KV_OPS == ("u", "m")
    neuron_attention.prepare_ring_kernel(_Spec(1, [[0]]))
    assert neuron_attention._GATHER_KV_OP is None


@pytest.mark.parametrize("const_max,switch", [(False, True), (True, False)])
def test_not_registered_without_const_max_or_with_the_switch_off(monkeypatch, const_max, switch):
    monkeypatch.setattr(neuron_attention, "_CONSTMAX", const_max)
    monkeypatch.setattr(neuron_attention, "_GATHER_KV_KERNEL", switch)
    monkeypatch.setattr(neuron_attention, "_RING_KERNEL", False)
    monkeypatch.setattr(neuron_attention, "_gather_kv_op", lambda rings: pytest.fail("registered"))
    monkeypatch.setattr(neuron_attention, "_joint_gather_kv_ops", lambda rings: pytest.fail("registered"))
    neuron_attention.prepare_ring_kernel(_Spec(4, [[0, 1, 2, 3]]))
    assert neuron_attention._GATHER_KV_OP is None


def test_cpu_backend_declines():
    q, k, v = _qkv(torch.float32)
    sigma = torch.ones(128, 1)
    assert cpu_attention.gather_kv_attention(q, k, v, scale=0.25, constmax_sigma=sigma) is None


# ── joint_gather_kv_attention: the text block as one more segment, optionally masked ──

S_TXT = 24


def _joint_inputs(s_q=S + S_TXT):
    g = torch.Generator().manual_seed(1)
    q = torch.randn(B, H, s_q, D, generator=g).to(torch.bfloat16)
    k, v = (torch.randn(B, H, S, D, generator=g).to(torch.bfloat16) for _ in range(2))
    kt, vt = (torch.randn(B, H, S_TXT, D, generator=g).to(torch.bfloat16) for _ in range(2))
    return q, k, v, kt, vt


@pytest.fixture
def joint_eligible(monkeypatch):
    calls = {"unmasked": [], "masked": []}

    def unmasked(q, k, v, kt, vt, scale, softmax_max):
        calls["unmasked"].append((q, k, v, kt, vt, scale, softmax_max))
        return q * 2

    def masked(q, k, v, kt, vt, scale, softmax_max, bound):
        calls["masked"].append((q, k, v, kt, vt, scale, softmax_max, bound))
        return q * 3

    monkeypatch.setattr(neuron_attention, "_JOINT_GATHER_KV_OPS", (unmasked, masked))
    monkeypatch.setattr(neuron_attention, "_GATHER_KV_CP", 4)
    monkeypatch.setattr(neuron_attention, "_const_max_shape_ok", lambda q, k, v, m: True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    return calls


def test_joint_unmasked_keeps_the_query_order_and_uses_the_total_key_length(joint_eligible):
    q, k, v, kt, vt = _joint_inputs(s_q=S + S_TXT)
    sigma = torch.full((128, 1), 1.9)
    out = neuron_attention.joint_gather_kv_attention(q, k, v, kt, vt, scale=0.25, constmax_sigma=sigma)
    (q3, k3, _, kt3, _, scale, softmax_max), = joint_eligible["unmasked"]
    assert q3.shape == (B * H, S + S_TXT, D) and k3.shape == (B * H, S, D) and kt3.shape == (B * H, S_TXT, D)
    torch.testing.assert_close(softmax_max, sigma * (0.88 * math.sqrt(2 * math.log(4 * S + S_TXT))))
    assert torch.equal(out, q * 2) and not joint_eligible["masked"]


def test_joint_masked_passes_the_valid_text_length_per_head(joint_eligible):
    q, k, v, kt, vt = _joint_inputs(s_q=128 + S_TXT)
    valid = torch.tensor([5, 17])
    out = neuron_attention.joint_gather_kv_attention(q, k, v, kt, vt, scale=0.25,
                                                     constmax_sigma=torch.ones(128, 1), text_valid_len=valid)
    *_, bound = joint_eligible["masked"][0]
    assert bound.shape == (B * H, 128 + S_TXT, 1) and bound.dtype == torch.int32
    assert bound[:H].eq(5).all() and bound[H:].eq(17).all()
    assert torch.equal(out, q * 3)


def test_joint_masked_declines_short_query_blocks(joint_eligible):
    q, k, v, kt, vt = _joint_inputs(s_q=100)  # the kernel reads the bound from query rows 0..127
    assert neuron_attention.joint_gather_kv_attention(
        q, k, v, kt, vt, scale=0.25, constmax_sigma=torch.ones(128, 1),
        text_valid_len=torch.tensor([5, 17])) is None


def test_joint_declines_without_the_op_or_sigma(joint_eligible, monkeypatch):
    q, k, v, kt, vt = _joint_inputs()
    assert neuron_attention.joint_gather_kv_attention(q, k, v, kt, vt, scale=0.25) is None
    monkeypatch.setattr(neuron_attention, "_JOINT_GATHER_KV_OPS", None)
    assert neuron_attention.joint_gather_kv_attention(
        q, k, v, kt, vt, scale=0.25, constmax_sigma=torch.ones(128, 1)) is None


def test_cpu_backend_declines_joint():
    q, k, v, kt, vt = _joint_inputs()
    assert cpu_attention.joint_gather_kv_attention(q, k, v, kt, vt, scale=0.25,
                                                   constmax_sigma=torch.ones(128, 1)) is None


def test_the_cli_switch_names_are_the_attention_modules():
    """--cp-kernel repeats the five names as strings (the CLI imports no backend module); the
    serving rank check reads each switch's module attribute by the name's suffix."""
    from difflet.pipeline.parallel_config import CP_KERNEL_ENVS

    assert CP_KERNEL_ENVS == (
        neuron_attention.GATHER_KV_KERNEL_ENV, neuron_attention.RING_KERNEL_ENV,
        neuron_attention.RING_CONSTMAX_ENV, neuron_attention.JOINT_RING_KERNEL_ENV,
        neuron_attention.JOINT_RING_TEXT_SPLIT_ENV)
    for name in CP_KERNEL_ENVS:
        assert isinstance(getattr(neuron_attention, "_" + name.removeprefix("DIFFLET_NEURON_")),
                          bool)
