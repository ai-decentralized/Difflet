"""The const-max table install shared by the models: which attention gets which buffer or flag."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from difflet.layers.attn_constmax import install_constmax_sigma, install_ring_constmax_ok

LAYERS = {
    "dual.0.attn1": {"ok": True, "sigma": 1.5},
    "dual.1.attn1": {"ok": False, "sigma": 2.5},
    "single.0.attn1": {"ok": True, "sigma": 3.5},
}


def _model(dual=2):
    blocks = [SimpleNamespace(attn1=nn.Module(), attn2=nn.Module()) for _ in range(dual + 1)]
    return SimpleNamespace(dual=blocks[:dual], single=blocks[dual:])


def _attn1s(model):
    return [b.attn1 for b in (*model.dual, *model.single)]


def test_sigma_is_a_non_persistent_buffer_on_the_layers_that_pass():
    model = _model()
    assert install_constmax_sigma(model, LAYERS, ("dual", "single"), "attn1") == [0, 0]
    first, failing, last = _attn1s(model)
    for attn, sigma in ((first, 1.5), (last, 3.5)):
        assert attn.constmax_sigma.shape == (128, 1) and attn.constmax_sigma.dtype == torch.float32
        assert torch.all(attn.constmax_sigma == sigma)
    assert not hasattr(failing, "constmax_sigma")
    assert not any(hasattr(b.attn2, "constmax_sigma") for b in (*model.dual, *model.single))
    assert not first.state_dict()  # not a checkpoint entry
    assert not any(hasattr(a, "ring_constmax_ok") for a in _attn1s(model))


def test_ring_flag_is_every_layers_ok_and_counts_the_ones_kept_off():
    model = _model()
    assert install_ring_constmax_ok(model, LAYERS, ("dual", "single"), "attn1") == 1
    assert [a.ring_constmax_ok for a in _attn1s(model)] == [True, False, True]
    assert not any(hasattr(b.attn2, "ring_constmax_ok") for b in (*model.dual, *model.single))
    assert not any(a._buffers for a in _attn1s(model))


@pytest.mark.parametrize("install", [install_constmax_sigma, install_ring_constmax_ok])
def test_a_layer_missing_from_the_table_is_an_error(install):
    with pytest.raises(KeyError, match="dual.2.attn1"):
        install(_model(dual=3), LAYERS, ("dual", "single"), "attn1")
