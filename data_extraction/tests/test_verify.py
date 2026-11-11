import math

import pytest
import torch

from data_extraction.verify import (
    check_meta,
    cosine_and_relative_l2,
    layer_from_filename,
    ridge_cv_r2,
)


def test_layer_from_filename():
    assert layer_from_filename("latents_12_92160_for_intervention(1).pt") == 12
    assert layer_from_filename("/x/latents_2_92160_for_intervention.pt") == 2
    with pytest.raises(ValueError):
        layer_from_filename("something.pt")


def test_cosine_and_relative_l2():
    a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    cos, rel = cosine_and_relative_l2(a, a)
    assert cos.tolist() == pytest.approx([1.0, 1.0]) and rel.tolist() == pytest.approx([0.0, 0.0])
    cos, rel = cosine_and_relative_l2(a, -a)
    assert cos.tolist() == pytest.approx([-1.0, -1.0]) and rel.tolist() == pytest.approx([2.0, 2.0])


def test_check_meta_accepts_matching_and_rejects_mismatch():
    sample = torch.tensor([[38.5666, 111.5139], [54.9352, -72.0232]])
    check_meta(sample, torch.tensor([[38.56662, 111.51388], [54.93518, -72.02322]]))
    with pytest.raises(SystemExit):
        check_meta(sample, torch.tensor([[38.5666, 111.5139], [54.9352, -72.5]]))


def test_ridge_recovers_linear_signal():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 20, generator=g)
    y = x @ torch.randn(20, generator=g) + 0.1 * torch.randn(400, generator=g)
    assert ridge_cv_r2(x, y) > 0.95


def test_ridge_on_noise_is_not_predictive():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(400, 20, generator=g)
    y = torch.randn(400, generator=g)
    assert ridge_cv_r2(x, y) < 0.1
    assert not math.isnan(ridge_cv_r2(x, y))
