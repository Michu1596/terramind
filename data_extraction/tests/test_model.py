import pytest
import torch
from torch import nn

from data_extraction.model import (
    VARIANT_FNS,
    assert_input_sane,
    compute_taps,
    preprocess_batch,
    pretraining_stats,
)
from data_extraction.settings import MODEL_SPECS

DIM = 8


class CountingBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(DIM, DIM)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return torch.tanh(self.linear(x)) + x


@pytest.fixture
def toy():
    torch.manual_seed(0)
    blocks = nn.ModuleList([CountingBlock() for _ in range(3)])
    norm = nn.LayerNorm(DIM)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(DIM) + 0.5)
        norm.bias.copy_(torch.randn(DIM))
    x0 = torch.randn(4, 5, DIM) * 3 + 1
    hidden = [x0]
    with torch.no_grad():
        for block in blocks:
            hidden.append(block(hidden[-1]))
    for block in blocks:
        block.calls = 0
    return blocks, norm, x0, hidden


def test_variant_layer_norm_all(toy):
    blocks, norm, x0, hidden = toy
    with torch.no_grad():
        out = compute_taps(x0, blocks, norm, [0, 1, 2, 3], ["layer_norm_all"])
        for k in range(4):
            assert torch.allclose(out["layer_norm_all"][k], norm(hidden[k]).mean(1), atol=1e-6)


def test_variant_layer_norm_last(toy):
    blocks, norm, x0, hidden = toy
    with torch.no_grad():
        out = compute_taps(x0, blocks, norm, [0, 2, 3], ["layer_norm_last"])["layer_norm_last"]
        assert torch.allclose(out[0], hidden[0].mean(1), atol=1e-6)
        assert torch.allclose(out[2], hidden[2].mean(1), atol=1e-6)
        assert torch.allclose(out[3], norm(hidden[3]).mean(1), atol=1e-6)


def test_both_variants_share_one_pass(toy):
    blocks, norm, x0, _ = toy
    with torch.no_grad():
        out = compute_taps(x0, blocks, norm, [0, 1, 2, 3], ["layer_norm_all", "layer_norm_last"])
    assert [b.calls for b in blocks] == [1, 1, 1]
    assert set(out) == {"layer_norm_all", "layer_norm_last"}
    assert list(out["layer_norm_all"]) == [0, 1, 2, 3]


def test_stops_after_last_requested_layer(toy):
    blocks, norm, x0, _ = toy
    with torch.no_grad():
        compute_taps(x0, blocks, norm, [0, 1], ["layer_norm_all"])
    assert [b.calls for b in blocks] == [1, 0, 0]


def test_unknown_variant_raises(toy):
    blocks, norm, x0, _ = toy
    with pytest.raises(ValueError, match="bogus"):
        compute_taps(x0, blocks, norm, [0], ["bogus"])


def test_layer_beyond_depth_raises(toy):
    blocks, norm, x0, _ = toy
    with pytest.raises(ValueError, match="depth 3"):
        compute_taps(x0, blocks, norm, [0, 4], ["layer_norm_all"])


def test_variant_registry_matches_settings():
    from data_extraction.settings import VARIANT_NAMES

    assert tuple(VARIANT_FNS) == VARIANT_NAMES


def test_assert_input_sane():
    torch.manual_seed(0)
    assert_input_sane(torch.randn(4, 12, 16, 16))
    with pytest.raises(ValueError):
        assert_input_sane(torch.randn(4, 12, 16, 16) * 0.0255)  # DN / 10000 style scale
    with pytest.raises(ValueError):
        assert_input_sane(torch.randn(4, 12, 16, 16) + 10)


def test_preprocess_standardizes():
    mean, std = pretraining_stats()
    assert mean.shape == std.shape == (12,)
    const = mean.view(1, 12, 1, 1).expand(2, 12, 264, 264).clone()
    out = preprocess_batch(const, "cpu")
    assert out.shape == (2, 12, 224, 224)
    assert out.abs().max() < 1e-3
    zeros = preprocess_batch(torch.zeros(1, 12, 264, 264, dtype=torch.int16), "cpu")
    assert torch.allclose(zeros[0, :, 0, 0], -mean / std, atol=1e-4)


@pytest.mark.cluster
@pytest.mark.parametrize("size", ["tiny", "base"])
def test_taps_match_backbone(size):
    from data_extraction.model import Encoder

    enc = Encoder(size, "cuda")
    torch.manual_seed(0)
    x = torch.randn(4, 12, 224, 224, device="cuda")
    with torch.no_grad():
        outs = enc.backbone(x)  # one (B, 196, dim) tensor per block, last one already normed
        emb = enc.embedding(x)
        h0 = emb["x"] + emb["emb"]
        taps = enc.taps(x, list(range(0, enc.depth + 1)), ["layer_norm_all", "layer_norm_last"])
        last, every = taps["layer_norm_last"], taps["layer_norm_all"]
        assert (last[0] - h0.mean(1).cpu()).abs().max() < 1e-4
        assert (every[0] - enc.backbone.encoder_norm(h0).mean(1).cpu()).abs().max() < 1e-4
        for k in range(1, enc.depth + 1):
            ref = outs[k - 1].mean(1).cpu()
            assert (last[k] - ref).abs().max() < 1e-4, f"layer_norm_last tap {k}"
            normed = ref if k == enc.depth else enc.backbone.encoder_norm(outs[k - 1]).mean(1).cpu()
            assert (every[k] - normed).abs().max() < 1e-4, f"layer_norm_all tap {k}"


@pytest.mark.cluster
@pytest.mark.parametrize("size", ["tiny", "small", "base", "large"])
def test_spec_matches_model(size):
    from data_extraction.model import Encoder

    enc = Encoder(size, "cpu", pretrained=False)
    assert (enc.dim, enc.depth) == tuple(MODEL_SPECS[size])
