"""MAIA3Model runs after model.half(): the Elo interpolation follows the model dtype."""

import torch

from maia3.models import MAIA3Model
from maia3.uci import parse_args

TINY = ["--checkpoint-path", "unused.pt", "--history", "2", "--dim-emb", "8", "--dim-vit", "16",
        "--head-hid-dim", "16", "--num-heads", "2", "--num-blocks", "1", "--gab-gen-size", "4",
        "--gab-intermediate-dim", "4", "--device", "cpu"]


def _model_and_inputs():
    cfg = parse_args(TINY)
    torch.manual_seed(0)
    model = MAIA3Model(cfg).eval()
    tokens = torch.rand(3, 64, 12 * cfg.history)
    elos = torch.tensor([800, 1500, 2600])
    return model, tokens, elos


def test_interpolate_elo_matches_embedding_dtype():
    model, _tokens, elos = _model_and_inputs()
    model.half()
    assert model.interpolate_elo(elos).dtype == torch.float16


def test_half_model_forward_matches_float_model():
    model, tokens, elos = _model_and_inputs()
    with torch.no_grad():
        ref_move, ref_value, _ = model(tokens, elos, elos)
        model.half()
        move, value, _ = model(tokens.half(), elos, elos)

    assert move.dtype == value.dtype == torch.float16
    assert torch.allclose(move.float(), ref_move, atol=1e-2)
    assert torch.allclose(value.float(), ref_value, atol=1e-2)


def test_float_model_output_unchanged():
    model, tokens, elos = _model_and_inputs()
    low = model.elo_embedding_low.weight[0]
    high = model.elo_embedding_high.weight[0]
    weight_low = (elos.float() / 5000).unsqueeze(1)
    expected = weight_low * low + (1 - weight_low) * high

    got = model.interpolate_elo(elos)

    assert got.dtype == torch.float32
    assert torch.equal(got, expected)
