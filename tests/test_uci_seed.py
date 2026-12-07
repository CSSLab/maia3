import pytest
import torch

from maia3 import uci
from maia3.utils import get_all_possible_moves, seed_everything

BASE_ARGV = ["--checkpoint-path", "unused.pt", "--device", "cpu"]
LOGITS_SEED = 1234
NUM_SAMPLES = 40


class FakeModel:
    """Deterministic stand-in for MAIA3Model: fixed logits, independent of the global RNG."""

    def __init__(self):
        gen = torch.Generator().manual_seed(LOGITS_SEED)
        self.move_logits = torch.randn(1, len(get_all_possible_moves()), generator=gen)

    def __call__(self, tokens, self_elos, oppo_elos):
        batch = tokens.shape[0]
        return self.move_logits.expand(batch, -1), torch.zeros(batch, 3), None


def sample_moves(seed, n=NUM_SAMPLES):
    seed_everything(seed)
    engine = uci.Maia3UCIEngine(uci.parse_args([*BASE_ARGV, "--temperature", "1.0"]))
    engine.model = FakeModel()
    return [engine.score_moves()[0].uci() for _ in range(n)]


@pytest.fixture
def run_main(monkeypatch, capsys):
    """Run the real main() with seeding and the engine loop stubbed; return (seed, stderr)."""
    seeded = []
    monkeypatch.setattr(uci, "seed_everything", seeded.append)

    class StubEngine:
        def __init__(self, cfg):
            pass

        def run(self):
            pass

    monkeypatch.setattr(uci, "Maia3UCIEngine", StubEngine)

    def run(*extra):
        seeded.clear()
        capsys.readouterr()
        uci.main([*BASE_ARGV, *extra])
        assert len(seeded) == 1
        return seeded[0], capsys.readouterr().err

    return run


def test_default_seed_is_unset():
    assert uci.parse_args(BASE_ARGV).seed is None


def test_main_uses_fresh_seed_per_process_and_logs_it(run_main):
    (seed_a, err_a), (seed_b, err_b) = run_main(), run_main()
    assert seed_a != seed_b
    assert str(seed_a) in err_a and str(seed_b) in err_b


def test_main_explicit_seed_is_used_and_not_logged(run_main):
    assert run_main("--seed", "42") == (42, "")
    assert run_main("--seed", "0") == (0, "")


def test_resolve_seed_resolves_once():
    cfg = uci.parse_args(BASE_ARGV)
    assert uci.resolve_seed(cfg) == cfg.seed == uci.resolve_seed(cfg)


def test_same_seed_gives_identical_samples():
    assert sample_moves(42) == sample_moves(42)


def test_different_seeds_diverge():
    assert sample_moves(1) != sample_moves(2)
