"""--include-time-info that contradicts the checkpoint gives a clear error; other mismatches are not blamed on it."""

import pytest
import torch

from maia3 import uci
from maia3.models import MAIA3Model
from maia3.uci import TimeInfoMismatchError, load_model, parse_args

TINY = ["--history", "2", "--dim-emb", "8", "--dim-vit", "16", "--head-hid-dim", "16",
        "--num-heads", "2", "--num-blocks", "1", "--gab-gen-size", "4",
        "--gab-intermediate-dim", "4", "--device", "cpu"]


def _cfg(path, *extra, base=TINY):
    return parse_args(["--checkpoint-path", str(path), *base, *extra])


def _save(tmp_path, *extra, base=TINY, name="ckpt.pt"):
    cfg = _cfg("unused.pt", *extra, base=base)
    torch.manual_seed(0)
    path = tmp_path / name
    torch.save({"model_state_dict": MAIA3Model(cfg).state_dict()}, path)
    return path


def test_matching_checkpoints_load(tmp_path):
    assert load_model(_cfg(_save(tmp_path))) is not None
    path = _save(tmp_path, "--include-time-info", name="t.pt")
    assert load_model(_cfg(path, "--include-time-info")) is not None


def test_flag_on_timeless_checkpoint_is_blamed_on_time_info(tmp_path):
    path = _save(tmp_path)
    with pytest.raises(TimeInfoMismatchError, match="--include-time-info") as info:
        load_model(_cfg(path, "--include-time-info"))
    assert isinstance(info.value, RuntimeError)  # compatible with existing `except RuntimeError`


def test_flag_off_on_time_checkpoint_asks_for_flag(tmp_path):
    path = _save(tmp_path, "--include-time-info")
    with pytest.raises(TimeInfoMismatchError, match="trained with time inputs"):
        load_model(_cfg(path))


@pytest.mark.parametrize("flag", [[], ["--include-time-info"]])
def test_other_mismatch_is_not_blamed_on_time_info(tmp_path, flag):
    # checkpoint built with a different history length: token_projection is the wrong
    # width, but not by the time-info amount
    path = _save(tmp_path, *flag, base=["--history", "3", *TINY[2:]])
    with pytest.raises(RuntimeError) as info:
        load_model(_cfg(path, *flag))
    assert not isinstance(info.value, TimeInfoMismatchError)
    assert "size mismatch" in str(info.value)


def test_other_mismatch_with_time_flag_not_blamed(tmp_path):
    # different dim_vit (output width) AND time flag on a timeless ckpt: not a pure time-info case
    path = _save(tmp_path, base=["--dim-vit", "32", "--head-hid-dim", "32", *TINY[:2], *TINY[2:4], *TINY[6:]])
    with pytest.raises(RuntimeError) as info:
        load_model(_cfg(path, "--include-time-info"))
    assert not isinstance(info.value, TimeInfoMismatchError)


def test_main_prints_one_line_error_without_traceback(tmp_path, monkeypatch, capsys):
    path = _save(tmp_path)
    monkeypatch.setattr("sys.stdin", iter(["isready\n"]))
    with pytest.raises(SystemExit) as exit_info:
        uci.main(["--checkpoint-path", str(path), *TINY, "--include-time-info"])
    assert exit_info.value.code == 1
    err = [l for l in capsys.readouterr().err.splitlines() if l.startswith("error:")]
    assert len(err) == 1 and "--include-time-info" in err[0]
