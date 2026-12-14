from types import SimpleNamespace

from maia3.uci import _log, parse_args


def test_log_is_quiet_by_default(capsys):
    _log(SimpleNamespace(), "checkpoint loaded")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_log_writes_to_stderr_when_verbose(capsys):
    _log(SimpleNamespace(verbose=True), "checkpoint loaded")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "checkpoint loaded\n"


def test_verbose_flag_is_available_from_cli():
    args = parse_args(["--model", "5m", "--verbose"])

    assert args.verbose is True
