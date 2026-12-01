import pytest
import torch

import chess

from maia3.dataset import tokenize_board
from maia3.uci import Maia3UCIEngine, parse_args

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def make_engine(*extra):
    return Maia3UCIEngine(parse_args(["--checkpoint", "unused.pt", *extra]))


def state(engine):
    return (
        engine.board.fen(),
        [torch.as_tensor(t).tolist() for t in engine.history],
        engine.pending_bestmove,
        engine.pending_search,
    )


@pytest.mark.parametrize("extra", [(), ("--use-uci-history",)])
@pytest.mark.parametrize("command", [
    "position startpos moves e2e5",             # pawn cannot jump three squares
    "position startpos moves e2e4 e7e4",        # second move illegal
    "position startpos moves e2e4 zzzz",        # unparsable move
    "position fen " + START_FEN + " moves e2e5",
    "position fen xyz w - - 0 1",                  # malformed FEN
    "position fen " + " ".join(START_FEN.split()[:5]),  # 5 fields
    "position bogus",
    "position",                                 # too short
])
def test_bad_position_keeps_previous_board(extra, command, capsys):
    engine = make_engine(*extra)
    engine.cmd_position("position startpos moves e2e4")
    before = state(engine)
    capsys.readouterr()

    engine.cmd_position(command)

    assert state(engine) == before
    out = capsys.readouterr().out
    assert out.startswith("info string ") and out.count("\n") == 1


def test_bad_position_keeps_pending_search(capsys):
    engine = make_engine()
    engine.pending_search = True
    engine.pending_bestmove = "sentinel"
    engine.cmd_position("position startpos moves e2e5")
    assert engine.pending_search is True
    assert engine.pending_bestmove == "sentinel"


def test_four_field_fen_is_accepted():
    engine = make_engine()
    engine.cmd_position("position fen " + " ".join(AFTER_E4.split()[:4]))
    assert engine.board.fen() == AFTER_E4


def test_four_field_fen_with_moves():
    engine = make_engine()
    engine.cmd_position("position fen " + " ".join(START_FEN.split()[:4]) + " moves e2e4")
    assert engine.board.fen() == AFTER_E4


def test_six_field_fen_with_moves_still_works():
    engine = make_engine()
    engine.cmd_position("position fen " + START_FEN + " moves e2e4")
    assert engine.board.fen() == AFTER_E4


@pytest.mark.parametrize("use_history", [False, True])
@pytest.mark.parametrize("fen,moves", [
    (None, []),
    (None, ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 5 40", ["e1g1", "e8c8"]),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", ["a7a8q"]),
])
def test_valid_position_board_and_history_unchanged(use_history, fen, moves):
    extra = ("--use-uci-history",) if use_history else ()
    engine = make_engine(*extra)
    if fen is None:
        cmd = "position startpos"
        board = chess.Board()
    else:
        cmd = "position fen " + fen
        board = chess.Board(fen)
    if moves:
        cmd += " moves " + " ".join(moves)

    # Golden history through the original tokenization path.
    golden = [tokenize_board(board)]
    for mv in moves:
        board.push_uci(mv)
        golden.append(tokenize_board(board))
    if not use_history:
        golden = golden[-1:]
    golden = golden[-engine.cfg.history:]

    engine.cmd_position(cmd)

    assert engine.board.fen() == board.fen()
    assert len(engine.history) == len(golden)
    for got, want in zip(engine.history, golden):
        assert torch.equal(torch.as_tensor(got), torch.as_tensor(want))
