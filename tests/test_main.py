import pytest

from xg import commands
from xg.commands import find_player
from xg.config import UserError
from xg.main import build_parser, main

NAMES = {
    "Lionel Andrés Messi Cuccittini": "Lionel Messi",
    "Pedro Eliezer Rodríguez Ledesma": "Pedro",
    "Pedro González López": "Pedri",
    "Pedro Alcalá Guirado": "Pedro Alcalá",
}


def test_the_commands_from_the_roadmap():
    words = ["train", "--competitions", "men-tournaments", "11/27", "--model", "boosting"]
    args = build_parser().parse_args(words)
    assert args.run is commands.train
    assert args.competitions == ["men-tournaments", (11, 27)]
    args = build_parser().parse_args(["match", "3869685", "--report", "reports/"])
    assert (args.match_id, args.report) == (3869685, "reports/")


def test_report_can_be_left_out_or_given_without_a_folder():
    assert build_parser().parse_args(["match", "1"]).report is None
    assert build_parser().parse_args(["match", "1", "--report"]).report == ""


def test_a_season_that_isnt_one(capsys):
    with pytest.raises(SystemExit):
        main(["matches", "43-106"])
    assert "write IDs such as 43/106" in capsys.readouterr().err


def test_find_player():
    assert NAMES[find_player("messi", NAMES)] == "Lionel Messi"
    assert NAMES[find_player("pedro", NAMES)] == "Pedro"  # exactly his nickname
    with pytest.raises(UserError, match="Pedri, Pedro, Pedro Alcalá"):
        find_player("ped", NAMES)
    with pytest.raises(UserError, match="no player"):
        find_player("Maradona", NAMES)


def test_a_user_error_ends_the_program_with_one_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a folder without a model
    with pytest.raises(SystemExit, match="xg: there's no model in"):
        main(["match", "3869685"])
