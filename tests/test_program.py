"""The whole program, from the command line to the saved page, on a made-up season."""

import matplotlib.pyplot as plt

from xg.main import main


def test_train_then_match_then_player(fake_season, capsys):
    main(["train", "--competitions", "99/1"])
    printed = capsys.readouterr().out
    assert "6 matches, 144 shots, 18 goals. 6 of 6 penalties scored" in printed
    assert (fake_season / "models" / "xg.pkl").exists()

    main(["match", "3", "--report"])
    printed = capsys.readouterr().out
    assert "Reds 3-1 Blues, Test Cup 2030, 2030-01-03" in printed
    assert "Reds: Ann 2', 36' (pen); Bea 4'" in printed
    page = plt.imread(fake_season / "reports" / "match-3.png")
    assert page.shape[:2] == (19 * 110, 14 * 110)
    assert page.std() > 0.05  # something is drawn on it

    main(["player", "zoe", "99/1"])
    printed = capsys.readouterr().out
    assert "Zoe, Reds, Test Cup 2030 (6 matches in the open data)" in printed

    main(["player", "Ann", "99/1", "--report", "pages"])
    assert (fake_season / "pages" / "ann-99-1.png").exists()


def test_matches_lists_the_seasons_and_the_matches(fake_season, capsys):
    main(["matches"])
    assert capsys.readouterr().out == "     99/1  Test Cup 2030\n"
    main(["matches", "99/1"])
    assert "       6  2030-01-06  Reds 3-1 Blues" in capsys.readouterr().out
