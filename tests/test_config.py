import pytest

from xg.config import Config, UserError, load_config


def test_without_a_file_the_defaults_hold(tmp_path):
    assert load_config(tmp_path / "xg.toml") == Config()


def test_the_file_changes_only_what_it_mentions(tmp_path):
    (tmp_path / "xg.toml").write_text('reports = "out"\n[colours]\nSpain = "red"\n')
    config = load_config(tmp_path / "xg.toml")
    assert config.reports == "out"
    assert config.colours == {"Spain": "red"}
    assert config.model == Config().model


@pytest.mark.parametrize(
    "text, message",
    [
        ('colors = "red"', "unknown setting colors"),
        ("reports = ", "isn't valid TOML"),
    ],
)
def test_mistakes_are_explained(tmp_path, text, message):
    (tmp_path / "xg.toml").write_text(text)
    with pytest.raises(UserError, match=message):
        load_config(tmp_path / "xg.toml")
