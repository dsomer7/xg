"""Settings from the file xg.toml, and what holds when it doesn't say."""

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


class UserError(Exception):
    """Something the person at the keyboard can put right: shown as one line, without a traceback."""


@dataclass(frozen=True)
class Config:
    model: str = "models/xg.pkl"   # where 'xg train' saves the model, and the others look for it
    reports: str = "reports"       # the folder for --report without a folder
    home: str = "tab:blue"         # colours for teams that aren't in 'colours'
    away: str = "tab:red"
    colours: dict[str, str] = field(default_factory=dict)   # team -> colour


def load_config(path: Path = Path("xg.toml")) -> Config:
    """The settings in 'path'. Without a file, or for what it doesn't mention: the defaults."""
    if not path.exists():
        return Config()
    try:
        settings = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise UserError(f"{path} isn't valid TOML: {error}") from error
    known = {setting.name for setting in fields(Config)}
    if unknown := set(settings) - known:
        raise UserError(f"{path}: unknown setting {', '.join(sorted(unknown))}. "
                        f"There are: {', '.join(sorted(known))}")
    return Config(**settings)
