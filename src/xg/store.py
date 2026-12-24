"""Saving a trained model, and loading it again."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import sklearn
from sklearn.pipeline import Pipeline

from xg.config import UserError


@dataclass
class SavedModel:
    model: Pipeline
    penalty_xg: float
    info: dict  # what it learned from: 'kind', 'competitions', 'shots', 'matches' (IDs)

    def has_seen(self, match_id: int) -> bool:
        return match_id in self.info["matches"]


def save_model(path: Path, saved: SavedModel) -> None:
    """Two files: the model itself in 'path', and next to it a .json that says what it is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(saved.model))
    label = {"scikit-learn": sklearn.__version__, "penalty_xg": saved.penalty_xg, **saved.info}
    path.with_suffix(".json").write_text(json.dumps(label, indent=1), encoding="utf-8")


def load_model(path: Path) -> SavedModel:
    """The model saved in 'path'. Only ever load files you made yourself: unpickling a file can run
    any code its author put in. The label is read first, since a JSON file can't do anything."""
    if not path.exists() or not path.with_suffix(".json").exists():
        raise UserError(f"there's no model in {path}: make one with 'xg train'")
    label = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    version = label.pop("scikit-learn")
    if version != sklearn.__version__:
        raise UserError(
            f"{path} was saved by scikit-learn {version} and this is {sklearn.__version__}: "
            "make it again with 'xg train'"
        )
    penalty_xg = label.pop("penalty_xg")
    return SavedModel(pickle.loads(path.read_bytes()), penalty_xg, label)
