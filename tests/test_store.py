import json

import pandas as pd
import pytest

from xg.config import UserError
from xg.model import fit_model, predict_xg
from xg.store import SavedModel, load_model, save_model

SHOTS = pd.DataFrame({"distance": [5.0, 8.0, 20.0, 30.0], "goal": [True, True, False, False]})


def saved_model() -> SavedModel:
    return SavedModel(fit_model(SHOTS, ["distance"]), 0.7, {"kind": "logistic", "matches": [7]})


def test_a_model_comes_back_as_it_was(tmp_path):
    before = saved_model()
    save_model(tmp_path / "new" / "xg.pkl", before)
    after = load_model(tmp_path / "new" / "xg.pkl")
    assert list(predict_xg(after.model, SHOTS)) == list(predict_xg(before.model, SHOTS))
    assert after.penalty_xg == 0.7
    assert after.has_seen(7) and not after.has_seen(8)


def test_a_missing_model_says_what_to_do(tmp_path):
    with pytest.raises(UserError, match="xg train"):
        load_model(tmp_path / "xg.pkl")


def test_another_version_of_scikit_learn_is_refused_before_unpickling(tmp_path):
    save_model(tmp_path / "xg.pkl", saved_model())
    label = json.loads((tmp_path / "xg.json").read_text())
    (tmp_path / "xg.json").write_text(json.dumps(label | {"scikit-learn": "0.1"}))
    (tmp_path / "xg.pkl").write_bytes(b"this would crash pickle")
    with pytest.raises(UserError, match="0.1"):
        load_model(tmp_path / "xg.pkl")
