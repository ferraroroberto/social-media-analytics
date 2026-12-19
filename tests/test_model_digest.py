"""Tests for the digest check that guards model loading.

A saved model is a pickle, so ``load_model`` must refuse a file whose bytes
changed after ``save_model`` wrote them, and a file with no digest at all.
"""

import pandas as pd
import pytest

from src.models.base_model import DIGEST_SUFFIX, BaseModel
from src.models.prediction_models import LinearRegressionModel


def _saved_model(tmp_path) -> str:
    model = LinearRegressionModel(target_column="target", feature_columns=["feature"])
    model.fit(pd.DataFrame({"feature": [1.0, 2.0, 3.0]}), pd.Series([2.0, 4.0, 6.0]))
    path = str(tmp_path / "linear.joblib")
    model.save_model(path)
    return path


def test_save_writes_digest_sidecar_that_load_accepts(tmp_path):
    path = _saved_model(tmp_path)

    assert (tmp_path / f"linear.joblib{DIGEST_SUFFIX}").is_file()
    assert BaseModel.load_model(path).is_fitted


def test_load_refuses_a_modified_model_file(tmp_path):
    path = _saved_model(tmp_path)
    with open(path, "ab") as model_file:
        model_file.write(b"tampered")

    with pytest.raises(ValueError, match="Digest mismatch"):
        BaseModel.load_model(path)


def test_load_refuses_a_model_with_no_digest(tmp_path):
    path = _saved_model(tmp_path)
    (tmp_path / f"linear.joblib{DIGEST_SUFFIX}").unlink()

    with pytest.raises(ValueError, match="No digest file"):
        BaseModel.load_model(path)

