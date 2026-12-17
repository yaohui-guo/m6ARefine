"""Apply the frozen m6ARefine preprocessing and XGBoost model."""

from importlib import resources
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import Booster

from .annotation import add_gencode_structure_features
from .detector import detector_dynamic_features
from .sequence import add_sequence_features

SITE_KEY = ["chr", "gpos", "strand"]
INPUT_COLUMNS = SITE_KEY + ["coverage", "m_calls"]
SCORE_COLUMN = "m6arefine_score"


class FrozenModel:
    def __init__(self):
        files = resources.files("m6arefine").joinpath("model")
        self.configuration = json.loads(
            files.joinpath("preprocessing.json").read_text(encoding="utf-8")
        )
        self.thresholds = self.configuration["thresholds"]
        self.booster = Booster()
        with resources.as_file(files.joinpath("xgboost.ubj")) as model:
            self.booster.load_model(model)

    def encode(self, features: pd.DataFrame) -> np.ndarray:
        spec = self.configuration
        numeric = features[spec["numeric_columns"]].to_numpy(dtype=np.float64, copy=True)
        missing = np.isnan(numeric)
        row, col = np.nonzero(missing)
        numeric[row, col] = np.asarray(spec["medians"])[col]
        numeric = np.column_stack((numeric, missing[:, spec["missing_indicators"]]))
        numeric -= np.asarray(spec["means"])
        numeric /= np.asarray(spec["scales"])

        # Each encoded category has its original output index. An unseen value
        # yields zeros for that field, as in the fitted OneHotEncoder.
        categorical = np.zeros((len(features), spec["categorical_width"]), np.float32)
        for field, categories in spec["categories"].items():
            indices = features[field].map(categories)
            known = indices.notna().to_numpy()
            categorical[known, indices[known].to_numpy(dtype=np.intp)] = 1
        return np.column_stack((numeric.astype(np.float32), categorical))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.booster.inplace_predict(self.encode(features))


def read_candidates(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(
            path, sep="\t", usecols=INPUT_COLUMNS, keep_default_na=False,
            dtype={"chr": str, "gpos": np.int64, "strand": str,
                   "coverage": np.int64, "m_calls": np.int64},
        )[INPUT_COLUMNS]
    except ValueError as error:
        raise ValueError(f"Invalid site TSV. Expected {', '.join(INPUT_COLUMNS)}. {error}") from error

    invalid = (
        frame.chr.str.strip().ne(frame.chr) | frame.chr.eq("")
        | frame.gpos.le(0) | ~frame.strand.isin(["+", "-"])
        | frame.m_calls.lt(0) | frame.coverage.lt(frame.m_calls)
    )
    if invalid.any():
        # Data row numbers start at 1, excluding the header.
        index = int(np.flatnonzero(invalid.to_numpy())[0]) + 1
        raise ValueError(f"Invalid chromosome, position, strand or read counts in data row {index}.")
    if frame.duplicated(SITE_KEY).any():
        raise ValueError("Input must contain at most one row per chromosome, position and strand.")
    return frame


def score_candidates(
    frame: pd.DataFrame, fasta: Path, gtf: Path, model: FrozenModel
) -> pd.DataFrame:
    eligible = frame.coverage.ge(20) & frame.m_calls.gt(frame.coverage // 10)
    candidates = frame.loc[eligible, INPUT_COLUMNS].reset_index(drop=True)
    if candidates.empty:
        return candidates.assign(**{SCORE_COLUMN: pd.Series(dtype=np.float32)})

    features, sequence_audit = add_sequence_features(
        candidates, fasta, sequence_window=11, coordinate_base=1
    )
    if sequence_audit["non_a_center_count"]:
        bad = sequence_audit["non_a_center_examples"][0]
        raise ValueError(
            f"Expected an A in transcript orientation at {bad['chr']}:{bad['gpos']}:{bad['strand']}. "
            "Check genome assembly, strand and 1-based coordinate convention."
        )
    features, _, _, _ = add_gencode_structure_features(
        features, gtf, coordinate_base=1, nearest_junction_scope="full_reference"
    )
    for name, values in detector_dynamic_features(
        candidates.coverage.to_numpy(), candidates.m_calls.to_numpy()
    ).items():
        features[name] = values

    return candidates.assign(**{SCORE_COLUMN: model.predict(features)})
