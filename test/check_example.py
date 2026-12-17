"""Compare a scored Dorado–HEK293T example against the study export."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from m6arefine.scoring import FrozenModel, INPUT_COLUMNS, SCORE_COLUMN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected_path = (
        Path(__file__).resolve().parent
        / "RNA004_Dorado_HEK293T.expected.tsv.gz"
    )
    expected = pd.read_csv(expected_path, sep="\t", float_precision="round_trip")
    actual = pd.read_csv(args.output, sep="\t", float_precision="round_trip")
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    pd.testing.assert_frame_equal(actual[INPUT_COLUMNS], expected[INPUT_COLUMNS])
    np.testing.assert_allclose(actual[SCORE_COLUMN], expected[SCORE_COLUMN], rtol=0, atol=1e-7)
    for name, cutoff in FrozenModel().thresholds.items():
        retained = actual[SCORE_COLUMN].ge(cutoff)
        np.testing.assert_array_equal(retained, expected[SCORE_COLUMN].ge(cutoff))
        print(f"{name}: {int(retained.sum()):,} retained")
    print(f"Verified {len(actual):,} candidate scores.")


if __name__ == "__main__":
    main()
