"""Command-line interface for scoring m6A candidate sites."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from xgboost.core import XGBoostError

from .scoring import FrozenModel, SCORE_COLUMN, read_candidates, score_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Candidate TSV or TSV.gz with the five input columns.")
    parser.add_argument("--fasta", required=True, type=Path,
                        help="Uncompressed primary-assembly FASTA with an adjacent .fai index.")
    parser.add_argument("--gtf", required=True, type=Path,
                        help="Matching GENCODE basic annotation in GTF or GTF.gz format.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Six-column scored output (.tsv or .tsv.gz).")
    parser.add_argument("--keep", default="all", choices=["all", "high_tp", "medium_tp"],
                        help="Save all scored candidates or only rows retained at the chosen cutoff.")
    args = parser.parse_args()
    if not (args.output.name.endswith(".tsv") or args.output.name.endswith(".tsv.gz")):
        parser.error("--output must end in .tsv or .tsv.gz")
    try:
        for source in [args.input, args.fasta, Path(f"{args.fasta}.fai"), args.gtf]:
            if not source.is_file():
                raise FileNotFoundError(f"File not found: {source}")
            if args.output.resolve() == source.resolve() or (
                args.output.exists() and args.output.samefile(source)
            ):
                raise ValueError("Output must have a different path from inputs and references.")
        frame = read_candidates(args.input)
        model = FrozenModel()
        scored = score_candidates(frame, args.fasta, args.gtf, model)
        if args.keep == "all":
            output = scored
        else:
            output = scored.loc[scored[SCORE_COLUMN].ge(model.thresholds[args.keep])]
        compression = "gzip" if args.output.suffix == ".gz" else None
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            output.to_csv(temporary, sep="\t", index=False, float_format="%.17g",
                          compression=compression)
            os.replace(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, XGBoostError) as error:
        parser.exit(1, f"m6ARefine: {error}\n")
    print(
        f"Input rows: {len(frame):,}. Scored candidates: {len(scored):,}. "
        f"Output rows: {len(output):,}.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
