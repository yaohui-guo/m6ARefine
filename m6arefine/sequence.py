"""Sequence features from the indexed reference genome."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd


DNA_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


class IndexedFasta:
    """Minimal read-only FASTA accessor backed by a samtools .fai index."""

    def __init__(self, fasta_path: Path) -> None:
        self.path = fasta_path
        self.fai_path = Path(f"{fasta_path}.fai")
        if not self.path.is_file():
            raise FileNotFoundError(f"FASTA not found: {self.path}")
        if not self.fai_path.is_file():
            raise FileNotFoundError(f"FASTA index not found: {self.fai_path}")

        self.index: dict[str, tuple[int, int, int, int]] = {}
        with self.fai_path.open("rt", encoding="utf-8") as handle:
            for raw_line in handle:
                fields = raw_line.rstrip("\n").split("\t")
                if len(fields) < 5:
                    raise ValueError(f"Malformed FAI row: {raw_line.rstrip()}")
                name, length, offset, line_bases, line_width = fields[:5]
                self.index[name] = (
                    int(length),
                    int(offset),
                    int(line_bases),
                    int(line_width),
                )
        self.handle = self.path.open("rb")

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "IndexedFasta":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fetch_1based(self, chrom: str, start: int, end: int) -> str:
        """Fetch an inclusive 1-based interval, padding out-of-range bases with N."""
        if chrom not in self.index:
            raise KeyError(f"Contig {chrom!r} is absent from {self.fai_path}")
        contig_length, offset, line_bases, line_width = self.index[chrom]

        left_pad = max(0, 1 - start)
        right_pad = max(0, end - contig_length)
        clipped_start = max(1, start)
        clipped_end = min(contig_length, end)
        if clipped_start > clipped_end:
            return "N" * (end - start + 1)

        zero_based_start = clipped_start - 1
        byte_start = (
            offset
            + (zero_based_start // line_bases) * line_width
            + (zero_based_start % line_bases)
        )
        wanted = clipped_end - clipped_start + 1
        self.handle.seek(byte_start)

        sequence = bytearray()
        while len(sequence) < wanted:
            chunk = self.handle.read(max(64, wanted - len(sequence) + 16))
            if not chunk:
                break
            sequence.extend(chunk.replace(b"\n", b"").replace(b"\r", b""))
        if len(sequence) < wanted:
            raise EOFError(
                f"Could not read {chrom}:{clipped_start}-{clipped_end} from FASTA"
            )
        core = bytes(sequence[:wanted]).decode("ascii").upper()
        return ("N" * left_pad) + core + ("N" * right_pad)


def reverse_complement(sequence: str) -> str:
    return sequence.translate(DNA_COMPLEMENT)[::-1]


def max_homopolymer_run(sequence: str) -> int:
    if not sequence:
        return 0
    best = 1
    current = 1
    for previous, base in zip(sequence, sequence[1:]):
        if base == previous:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def centre_a_run(sequence: str) -> int:
    centre = len(sequence) // 2
    if not sequence or sequence[centre] != "A":
        return 0
    left = centre
    right = centre
    while left > 0 and sequence[left - 1] == "A":
        left -= 1
    while right + 1 < len(sequence) and sequence[right + 1] == "A":
        right += 1
    return right - left + 1


def shannon_entropy(sequence: str) -> float:
    counts = Counter(base for base in sequence if base in "ACGT")
    total = sum(counts.values())
    if total == 0:
        return math.nan
    probabilities = np.asarray(list(counts.values()), dtype=float) / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def is_drach(kmer5: str) -> bool:
    return bool(re.fullmatch(r"[AGT][AG]AC[ACT]", kmer5))


def add_sequence_features(
    frame: pd.DataFrame,
    fasta_path: Path,
    sequence_window: int,
    coordinate_base: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    out = frame.copy()
    half = sequence_window // 2
    contexts: list[str] = []
    genomic_contexts: list[str] = []
    bad_centres: list[dict[str, object]] = []

    with IndexedFasta(fasta_path) as fasta:
        for row in out[["chr", "gpos", "strand"]].itertuples(index=False):
            one_based_position = int(row.gpos) + (1 if coordinate_base == 0 else 0)
            genomic = fasta.fetch_1based(
                str(row.chr),
                one_based_position - half,
                one_based_position + half,
            )
            oriented = genomic if row.strand == "+" else reverse_complement(genomic)
            genomic_contexts.append(genomic)
            contexts.append(oriented)
            if oriented[half] != "A" and len(bad_centres) < 20:
                bad_centres.append(
                    {
                        "chr": str(row.chr),
                        "gpos": int(row.gpos),
                        "strand": str(row.strand),
                        "context": oriented,
                    }
                )

    out[f"context_{sequence_window}"] = contexts
    out[f"genomic_context_{sequence_window}"] = genomic_contexts
    centre = half
    out["kmer_5"] = [seq[centre - 2 : centre + 3] for seq in contexts]
    out["kmer_7"] = [seq[centre - 3 : centre + 4] for seq in contexts]
    out["kmer_9"] = [seq[centre - 4 : centre + 5] for seq in contexts]
    out["is_drach"] = out["kmer_5"].map(is_drach).astype(np.int8)
    out["drach_subtype"] = np.where(
        out["is_drach"].eq(1), out["kmer_5"], "non_DRACH"
    )

    for offset in range(-half, half + 1):
        column = "base_0" if offset == 0 else (
            f"base_m{abs(offset)}" if offset < 0 else f"base_p{offset}"
        )
        out[column] = [seq[centre + offset] for seq in contexts]

    for width in (5, 9, 11):
        radius = width // 2
        kmers = [seq[centre - radius : centre + radius + 1] for seq in contexts]
        out[f"gc_fraction_{width}"] = [
            sum(base in "GC" for base in seq) / width for seq in kmers
        ]
        out[f"a_count_{width}"] = [seq.count("A") for seq in kmers]

    out["max_homopolymer_11"] = [
        max_homopolymer_run(seq[centre - 5 : centre + 6]) for seq in contexts
    ]
    out["center_a_run_11"] = [
        centre_a_run(seq[centre - 5 : centre + 6]) for seq in contexts
    ]
    out["sequence_entropy_11"] = [
        shannon_entropy(seq[centre - 5 : centre + 6]) for seq in contexts
    ]
    out["reference_center_is_a"] = [
        int(seq[centre] == "A") for seq in contexts
    ]

    drach_fraction_tp: float | None = None
    drach_fraction_fp: float | None = None
    if "label" in out.columns:
        drach_fraction_tp = float(
            out.loc[out["label"].eq(1), "is_drach"].mean()
        )
        drach_fraction_fp = float(
            out.loc[out["label"].eq(0), "is_drach"].mean()
        )

    sequence_audit = {
        "window": sequence_window,
        "coordinate_base": coordinate_base,
        "non_a_center_count": int((out["reference_center_is_a"] == 0).sum()),
        "non_a_center_examples": bad_centres,
        "drach_fraction_all_candidates": float(out["is_drach"].mean()),
        "drach_fraction_tp": drach_fraction_tp,
        "drach_fraction_fp": drach_fraction_fp,
    }
    return out, sequence_audit
