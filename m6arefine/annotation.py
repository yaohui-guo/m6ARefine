#!/usr/bin/env python3
"""Extract m6ACali-style site features from a stranded GENCODE GTF.

The implementation mirrors the public ``predictiveFeatures`` package used by
m6ACali where that behavior is well-defined:

* genomic intervals are 1-based and closed;
* region-list properties are averaged when a site maps to multiple
  transcripts/genes;
* lengths and distances are encoded as ``log2(value + 1)``;
* an unmapped region has overlap/length/position/distance values of zero;
* distances and relative positions follow the annotated transcript strand.

Unlike a transcript-ID join, this module never duplicates a site into multiple
training rows.  It accumulates all compatible annotations and returns one row
per input site, which avoids giving multi-isoform loci extra model weight.
"""

from __future__ import annotations

import gzip
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


M6ACALI_REGION_NAMES = (
    "exons",
    "introns",
    "exonicFivePrimeUTR",
    "fullFivePrimeUTR",
    "exonicCDS",
    "fullCDS",
    "exonicThreePrimeUTR",
    "fullThreePrimeUTR",
    "exonicTranscripts",
    "fullTranscripts",
    "intronicTranscripts",
    "exonicGenes",
    "fullGenes",
    "promoters",
)

M6ACALI_REGION_PROPERTIES = (
    "overlap",
    "log2_length",
    "relativePOS",
    "log2_dist5prime",
    "log2_dist3prime",
)

# Exact 40-column matrix present in the authors' archived
# selection_SYSY_rm_gc_dist.rds.  Their manuscript code first removed every
# package column matching ``GC|dist`` and this is the resulting variable order
# after invariant columns were absent/ignored.
M6ACALI_SOURCE_40_COLUMNS = (
    "log2_length_exons",
    "log2_length_exonicTranscripts",
    "log2_GeneExonNumber",
    "log2_length_exonicCDS",
    "log2_length_fullTranscripts",
    "log2_length_exonicGenes",
    "log2_TxIsoformNumber",
    "relativePOS_exonicCDS",
    "relativePOS_fullTranscripts",
    "relativePOS_exonicGenes",
    "relativePOS_fullGenes",
    "log2_length_fullGenes",
    "relativePOS_exonicTranscripts",
    "relativePOS_fullCDS",
    "log2_length_fullCDS",
    "relativePOS_exons",
    "MetaTxTopology",
    "log2_length_exonicThreePrimeUTR",
    "overlap_exonicCDS",
    "relativePOS_promoters",
    "log2_length_fullThreePrimeUTR",
    "relativePOS_fullThreePrimeUTR",
    "relativePOS_exonicThreePrimeUTR",
    "log2_length_introns",
    "relativePOS_intronicTranscripts",
    "relativePOS_introns",
    "log2_length_intronicTranscripts",
    "overlap_fullCDS",
    "log2_length_fullFivePrimeUTR",
    "overlap_promoters",
    "log2_length_promoters",
    "log2_length_exonicFivePrimeUTR",
    "relativePOS_fullFivePrimeUTR",
    "relativePOS_exonicFivePrimeUTR",
    "overlap_fullThreePrimeUTR",
    "overlap_intronicTranscripts",
    "overlap_introns",
    "overlap_exonicThreePrimeUTR",
    "overlap_fullFivePrimeUTR",
    "overlap_exonicFivePrimeUTR",
)

# The 13-feature SYSY model reconstructed by the authors' final_models.R from
# the archived reverse-elimination result above.
M6ACALI_SYSY_FINAL_13_COLUMNS = (
    "log2_length_exons",
    "log2_length_exonicTranscripts",
    "relativePOS_fullTranscripts",
    "log2_length_fullTranscripts",
    "log2_GeneExonNumber",
    "relativePOS_exonicGenes",
    "log2_length_exonicCDS",
    "log2_length_exonicGenes",
    "relativePOS_fullGenes",
    "relativePOS_exonicCDS",
    "log2_TxIsoformNumber",
    "relativePOS_exonicTranscripts",
    "log2_length_fullGenes",
)


@dataclass(frozen=True, order=True)
class Segment:
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class GeneRecord:
    gene_id: str
    chrom: str
    strand: str
    start: int
    end: int
    gene_type: str
    gene_name: str
    exons: list[Segment] = field(default_factory=list)
    transcript_count: int = 0


@dataclass
class TranscriptRecord:
    transcript_id: str
    gene_id: str
    chrom: str
    strand: str
    start: int
    end: int
    transcript_type: str
    is_mane_select: bool
    is_ensembl_canonical: bool
    is_gencode_primary: bool
    selected_by_span: bool
    exons: list[Segment] = field(default_factory=list)
    cds: list[Segment] = field(default_factory=list)
    utr: list[Segment] = field(default_factory=list)
    start_codons: list[Segment] = field(default_factory=list)
    stop_codons: list[Segment] = field(default_factory=list)


class PointIndex:
    """Stranded point index supporting fast inclusive interval queries."""

    def __init__(self, frame: pd.DataFrame, coordinate_base: int) -> None:
        self._positions: dict[tuple[str, str], np.ndarray] = {}
        self._row_ids: dict[tuple[str, str], np.ndarray] = {}
        genomic_positions = frame["gpos"].to_numpy(dtype=np.int64)
        if coordinate_base == 0:
            genomic_positions = genomic_positions + 1
        self.site_positions_1based = genomic_positions

        chroms = frame["chr"].astype(str).to_numpy()
        strands = frame["strand"].astype(str).to_numpy()
        for chrom, strand in sorted(set(zip(chroms, strands))):
            row_ids = np.flatnonzero((chroms == chrom) & (strands == strand))
            order = np.argsort(genomic_positions[row_ids], kind="stable")
            key = (chrom, strand)
            self._positions[key] = genomic_positions[row_ids][order]
            self._row_ids[key] = row_ids[order]

    def query(self, chrom: str, strand: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        key = (chrom, strand)
        positions = self._positions.get(key)
        if positions is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        left = int(np.searchsorted(positions, start, side="left"))
        right = int(np.searchsorted(positions, end, side="right"))
        if left == right:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return self._row_ids[key][left:right], positions[left:right]

    def has_point(self, chrom: str, strand: str, start: int, end: int) -> bool:
        key = (chrom, strand)
        positions = self._positions.get(key)
        if positions is None:
            return False
        left = int(np.searchsorted(positions, start, side="left"))
        return left < len(positions) and int(positions[left]) <= end


class RegionAccumulator:
    """Accumulate the package's default mean-over-ambiguities behavior."""

    def __init__(self, n_sites: int) -> None:
        shape = (len(M6ACALI_REGION_NAMES), n_sites)
        self.count = np.zeros(shape, dtype=np.int32)
        self.length_sum = np.zeros(shape, dtype=np.float64)
        self.relative_sum = np.zeros(shape, dtype=np.float64)
        self.dist5_sum = np.zeros(shape, dtype=np.float64)
        self.dist3_sum = np.zeros(shape, dtype=np.float64)
        self._region_index = {
            name: index for index, name in enumerate(M6ACALI_REGION_NAMES)
        }

    def add(
        self,
        region_name: str,
        row_ids: np.ndarray,
        region_length: int,
        transcript_coordinates: np.ndarray,
    ) -> None:
        if row_ids.size == 0:
            return
        region_index = self._region_index[region_name]
        coordinates = np.asarray(transcript_coordinates, dtype=float)
        # mapToTranscripts() is 1-based. predictiveFeatures computes
        # relativePOS as start(map) / region length.
        relative = (coordinates + 1.0) / float(region_length)
        self.count[region_index, row_ids] += 1
        self.length_sum[region_index, row_ids] += float(region_length)
        self.relative_sum[region_index, row_ids] += relative
        self.dist5_sum[region_index, row_ids] += coordinates
        self.dist3_sum[region_index, row_ids] += (
            float(region_length - 1) - coordinates
        )

    def to_frame(self) -> pd.DataFrame:
        columns: dict[str, np.ndarray] = {}
        for region_index, region_name in enumerate(M6ACALI_REGION_NAMES):
            counts = self.count[region_index]
            mapped = counts > 0
            mean_length = np.divide(
                self.length_sum[region_index],
                counts,
                out=np.zeros_like(self.length_sum[region_index]),
                where=mapped,
            )
            mean_relative = np.divide(
                self.relative_sum[region_index],
                counts,
                out=np.zeros_like(self.relative_sum[region_index]),
                where=mapped,
            )
            mean_dist5 = np.divide(
                self.dist5_sum[region_index],
                counts,
                out=np.zeros_like(self.dist5_sum[region_index]),
                where=mapped,
            )
            mean_dist3 = np.divide(
                self.dist3_sum[region_index],
                counts,
                out=np.zeros_like(self.dist3_sum[region_index]),
                where=mapped,
            )
            columns[f"overlap_{region_name}"] = mapped.astype(np.int8)
            columns[f"log2_length_{region_name}"] = np.log2(mean_length + 1.0)
            columns[f"relativePOS_{region_name}"] = mean_relative
            columns[f"log2_dist5prime_{region_name}"] = np.log2(
                np.maximum(mean_dist5, 0.0) + 1.0
            )
            columns[f"log2_dist3prime_{region_name}"] = np.log2(
                np.maximum(mean_dist3, 0.0) + 1.0
            )
            columns[f"annotation_count_{region_name}"] = counts
        return pd.DataFrame(columns)


def m6acali_feature_columns(include_overlap: bool = True) -> list[str]:
    """Return the source-style region-property feature column names."""
    properties = M6ACALI_REGION_PROPERTIES
    if not include_overlap:
        properties = tuple(p for p in properties if p != "overlap")
    return [
        f"{property_name}_{region_name}"
        for region_name in M6ACALI_REGION_NAMES
        for property_name in properties
    ]


def _attribute(attributes: str, key: str, default: str = "") -> str:
    marker = f'{key} "'
    start = attributes.find(marker)
    if start < 0:
        return default
    start += len(marker)
    end = attributes.find('"', start)
    if end < 0:
        return default
    return attributes[start:end]


def _deduplicate_segments(segments: Iterable[Segment]) -> list[Segment]:
    return [Segment(start, end) for start, end in sorted({(s.start, s.end) for s in segments})]


def _ordered_segments(segments: Sequence[Segment], strand: str) -> list[Segment]:
    unique = _deduplicate_segments(segments)
    return sorted(unique, key=lambda segment: segment.start, reverse=strand == "-")


def _region_site_coordinates(
    point_index: PointIndex,
    chrom: str,
    strand: str,
    segments: Sequence[Segment],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Map sites to a possibly spliced region and average duplicate mappings."""
    ordered = _ordered_segments(segments, strand)
    if not ordered:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=float),
            0,
        )

    region_length = sum(segment.length for segment in ordered)
    coordinate_lists: dict[int, list[float]] = defaultdict(list)
    offset = 0
    for segment in ordered:
        row_ids, positions = point_index.query(
            chrom, strand, segment.start, segment.end
        )
        if row_ids.size:
            if strand == "+":
                local = positions - segment.start
            else:
                local = segment.end - positions
            for row_id, coordinate in zip(row_ids, local + offset):
                coordinate_lists[int(row_id)].append(float(coordinate))
        offset += segment.length

    if not coordinate_lists:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=float),
            region_length,
        )
    row_ids = np.fromiter(sorted(coordinate_lists), dtype=np.int64)
    coordinates = np.fromiter(
        (float(np.mean(coordinate_lists[int(row_id)])) for row_id in row_ids),
        dtype=float,
    )
    return row_ids, coordinates, region_length


def _position_to_region_coordinate(
    position: int,
    segments: Sequence[Segment],
    strand: str,
) -> float:
    """Map one genomic base to a spliced, zero-based region coordinate."""
    ordered = _ordered_segments(segments, strand)
    coordinates: list[float] = []
    offset = 0
    for segment in ordered:
        if segment.start <= position <= segment.end:
            local = (
                position - segment.start
                if strand == "+"
                else segment.end - position
            )
            coordinates.append(float(offset + local))
        offset += segment.length
    return float(np.mean(coordinates)) if coordinates else float("nan")


def _add_region_object(
    accumulator: RegionAccumulator,
    point_index: PointIndex,
    region_name: str,
    chrom: str,
    strand: str,
    segments: Sequence[Segment],
) -> tuple[np.ndarray, np.ndarray, int]:
    row_ids, coordinates, length = _region_site_coordinates(
        point_index, chrom, strand, segments
    )
    if length:
        accumulator.add(region_name, row_ids, length, coordinates)
    return row_ids, coordinates, length


def _transcript_introns(exons: Sequence[Segment]) -> list[Segment]:
    ordered = sorted(_deduplicate_segments(exons), key=lambda segment: segment.start)
    introns: list[Segment] = []
    for left, right in zip(ordered, ordered[1:]):
        start = left.end + 1
        end = right.start - 1
        if start <= end:
            introns.append(Segment(start, end))
    return introns


def _transcript_promoter(
    transcript: TranscriptRecord,
    upstream: int = 2_000,
    downstream: int = 200,
) -> Segment:
    """Match GenomicFeatures::promoters default transcript-oriented window."""
    if transcript.strand == "+":
        return Segment(
            transcript.start - upstream,
            transcript.start + downstream - 1,
        )
    return Segment(
        transcript.end - downstream + 1,
        transcript.end + upstream,
    )


def _split_utrs(transcript: TranscriptRecord) -> tuple[list[Segment], list[Segment]]:
    """Split generic GENCODE UTR rows into transcript-oriented 5' and 3' UTRs."""
    utrs = _deduplicate_segments(transcript.utr)
    cds = _deduplicate_segments(transcript.cds)
    if not utrs or not cds:
        return [], []
    cds_start = min(segment.start for segment in cds)
    cds_end = max(segment.end for segment in cds)
    five_prime: list[Segment] = []
    three_prime: list[Segment] = []
    for segment in utrs:
        if transcript.strand == "+":
            if segment.end < cds_start:
                five_prime.append(segment)
            elif segment.start > cds_end:
                three_prime.append(segment)
        else:
            if segment.start > cds_end:
                five_prime.append(segment)
            elif segment.end < cds_start:
                three_prime.append(segment)
    return five_prime, three_prime


def _signed_log2(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log2(np.abs(values) + 1.0)


def _mean_by_count(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return np.divide(
        values,
        counts,
        out=np.full_like(values, np.nan, dtype=float),
        where=counts > 0,
    )


def add_gencode_structure_features(
    frame: pd.DataFrame,
    gtf_path: Path,
    coordinate_base: int = 1,
    nearest_junction_scope: str = "selected_transcripts",
) -> tuple[pd.DataFrame, dict[str, object], list[str], list[str]]:
    """Add source-faithful and extended transcript-structure features.

    Returns ``(augmented_frame, audit, paper_numeric, extended_numeric)``.
    """
    if coordinate_base not in (0, 1):
        raise ValueError("coordinate_base must be 0 or 1")
    if nearest_junction_scope not in {"selected_transcripts", "full_reference"}:
        raise ValueError("Unknown nearest-junction scope")
    if not gtf_path.is_file():
        raise FileNotFoundError(f"GTF not found: {gtf_path}")
    required = {"chr", "gpos", "strand"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing site columns for GTF annotation: {sorted(missing)}")

    out = frame.reset_index(drop=True).copy()
    point_index = PointIndex(out, coordinate_base)
    genes: dict[str, GeneRecord] = {}
    transcripts: dict[str, TranscriptRecord] = {}
    feature_counts: Counter[str] = Counter()
    gtf_headers: list[str] = []
    reference_junctions: dict[tuple[str, str], set[int]] = defaultdict(set)
    previous_reference_exon: dict[str, tuple[str, str, int, int]] = {}

    open_gtf = gzip.open if gtf_path.suffix == ".gz" else open
    with open_gtf(gtf_path, "rt", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if raw_line.startswith("#"):
                if len(gtf_headers) < 20:
                    gtf_headers.append(raw_line.rstrip("\n"))
                continue
            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Malformed GTF line {line_number}: expected 9 fields")
            chrom, _, feature, start_text, end_text, _, strand, _, attributes = fields
            feature_counts[feature] += 1
            if strand not in {"+", "-"}:
                continue
            if feature not in {
                "gene",
                "transcript",
                "exon",
                "CDS",
                "UTR",
                "start_codon",
                "stop_codon",
            }:
                continue
            start = int(start_text)
            end = int(end_text)

            # Nearest splice-junction distance must not depend on which other
            # sites happen to be annotated in this batch.  The legacy default
            # remains available for exact historical reproduction.
            if feature == "exon" and nearest_junction_scope == "full_reference":
                ref_id = _attribute(attributes, "transcript_id")
                previous = previous_reference_exon.get(ref_id)
                if previous is not None:
                    prev_chrom, prev_strand, prev_start, prev_end = previous
                    if (prev_chrom, prev_strand) != (chrom, strand):
                        raise ValueError(f"Reference transcript changes chromosome/strand: {ref_id}")
                    if start > prev_end:
                        intron_start, intron_end = prev_end + 1, start - 1
                    elif end < prev_start:
                        intron_start, intron_end = end + 1, prev_start - 1
                    elif (start, end) == (prev_start, prev_end):
                        continue
                    else:
                        raise ValueError(f"Overlapping/unordered reference exons: {ref_id}")
                    if intron_end >= intron_start:
                        reference_junctions[(chrom, strand)].update((intron_start, intron_end))
                previous_reference_exon[ref_id] = (chrom, strand, start, end)

            if feature == "gene":
                if not point_index.has_point(chrom, strand, start, end):
                    continue
                gene_id = _attribute(attributes, "gene_id")
                if not gene_id:
                    continue
                genes[gene_id] = GeneRecord(
                    gene_id=gene_id,
                    chrom=chrom,
                    strand=strand,
                    start=start,
                    end=end,
                    gene_type=_attribute(attributes, "gene_type"),
                    gene_name=_attribute(attributes, "gene_name"),
                )
                continue

            if feature == "transcript":
                gene_id = _attribute(attributes, "gene_id")
                if gene_id in genes:
                    genes[gene_id].transcript_count += 1
                span_hit = point_index.has_point(chrom, strand, start, end)
                if strand == "+":
                    promoter_start = start - 2_000
                    promoter_end = start + 199
                else:
                    promoter_start = end - 199
                    promoter_end = end + 2_000
                promoter_hit = point_index.has_point(
                    chrom, strand, promoter_start, promoter_end
                )
                if not (span_hit or promoter_hit):
                    continue
                transcript_id = _attribute(attributes, "transcript_id")
                if not transcript_id:
                    continue
                transcripts[transcript_id] = TranscriptRecord(
                    transcript_id=transcript_id,
                    gene_id=gene_id,
                    chrom=chrom,
                    strand=strand,
                    start=start,
                    end=end,
                    transcript_type=_attribute(attributes, "transcript_type"),
                    is_mane_select='tag "MANE_Select"' in attributes,
                    is_ensembl_canonical='tag "Ensembl_canonical"' in attributes,
                    is_gencode_primary='tag "GENCODE_Primary"' in attributes,
                    selected_by_span=span_hit,
                )
                continue

            gene_id = _attribute(attributes, "gene_id")
            transcript_id = _attribute(attributes, "transcript_id")
            segment = Segment(start, end)
            if feature == "exon" and gene_id in genes:
                genes[gene_id].exons.append(segment)
            transcript = transcripts.get(transcript_id)
            if transcript is None:
                continue
            if feature == "exon":
                transcript.exons.append(segment)
            elif feature == "CDS":
                transcript.cds.append(segment)
            elif feature == "UTR":
                transcript.utr.append(segment)
            elif feature == "start_codon":
                transcript.start_codons.append(segment)
            elif feature == "stop_codon":
                transcript.stop_codons.append(segment)

            if line_number % 1_000_000 == 0:
                print(
                    f"Parsed {line_number:,} GTF lines; selected "
                    f"{len(genes):,} genes and {len(transcripts):,} transcripts",
                    file=sys.stderr,
                    flush=True,
                )

    n_sites = len(out)
    accumulator = RegionAccumulator(n_sites)

    # Global exon ranges in TxDb are unique ranges rather than one copy per
    # transcript, so exact duplicate GTF exon rows are removed here.
    global_exons: dict[tuple[str, str, int, int], Segment] = {}
    for gene in genes.values():
        for exon in gene.exons:
            global_exons[(gene.chrom, gene.strand, exon.start, exon.end)] = exon
    for (chrom, strand, _, _), exon in global_exons.items():
        _add_region_object(
            accumulator, point_index, "exons", chrom, strand, [exon]
        )

    n_coding_transcripts = np.zeros(n_sites, dtype=np.int32)
    n_complete_coding_transcripts = np.zeros(n_sites, dtype=np.int32)
    nearest_junctions: dict[tuple[str, str], set[int]] = defaultdict(set)
    start_signed_sum = np.zeros(n_sites, dtype=float)
    start_abs_sum = np.zeros(n_sites, dtype=float)
    start_count = np.zeros(n_sites, dtype=np.int32)
    stop_signed_sum = np.zeros(n_sites, dtype=float)
    stop_abs_sum = np.zeros(n_sites, dtype=float)
    stop_count = np.zeros(n_sites, dtype=np.int32)

    for transcript in transcripts.values():
        exons = _deduplicate_segments(transcript.exons)
        if not exons:
            continue
        exonic_rows, exonic_coordinates, _ = _add_region_object(
            accumulator,
            point_index,
            "exonicTranscripts",
            transcript.chrom,
            transcript.strand,
            exons,
        )
        _add_region_object(
            accumulator,
            point_index,
            "fullTranscripts",
            transcript.chrom,
            transcript.strand,
            [Segment(transcript.start, transcript.end)],
        )
        _add_region_object(
            accumulator,
            point_index,
            "promoters",
            transcript.chrom,
            transcript.strand,
            [_transcript_promoter(transcript)],
        )

        introns = _transcript_introns(exons)
        if introns:
            _add_region_object(
                accumulator,
                point_index,
                "intronicTranscripts",
                transcript.chrom,
                transcript.strand,
                introns,
            )
        for intron in introns:
            _add_region_object(
                accumulator,
                point_index,
                "introns",
                transcript.chrom,
                transcript.strand,
                [intron],
            )
            nearest_junctions[(transcript.chrom, transcript.strand)].update(
                (intron.start, intron.end)
            )

        five_prime_utr, three_prime_utr = _split_utrs(transcript)
        for exonic_name, full_name, segments in (
            ("exonicFivePrimeUTR", "fullFivePrimeUTR", five_prime_utr),
            ("exonicCDS", "fullCDS", _deduplicate_segments(transcript.cds)),
            ("exonicThreePrimeUTR", "fullThreePrimeUTR", three_prime_utr),
        ):
            if not segments:
                continue
            _add_region_object(
                accumulator,
                point_index,
                exonic_name,
                transcript.chrom,
                transcript.strand,
                segments,
            )
            _add_region_object(
                accumulator,
                point_index,
                full_name,
                transcript.chrom,
                transcript.strand,
                [Segment(
                    min(segment.start for segment in segments),
                    max(segment.end for segment in segments),
                )],
            )

        if transcript.cds and exonic_rows.size:
            n_coding_transcripts[exonic_rows] += 1
        complete_coding = bool(
            transcript.cds
            and transcript.start_codons
            and transcript.stop_codons
        )
        if complete_coding and exonic_rows.size:
            n_complete_coding_transcripts[exonic_rows] += 1

        if exonic_rows.size and (transcript.start_codons or transcript.stop_codons):
            coordinate_by_row = {
                int(row_id): float(coordinate)
                for row_id, coordinate in zip(exonic_rows, exonic_coordinates)
            }
            rows = np.fromiter(coordinate_by_row, dtype=np.int64)
            if transcript.start_codons:
                anchor_position = (
                    min(segment.start for segment in transcript.start_codons)
                    if transcript.strand == "+"
                    else max(segment.end for segment in transcript.start_codons)
                )
                anchor = _position_to_region_coordinate(
                    anchor_position, exons, transcript.strand
                )
                if not np.isnan(anchor):
                    values = np.fromiter(
                        (coordinate_by_row[int(row)] - anchor for row in rows),
                        dtype=float,
                    )
                    start_signed_sum[rows] += values
                    start_abs_sum[rows] += np.abs(values)
                    start_count[rows] += 1
            if transcript.stop_codons:
                anchor_position = (
                    min(segment.start for segment in transcript.stop_codons)
                    if transcript.strand == "+"
                    else max(segment.end for segment in transcript.stop_codons)
                )
                anchor = _position_to_region_coordinate(
                    anchor_position, exons, transcript.strand
                )
                if not np.isnan(anchor):
                    values = np.fromiter(
                        (coordinate_by_row[int(row)] - anchor for row in rows),
                        dtype=float,
                    )
                    stop_signed_sum[rows] += values
                    stop_abs_sum[rows] += np.abs(values)
                    stop_count[rows] += 1

    gene_exon_number_sum = np.zeros(n_sites, dtype=float)
    gene_isoform_number_sum = np.zeros(n_sites, dtype=float)
    gene_span_count = np.zeros(n_sites, dtype=np.int32)
    for gene in genes.values():
        gene_exons = _deduplicate_segments(gene.exons)
        if gene_exons:
            _add_region_object(
                accumulator,
                point_index,
                "exonicGenes",
                gene.chrom,
                gene.strand,
                gene_exons,
            )
        gene_rows, _, _ = _add_region_object(
            accumulator,
            point_index,
            "fullGenes",
            gene.chrom,
            gene.strand,
            [Segment(gene.start, gene.end)],
        )
        if gene_rows.size:
            gene_span_count[gene_rows] += 1
            gene_exon_number_sum[gene_rows] += len(gene_exons)
            gene_isoform_number_sum[gene_rows] += gene.transcript_count

    structure = accumulator.to_frame()
    author_columns = m6acali_feature_columns(include_overlap=True)

    # Package-style extra annotation metrics.
    if nearest_junction_scope == "full_reference":
        nearest_junctions = reference_junctions
    nearest_junction_distance = np.full(n_sites, np.nan, dtype=float)
    for (chrom, strand), boundaries_set in nearest_junctions.items():
        boundaries = np.asarray(sorted(boundaries_set), dtype=np.int64)
        if not boundaries.size:
            continue
        row_ids, positions = point_index.query(
            chrom, strand, int(boundaries[0]), int(boundaries[-1])
        )
        # Include same-strand sites outside the min/max boundary range.
        key_positions = point_index._positions.get((chrom, strand))
        key_rows = point_index._row_ids.get((chrom, strand))
        if key_positions is None or key_rows is None:
            continue
        row_ids, positions = key_rows, key_positions
        insertion = np.searchsorted(boundaries, positions)
        left_index = np.clip(insertion - 1, 0, len(boundaries) - 1)
        right_index = np.clip(insertion, 0, len(boundaries) - 1)
        raw_distance = np.minimum(
            np.abs(positions - boundaries[left_index]),
            np.abs(positions - boundaries[right_index]),
        )
        # GenomicRanges::distance returns zero for adjacent intervals.
        nearest_junction_distance[row_ids] = np.maximum(raw_distance - 1, 0)

    mean_gene_exons = _mean_by_count(gene_exon_number_sum, gene_span_count)
    mean_gene_isoforms = _mean_by_count(gene_isoform_number_sum, gene_span_count)
    structure["log2_NearestDistToJunction"] = np.where(
        np.isnan(nearest_junction_distance),
        0.0,
        np.log2(nearest_junction_distance + 1.0),
    )
    structure["log2_GeneExonNumber"] = np.where(
        np.isnan(mean_gene_exons), 0.0, np.log2(mean_gene_exons + 1.0)
    )
    structure["log2_TxIsoformNumber"] = np.where(
        np.isnan(mean_gene_isoforms), 0.0, np.log2(mean_gene_isoforms + 1.0)
    )
    structure["n_compatible_genes"] = structure[
        "annotation_count_fullGenes"
    ].astype(np.int32)
    structure["n_compatible_transcripts"] = structure[
        "annotation_count_exonicTranscripts"
    ].astype(np.int32)
    structure["n_full_span_transcripts"] = structure[
        "annotation_count_fullTranscripts"
    ].astype(np.int32)
    structure["n_coding_transcripts"] = n_coding_transcripts
    structure["n_complete_coding_transcripts"] = n_complete_coding_transcripts
    structure["coding_transcript_fraction"] = np.divide(
        n_coding_transcripts,
        structure["n_compatible_transcripts"].to_numpy(dtype=float),
        out=np.zeros(n_sites, dtype=float),
        where=structure["n_compatible_transcripts"].to_numpy() > 0,
    )
    structure["complete_coding_transcript_fraction"] = np.divide(
        n_complete_coding_transcripts,
        structure["n_compatible_transcripts"].to_numpy(dtype=float),
        out=np.zeros(n_sites, dtype=float),
        where=structure["n_compatible_transcripts"].to_numpy() > 0,
    )

    start_signed = _mean_by_count(start_signed_sum, start_count)
    start_abs = _mean_by_count(start_abs_sum, start_count)
    stop_signed = _mean_by_count(stop_signed_sum, stop_count)
    stop_abs = _mean_by_count(stop_abs_sum, stop_count)
    structure["signed_log2_distance_to_start_codon"] = _signed_log2(start_signed)
    structure["log2_abs_distance_to_start_codon"] = np.log2(start_abs + 1.0)
    structure["signed_log2_distance_to_stop_codon"] = _signed_log2(stop_signed)
    structure["log2_abs_distance_to_stop_codon"] = np.log2(stop_abs + 1.0)
    structure["n_start_codon_mappings"] = start_count
    structure["n_stop_codon_mappings"] = stop_count

    overlap_5 = structure["overlap_exonicFivePrimeUTR"].to_numpy(dtype=np.int8)
    overlap_cds = structure["overlap_exonicCDS"].to_numpy(dtype=np.int8)
    overlap_3 = structure["overlap_exonicThreePrimeUTR"].to_numpy(dtype=np.int8)
    structure["MetaTxTopology"] = (
        structure["relativePOS_exonicFivePrimeUTR"].to_numpy() * overlap_5
        + (1.0 + structure["relativePOS_exonicCDS"].to_numpy()) * overlap_cds
        + (2.0 + structure["relativePOS_exonicThreePrimeUTR"].to_numpy())
        * overlap_3
    ) / 3.0

    region_categories: list[str] = []
    region_ambiguity = overlap_5 + overlap_cds + overlap_3
    exon_overlap = structure["overlap_exons"].to_numpy(dtype=np.int8)
    intron_overlap = structure["overlap_introns"].to_numpy(dtype=np.int8)
    for index in range(n_sites):
        if region_ambiguity[index] > 1:
            category = "ambiguous_coding_region"
        elif overlap_5[index]:
            category = "5UTR"
        elif overlap_cds[index]:
            category = "CDS"
        elif overlap_3[index]:
            category = "3UTR"
        elif exon_overlap[index]:
            category = "noncoding_exon"
        elif intron_overlap[index]:
            category = "intron"
        else:
            category = "intergenic"
        region_categories.append(category)
    structure["annotation_region"] = region_categories
    structure["multi_gene_overlap"] = (
        structure["n_compatible_genes"].to_numpy() > 1
    ).astype(np.int8)
    structure["multi_transcript_mapping"] = (
        structure["n_compatible_transcripts"].to_numpy() > 1
    ).astype(np.int8)

    # Attach all columns without changing row order or site cardinality.
    if len(structure) != len(out):
        raise RuntimeError("GTF feature table changed candidate row count")
    out = pd.concat([out, structure], axis=1)

    bad_relative = []
    for column in (c for c in author_columns if c.startswith("relativePOS_")):
        values = out[column].to_numpy(dtype=float)
        if np.nanmin(values) < -1e-9 or np.nanmax(values) > 1.0 + 1e-9:
            bad_relative.append(column)
    if bad_relative:
        raise RuntimeError(
            "Transcript-relative features escaped [0, 1]: "
            + ", ".join(bad_relative)
        )

    extended_numeric = [
        "log2_NearestDistToJunction",
        "log2_GeneExonNumber",
        "log2_TxIsoformNumber",
        "MetaTxTopology",
        "n_compatible_genes",
        "n_compatible_transcripts",
        "n_full_span_transcripts",
        "n_coding_transcripts",
        "n_complete_coding_transcripts",
        "coding_transcript_fraction",
        "complete_coding_transcript_fraction",
        "signed_log2_distance_to_start_codon",
        "log2_abs_distance_to_start_codon",
        "signed_log2_distance_to_stop_codon",
        "log2_abs_distance_to_stop_codon",
        "n_start_codon_mappings",
        "n_stop_codon_mappings",
        "multi_gene_overlap",
        "multi_transcript_mapping",
    ] + [
        f"annotation_count_{region_name}"
        for region_name in M6ACALI_REGION_NAMES
    ]

    category_counts = Counter(region_categories)
    audit: dict[str, object] = {
        "gtf": str(gtf_path),
        "gtf_size_bytes": gtf_path.stat().st_size,
        "gtf_header": gtf_headers,
        "coordinate_base": coordinate_base,
        "gtf_feature_counts": dict(feature_counts),
        "selected_genes": len(genes),
        "nearest_junction_scope": nearest_junction_scope,
        "nearest_junction_boundary_count": sum(len(v) for v in nearest_junctions.values()),
        "selected_transcripts": len(transcripts),
        "selected_transcripts_by_span": sum(
            transcript.selected_by_span for transcript in transcripts.values()
        ),
        "selected_transcripts_by_promoter_only": sum(
            not transcript.selected_by_span
            for transcript in transcripts.values()
        ),
        "selected_transcripts_with_exons": sum(
            bool(transcript.exons) for transcript in transcripts.values()
        ),
        "selected_complete_coding_transcripts": sum(
            bool(
                transcript.cds
                and transcript.start_codons
                and transcript.stop_codons
            )
            for transcript in transcripts.values()
        ),
        "unique_selected_gene_exons": len(global_exons),
        "candidate_region_counts": dict(category_counts),
        "candidate_exon_overlap_fraction": float(
            structure["overlap_exons"].mean()
        ),
        "candidate_exonic_transcript_fraction": float(
            structure["overlap_exonicTranscripts"].mean()
        ),
        "candidate_gene_span_fraction": float(
            structure["overlap_fullGenes"].mean()
        ),
        "candidate_multi_transcript_fraction": float(
            structure["multi_transcript_mapping"].mean()
        ),
        "author_ambiguity_rule": (
            "mean across compatible same-strand regions; any overlap maps to 1"
        ),
        "unmapped_numeric_rule": "zero for m6ACali source-style features",
        "region_types": list(M6ACALI_REGION_NAMES),
        "region_properties": list(M6ACALI_REGION_PROPERTIES),
    }
    return out, audit, author_columns, extended_numeric
