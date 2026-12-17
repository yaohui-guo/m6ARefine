# Precomputed study scores

This directory contains gzipped, headered TSV files named `<chemistry>_<caller>_<cell_line>.tsv.gz` for all 90 evaluation datasets in the manuscript at default upstream thresholds. Each file contains all eligible candidate sites (`coverage >= 20` and `m_calls / coverage > 0.1`, including those below the refinement cutoffs) with six columns: `chr`, `gpos` (1-based genomic coordinate), `strand`, `coverage`, `m_calls`, and `m6arefine_score`.

| Category | Files | Description |
| --- | ---: | --- |
| Transfer evaluation | 81 | Default-threshold transfer datasets across callers, cell lines, and chemistries (63 RNA002, 18 RNA004) |
| K562 peak validation | 9 | K562 RNA002 datasets across nine callers used for MeRIP-seq peak-level validation |
