# Cell-line benchmark reference tables

This directory provides the standardized orthogonal m6A reference datasets used for evaluation in the manuscript.

### Site-level references (GLORI and m6ACE-seq)

The seven site-level files are gzipped, headered TSVs that can be joined directly to scored candidates on `chr`, `gpos`, and `strand`:

| Column | Description |
| --- | --- |
| `chr` | Reference chromosome / contig |
| `gpos` | 1-based genomic coordinate |
| `strand` | `+` or `-` |
| `reference_value` | GLORI methylation fraction, or `1` for binary m6ACE-seq positive calls |

By default, sites with `reference_value > 0.1` are treated as reference-positive, and candidates absent from that set are treated as reference-negative.

### Peak-level reference (K562 MeRIP-seq)

`K562_MeRIP-seq_GRCh38.bed.gz` is a headerless BED6 file (0-based, half-open intervals) containing strand-specific consensus MeRIP-seq peaks. To test whether a 1-based candidate site falls inside a peak, check whether `gpos - 1` overlaps a peak on the same chromosome and strand.

### Data sources

| Cell line | Assembly | Assay and source |
| --- | --- | --- |
| HeLa | GRCh38 | GLORI, [GSE210563](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210563) |
| HEK293T | GRCh38 | GLORI, [GSE210563](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210563) |
| mESC | GRCm38 | GLORI, [GSE210563](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210563) |
| A549 | GRCh38 | GLORI, [GSE290408](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290408) |
| H9 | GRCh38 | GLORI, [GSE290408](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290408) |
| HepG2 | GRCh38 | GLORI, [GSE344149](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE344149) |
| HCT116 | GRCh38 | Binary m6ACE-seq (4,669 sites from SG-NEx Supplementary Table 13), [Chen et al.](https://doi.org/10.1038/s41592-025-02623-4) |
| K562 | GRCh38 | MeRIP-seq (40,005 consensus peaks from GSM6219613 and GSM6219614), [GSE205709](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205709) |
