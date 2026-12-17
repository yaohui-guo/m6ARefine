# m6ARefine

**m6ARefine** is a post-detection refinement tool for site-level N6-methyladenosine (m6A) calls from nanopore direct RNA sequencing (DRS). Given site-level read counts from an upstream m6A caller, it extracts 132 detector, sequence-context, and transcript-annotation features and scores each candidate site with a pretrained XGBoost model to filter out false positives while keeping true m6A sites. Although the model and operating cutoffs were developed on HeLa RNA004 calls from Dorado and m6Anet, they can be applied directly to other callers, cell lines, and sequencing chemistries (RNA002 and RNA004) without retraining.

![m6ARefine workflow from candidate features and XGBoost scoring to calibrated site retention](figure/model-workflow.png)

## Installation

Clone the repository and install the package into a clean Python environment (Python 3.11–3.13):

```bash
git clone https://github.com/yaohui-guo/m6ARefine.git
cd m6ARefine

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The pretrained XGBoost model and preprocessing parameters are bundled with the package, so no separate model download is needed. Installing `m6arefine` provides both the `m6arefine` CLI command and `python -m m6arefine`.

### Dependencies

| Package | Supported range | Tested version |
| --- | --- | --- |
| Python | `>=3.11,<3.14` | 3.12.11 |
| NumPy | `>=2.0,<3` | 2.0.1 |
| pandas | `>=2.2,<3` | 2.2.3 |
| SciPy | `>=1.15,<2` | 1.16.1 |
| XGBoost | `>=3.1.2,<4` | 3.1.2 |

On macOS, if XGBoost complains about a missing OpenMP runtime, install `libomp` via Homebrew (`brew install libomp`); see the [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html) for details.

## Reference genome and transcript annotation

m6ARefine requires a matching primary-assembly genome FASTA (indexed with `.fai`) and GENCODE basic GTF annotation:

| Species | Primary-assembly genome FASTA | GENCODE basic GTF |
| --- | --- | --- |
| Human | `GRCh38.primary_assembly.genome.fa` | `gencode.v49.basic.annotation.gtf.gz` |
| Mouse | `GRCm38.primary_assembly.genome.fa` (mm10) | `gencode.vM25.basic.annotation.gtf.gz` |

Download **Genome sequence, primary assembly** and **Basic gene annotation (CHR)** from [Human GENCODE v49](https://www.gencodegenes.org/human/release_49.html) or [Mouse GENCODE vM25](https://www.gencodegenes.org/mouse/release_M25.html), and make sure the assembly and chromosome naming match your upstream caller output.

The FASTA file needs to be uncompressed with an accompanying `.fai` index created by [`samtools faidx`](https://www.htslib.org/doc/samtools-faidx.html), whereas the GTF can be passed either gzipped or uncompressed:

```bash
gzip -dk GRCh38.primary_assembly.genome.fa.gz
samtools faidx GRCh38.primary_assembly.genome.fa
```

Note that scoring only uses the genome FASTA and GTF annotation. The orthogonal assay tables in [`reference_sites/`](reference_sites/) are only needed if you want to reproduce the manuscript benchmarks.

## Input and output

### Input format

Provide a headered, tab-separated file (`.tsv` or `.tsv.gz`) with one row per unique genomic site from a single caller, sample, and upstream read-level threshold. Any extra columns are ignored.

| Column | Description |
| --- | --- |
| `chr` | Chromosome / contig name matching the FASTA (e.g., `chr1`) |
| `gpos` | 1-based genomic coordinate of the candidate site |
| `strand` | `+` or `-` (the reference base must be `A` on `+` and `T` on `-`) |
| `coverage` | Total number of valid reads covering the site |
| `m_calls` | Number of reads called modified (`0 <= m_calls <= coverage`) |

A few practical notes on preparing inputs:

- If your coordinates come from a 0-based BED file, add `1` to the start position.
- Pass the original integer read counts (`coverage` and `m_calls`) from the upstream caller.
- m6ARefine validates that every candidate site is an `A` in transcript orientation and will exit with an error if coordinates or strands are inconsistent with the FASTA.

### Usage and output

```bash
m6arefine \
  --input candidates.tsv.gz \
  --fasta GRCh38.primary_assembly.genome.fa \
  --gtf gencode.v49.basic.annotation.gtf.gz \
  --output refined.tsv.gz \
  --keep all
```

(`python -m m6arefine` can be used interchangeably with `m6arefine`.)

Before scoring, m6ARefine retains candidate sites with `coverage >= 20` and `m_calls / coverage > 0.1`. The output is a 6-column TSV (`.tsv` or `.tsv.gz`) containing the original five columns plus `m6arefine_score`, which is the positive-class XGBoost probability on a 0–1 scale. The original observed modification fraction is unchanged (`m_calls / coverage`).

Use `--keep` to either keep all scored candidates or filter directly at one of the two calibrated operating points:

| `--keep` | Target TP retention (HeLa RNA004 calibration) | Score cutoff |
| --- | ---: | ---: |
| `all` (default) | All scored candidates | — |
| `high_tp` | 99% | `0.0884` |
| `medium_tp` | 80% | `0.5530` |

Exact double-precision cutoffs (`0.08840028196573257` and `0.5529590845108032`) are stored in `m6arefine/model/preprocessing.json`. Actual true-positive retention will vary slightly depending on the caller and dataset. Regardless of `--keep`, the output always has the same six columns.

## Quick start

We include a complete worked example in [`test/RNA004_Dorado_HEK293T.input.tsv.gz`](test/RNA004_Dorado_HEK293T.input.tsv.gz) containing all 12,810 default RNA004 Dorado candidate sites for HEK293T from the manuscript. Assuming the human FASTA (with `.fai`) and GTF are placed in `refs/`, run from the repository root:

```bash
m6arefine \
  --input test/RNA004_Dorado_HEK293T.input.tsv.gz \
  --fasta refs/GRCh38.primary_assembly.genome.fa \
  --gtf refs/gencode.v49.basic.annotation.gtf.gz \
  --output test/RNA004_Dorado_HEK293T.actual.tsv.gz

python test/check_example.py test/RNA004_Dorado_HEK293T.actual.tsv.gz
```

The output should contain 12,810 scored sites, with 10,098 sites passing the `high_tp` cutoff and 6,496 passing the `medium_tp` cutoff. To write only the filtered subset directly, add `--keep high_tp` or `--keep medium_tp`.

The full expected output is provided in [`test/RNA004_Dorado_HEK293T.expected.tsv.gz`](test/RNA004_Dorado_HEK293T.expected.tsv.gz); its first three rows look like this:

```tsv
chr	gpos	strand	coverage	m_calls	m6arefine_score
chr1	998995	-	77	30	0.88272929191589355
chr1	999043	-	76	34	0.89778810739517212
chr1	1217083	-	46	5	0.24406290054321289
```

See [`test/README.md`](test/README.md) for more details.

## Results

**TP retention and FP removal in HeLa**

![True-positive retention and false-positive removal in HeLa at the High TP and Medium TP cutoffs](figure/hela-refinement.png)

**Inter-isoform signal differences**

<img src="figure/inter-isoform-signal.jpg" width="480" alt="Ranked inter-isoform differences in current mean and variance for retained, removed, and background sites">

## Study data

- [`scored_sites/`](scored_sites/): precomputed m6ARefine scores for all 90 evaluation datasets at default upstream thresholds (81 cross-caller/cell-line transfer datasets and 9 K562 RNA002 datasets for peak-level validation).
- [`reference_sites/`](reference_sites/): standardized orthogonal benchmark tables used in the paper (7 single-base GLORI / m6ACE-seq references and K562 strand-specific MeRIP-seq consensus peaks).

## Citation

If you use m6ARefine in your research, please cite:

> *m6ARefine improves the precision of nanopore m6A detection by integrating read-count, sequence, and transcript-annotation evidence.* (Manuscript in preparation; publication details will be updated once available.)

## License

Released under the [MIT License](LICENSE).
