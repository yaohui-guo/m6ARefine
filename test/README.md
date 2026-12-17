# HEK293T RNA004 Dorado example

[`RNA004_Dorado_HEK293T.input.tsv.gz`](RNA004_Dorado_HEK293T.input.tsv.gz) provides the five required input columns for all 12,810 default RNA004 Dorado candidate sites in HEK293T (read-level probability cutoff `0.5`) used in the manuscript.

Follow the [quick start](../README.md#quick-start) instructions in the main README to score these candidates with human GRCh38 and GENCODE v49, then run `check_example.py` on your output file. The verification script compares your results against the expected output in [`RNA004_Dorado_HEK293T.expected.tsv.gz`](RNA004_Dorado_HEK293T.expected.tsv.gz), checking that the five input columns, predicted scores (within `1e-7`), and retained site sets at both the `high_tp` and `medium_tp` cutoffs match.
