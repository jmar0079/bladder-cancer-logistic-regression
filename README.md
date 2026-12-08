# Bladder Cancer CD4/CD8 Classifier

A Python research project for preparing two GEO single-cell RNA-sequencing
datasets, training an interpretable logistic-regression model to distinguish
CD4 from CD8 T cells, and evaluating it on a separate dataset. A desktop GUI
provides buttons to run the model and inspect its metrics and gene coefficients.

> **Research/education use only.** This project is not a clinical tool. Its
> cell-level evaluation does not replace independent donor-level validation.

## What the project does

The workflow uses:

- **GSE164378** as the training dataset. It contains RNA and antibody-derived
  tag (ADT) measurements. The preparation script derives CD4/CD8 labels by
  comparing CD4 and CD8 antibody counts.
- **GSE149652** as the external evaluation dataset. The preparation script
  combines its per-sample droplet count matrices and labels cells using the
  CD4/CD8 identity in the sample metadata.
- A **logistic-regression classifier** trained on normalized RNA expression.
  The test data is restricted to the genes selected for training, so both
  datasets use the same features.

Counts are normalized per cell to 10,000 total counts and transformed with
`log1p`. The training preparation retains up to 10,000 cells per class in each
RNA assay and selects up to 5,000 highest-variance genes. The fitted scaler is
learned from training data and then applied to the external test data.

## Current example result

With the included defaults and the downloaded GEO data, the run evaluated
30,604 cells and achieved **84.3% accuracy**. CD4 recall was about **93%** and
CD8 recall about **68%** at the default CD8 probability cutoff of 0.5. This
score is an example from this dataset preparation, not a guarantee of
performance on other samples.

The GUI lets you adjust the CD8 probability cutoff. A lower cutoff can find
more CD8 cells (higher recall) while also increasing false CD8 predictions
(lower precision). Do not choose a cutoff based on the final evaluation labels.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or later
- The GEO raw files described below

Tkinter is included with most standard Python installations. On some Linux
distributions it must be installed separately through the system package
manager.

Install Python dependencies from the project directory:

```powershell
py -m pip install -r requirements.txt
```

## Download the GEO data

Download and extract the supplementary raw archives from NCBI GEO:

- [GSE164378 supplementary files](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378)
- [GSE149652 supplementary files](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149652)

The scripts expect the extracted files in these folders:

```text
data/
  GSE164378_RAW/
    GSM5008737_RNA_3P-matrix.mtx.gz
    GSM5008737_RNA_3P-features.tsv.gz
    GSM5008737_RNA_3P-barcodes.tsv.gz
    ...remaining GSE164378 supplementary files...
  GSE149652_RAW/
    GSM..._droplet_count_matrice.csv.gz
    ...remaining GSE149652 supplementary files...
```

The raw downloads and the much larger generated expression matrices are
intentionally excluded from this Git repository. Data files remain on the
researcher's computer; use the GEO accession pages for the source data and
associated study information.

## Prepare the datasets

Run these commands from the project directory in PowerShell. GSE164378 must be
prepared first because its selected genes define the test feature set.

```powershell
py prepare_gse164378.py ".\data\GSE164378_RAW" `
  --max-genes 5000 `
  --max-cells-per-class 10000 `
  --output-dir .

py prepare_gse149652.py ".\data\GSE149652_RAW" `
  --target cd4_cd8 `
  --genes-from GSE164378_expression.csv `
  --output-dir .
```

Available GSE149652 label targets are `tumor_normal`, `cd4_cd8`, and `treatment`.
For the included classifier, use `cd4_cd8`.

The preparation scripts create these local CSV files:

- `GSE164378_expression.csv` and `GSE164378_labels.csv`
- `GSE149652_expression.csv` and `GSE149652_labels.csv`

The expression matrices use samples/cells as rows and genes as columns. Labels
are stored in a `label` column.

## Run the desktop GUI

```powershell
py research_gui.py
```

The GUI allows you to choose the four CSV inputs and output directory, run
training and external evaluation, and review:

- Overall accuracy and the per-class precision, recall, and F1 score
- The number of test cells and shared genes
- The highest-magnitude model coefficients and their direction
- A run log and an explanation of what to look for

## Build a Windows executable

From Windows, install the build dependencies and run the build script:

```powershell
py -m pip install -r requirements-build.txt
.\build_windows.bat
```

The single-file executable is created at `dist\CellScope.exe`. It includes
Python, the GUI, and the model dependencies, so the recipient does not need to
install Python separately. On first launch, Windows SmartScreen may show a
warning because this educational executable is not code-signed.

For a prebuilt Windows download, see the repository's
[Releases page](https://github.com/jmar0079/bladder-cancer-logistic-regression/releases).

The executable does not contain the GEO datasets or generated expression
matrices. Prepare the CSV files using the steps above, then open
`dist\CellScope.exe` and select those files in the GUI. Its training/evaluation
button remains functional in the packaged app.

## Run from the command line

```powershell
py logistic_regression.py `
  --train-expression GSE164378_expression.csv `
  --train-labels GSE164378_labels.csv `
  --test-expression GSE149652_expression.csv `
  --test-labels GSE149652_labels.csv `
  --train-label-column label `
  --test-label-column label `
  --cd8-threshold 0.5 `
  --top-genes 20 `
  --output-dir output
```

The output directory contains:

- `metrics.json` — accuracy and per-class metrics
- `predictions.csv` — actual and predicted labels for each test cell
- `top_genes.csv` — the top model coefficients
- `gene_coefficients.csv` — coefficients for all shared genes

## Interpreting model output

- **Precision:** Of the cells predicted as a class, the fraction that truly
  belong to that class.
- **Recall:** Of the actual cells in a class, the fraction found by the model.
- **F1 score:** A combined summary of precision and recall.
- **Positive coefficient:** Pushes the binary model toward CD8; a negative
  coefficient pushes it toward CD4.

Coefficients describe associations learned by this model; they do not establish
that a gene causes a cell to have a particular identity. Inspect per-class
metrics, class balance, and prediction errors rather than relying on accuracy
alone. Cells from the same donor or sample may be correlated, so this
cell-level test score is not equivalent to donor-level validation.

## Project files

- `research_gui.py` — desktop interface
- `logistic_regression.py` — model training and evaluation
- `prepare_gse164378.py` — GSE164378 RNA/ADT preprocessing and label creation
- `prepare_gse149652.py` — GSE149652 count-matrix aggregation and label creation
- `requirements.txt` — Python package dependencies

## License and data attribution

The code in this repository is licensed under the MIT License. GEO datasets are
provided by their respective submitters and are not included here; review the
source studies and GEO terms when using or redistributing those data.
