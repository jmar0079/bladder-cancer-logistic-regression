import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy.io import mmread


def read_10x(raw_dir: Path, prefix: str):
    barcodes = pd.read_csv(
        raw_dir / f"{prefix}-barcodes.tsv.gz",
        sep="\t",
        header=None,
    )[0].astype(str)
    features = pd.read_csv(
        raw_dir / f"{prefix}-features.tsv.gz",
        sep="\t",
        header=None,
    )
    matrix = mmread(raw_dir / f"{prefix}-matrix.mtx.gz").tocsr()
    return barcodes.tolist(), features.iloc[:, 0].astype(str).tolist(), matrix


def normalize_log1p(matrix):
    library_sizes = np.asarray(matrix.sum(axis=0)).ravel()
    scale = np.divide(
        10000.0,
        library_sizes,
        out=np.zeros_like(library_sizes, dtype=np.float64),
        where=library_sizes > 0,
    )
    normalized = matrix @ sparse.diags(scale)
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare GSE164378 RNA counts and CD4/CD8 labels from CITE-seq data."
    )
    parser.add_argument("raw_dir", help="GSE164378 raw data folder")
    parser.add_argument(
        "--max-genes", type=int, default=5000,
        help="Maximum highest-variance RNA features",
    )
    parser.add_argument(
        "--max-cells-per-class", type=int, default=10000,
        help="Maximum cells to retain in each CD4/CD8 class",
    )
    parser.add_argument(
        "--output-dir", default=".", help="Output directory",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    datasets = (
        ("GSM5008737_RNA_3P", "GSM5008738_ADT_3P", ("CD4-1", "CD4-2"), ("CD8",)),
        ("GSM5008740_RNA_5P", "GSM5008741_ADT_5P", ("CD4-1",), ("CD8",)),
    )

    labeled_parts = []
    variance = None
    gene_names = None

    for rna_prefix, adt_prefix, cd4_names, cd8_names in datasets:
        rna_barcodes, rna_genes, rna = read_10x(raw_dir, rna_prefix)
        adt_barcodes, adt_features, adt = read_10x(raw_dir, adt_prefix)
        if rna_barcodes != adt_barcodes:
            raise ValueError(
                f"RNA and ADT barcodes do not align for {rna_prefix}"
            )
        rna = normalize_log1p(rna)

        def feature_indices(names):
            return [
                index for index, feature in enumerate(adt_features)
                if feature in names
            ]

        cd4_indices = feature_indices(cd4_names)
        cd8_indices = feature_indices(cd8_names)
        if not cd4_indices or not cd8_indices:
            raise ValueError(
                f"CD4 or CD8 antibody features missing for {adt_prefix}"
            )

        cd4_scores = np.asarray(adt[cd4_indices, :].sum(axis=0)).ravel()
        cd8_scores = np.asarray(adt[cd8_indices, :].sum(axis=0)).ravel()
        cd4_mask = cd4_scores > cd8_scores
        cd8_mask = cd8_scores > cd4_scores

        for label, mask in (("CD4", cd4_mask), ("CD8", cd8_mask)):
            indices = np.flatnonzero(mask)
            if args.max_cells_per_class > 0 and len(indices) > args.max_cells_per_class:
                rng = np.random.default_rng(42)
                indices = rng.choice(indices, args.max_cells_per_class, replace=False)
            rna_subset = rna[:, indices]
            if len(labeled_parts) == 0:
                gene_names = rna_genes
                variance = np.asarray(
                    rna_subset.power(2).mean(axis=1)
                    - np.square(rna_subset.mean(axis=1))
                ).ravel()
            else:
                subset_variance = np.asarray(
                    rna_subset.power(2).mean(axis=1)
                    - np.square(rna_subset.mean(axis=1))
                ).ravel()
                variance += subset_variance

            labeled_parts.append(
                (
                    label,
                    rna_barcodes,
                    rna_genes,
                    rna_subset,
                    indices,
                )
            )

    if gene_names is None:
        raise ValueError("No CD4/CD8 cells were identified")

    top_count = min(args.max_genes, len(gene_names))
    top_indices = np.argsort(variance)[-top_count:]
    top_indices = np.sort(top_indices)
    top_gene_names = [gene_names[index] for index in top_indices]

    expression_parts = []
    label_rows = []
    for label, rna_barcodes, rna_genes, rna_subset, indices in labeled_parts:
        selected = rna_subset[top_indices, :].toarray().astype(np.float32)
        frame = pd.DataFrame(
            selected.T,
            index=[f"{label}_{rna_barcodes[index]}" for index in indices],
            columns=top_gene_names,
        )
        expression_parts.append(frame)
        label_rows.extend((sample, label) for sample in frame.index)

    expression = pd.concat(expression_parts, axis=0)
    labels = pd.DataFrame(label_rows, columns=["sample", "label"]).set_index("sample")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    expression.to_csv(output_dir / "GSE164378_expression.csv")
    labels.to_csv(output_dir / "GSE164378_labels.csv")

    print(f"Cells/samples: {len(expression)}")
    print(f"Genes/features: {expression.shape[1]}")
    print(labels["label"].value_counts().to_string())
    print(f"Expression: {output_dir / 'GSE164378_expression.csv'}")
    print(f"Labels: {output_dir / 'GSE164378_labels.csv'}")


if __name__ == "__main__":
    main()
