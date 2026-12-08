import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def infer_label(filename: str, target: str) -> str:
    name = filename.lower()
    if target == "tumor_normal":
        if "_tumor_" in name:
            return "Tumor"
        if "_normal_" in name:
            return "Normal"
        if "_healthy_" in name:
            return "Normal"
        return "Unknown"
    if target == "cd4_cd8":
        if "_cd4_" in name:
            return "CD4"
        if "_cd8_" in name:
            return "CD8"
        return "Unknown"
    if target == "treatment":
        if "_anti-pd-l1_" in name:
            return "Anti-PD-L1"
        if "_chemo_" in name:
            return "Chemo"
        if "_untreated_" in name:
            return "Untreated"
        return "Unknown"
    raise ValueError(f"Unsupported target: {target}")


def read_metadata(count_path: Path) -> pd.DataFrame | None:
    metadata_path = count_path.name.replace(
        "droplet_count_matrice.csv.gz",
        "droplet_cellinfo_matrice.csv.gz",
    )
    metadata_path = count_path.with_name(metadata_path)
    if not metadata_path.exists():
        return None
    metadata = pd.read_csv(metadata_path, compression="gzip")
    if "index" not in metadata.columns:
        raise ValueError(f"Metadata has no 'index' column: {metadata_path}")
    return metadata.set_index("index")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine GSE149652 droplet count matrices into training/test CSV files."
    )
    parser.add_argument(
        "raw_dir",
        help="Folder containing GSE149652 *_droplet_count_matrice.csv.gz files",
    )
    parser.add_argument(
        "--target",
        choices=("tumor_normal", "cd4_cd8", "treatment"),
        default="tumor_normal",
        help="Label to derive from the dataset",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Do not normalize counts per cell or apply log1p",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=1,
        help="Minimum number of cells a gene must appear in",
    )
    parser.add_argument(
        "--max-genes",
        type=int,
        default=5000,
        help="Maximum number of highest-variance genes to retain",
    )
    parser.add_argument(
        "--genes-from",
        help="Expression CSV whose genes define the output feature set",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for GSE149652_expression.csv and GSE149652_labels.csv",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    count_files = sorted(raw_dir.glob("*_droplet_count_matrice.csv.gz"))
    if not count_files:
        raise ValueError(f"No droplet count matrices found in {raw_dir}")
    training_genes = None
    if args.genes_from:
        training_genes = pd.read_csv(args.genes_from, nrows=0, index_col=0).columns
        if len(training_genes) == 0:
            raise ValueError(f"No genes found in feature reference: {args.genes_from}")

    matrices = []
    label_rows = []
    metadata_rows = []

    for count_path in count_files:
        gsm_match = re.match(r"(GSM\d+)_", count_path.name)
        gsm = gsm_match.group(1) if gsm_match else ""
        expression = pd.read_csv(
            count_path, compression="gzip", index_col=0
        ).transpose()
        expression.index = [
            f"{gsm}_{barcode}" if gsm else str(barcode)
            for barcode in expression.index
        ]
        expression = expression.apply(pd.to_numeric, errors="raise")
        if not args.no_normalize:
            library_sizes = expression.sum(axis=1).replace(0, np.nan)
            expression = expression.div(library_sizes, axis=0).fillna(0) * 10000
            expression = np.log1p(expression)
        if training_genes is not None:
            expression = expression.reindex(columns=training_genes, fill_value=0)

        fallback_label = infer_label(count_path.name, args.target)
        metadata = read_metadata(count_path)
        if metadata is not None:
            metadata = metadata.reindex(expression.index.map(
                lambda value: value[len(gsm) + 1 :] if gsm and value.startswith(gsm + "_") else value
            ))

        for original_index in expression.index:
            barcode = original_index[len(gsm) + 1 :] if gsm and original_index.startswith(gsm + "_") else original_index
            label = fallback_label
            if metadata is not None and args.target == "tumor_normal" and barcode in metadata.index:
                metadata_tissue = str(metadata.loc[barcode].get("tissue", "")).lower()
                if metadata_tissue in ("tumor", "normal"):
                    label = metadata_tissue.title()
            if label != "Unknown":
                label_rows.append({"sample": original_index, "label": label})
        matrices.append(expression)

        if metadata is not None:
            metadata = metadata.copy()
            metadata.index = [
                f"{gsm}_{barcode}" if gsm else str(barcode)
                for barcode in metadata.index
            ]
            metadata["gsm"] = gsm
            metadata_rows.append(metadata)

    combined = pd.concat(matrices, axis=0, join="outer").fillna(0)
    labels = pd.DataFrame(label_rows).drop_duplicates("sample", keep="first")

    combined = combined.loc[
        combined.index.isin(labels["sample"])
    ]
    if training_genes is None:
        combined = combined.loc[:, (combined > 0).sum(axis=0) >= args.min_cells]
    if (
        training_genes is None
        and args.max_genes > 0
        and combined.shape[1] > args.max_genes
    ):
        variances = combined.var(axis=0)
        top_genes = variances.nlargest(args.max_genes).index
        combined = combined.loc[:, top_genes]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "GSE149652_expression.csv", index_label="sample")
    labels.set_index("sample").loc[combined.index].to_csv(
        output_dir / "GSE149652_labels.csv", index_label="sample"
    )

    if metadata_rows:
        pd.concat(metadata_rows).to_csv(output_dir / "GSE149652_cell_metadata.csv")

    print(f"Combined {len(count_files)} count matrices")
    print(f"Cells/samples: {len(combined)}")
    print(f"Genes/features: {combined.shape[1]}")
    print("Label counts:")
    print(labels["label"].value_counts().to_string())
    print(f"Expression: {output_dir / 'GSE149652_expression.csv'}")
    print(f"Labels: {output_dir / 'GSE149652_labels.csv'}")


if __name__ == "__main__":
    main()
