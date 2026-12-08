import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler


def load_expression(path: str) -> pd.DataFrame:
    expression = pd.read_csv(path, index_col=0)
    if expression.empty:
        raise ValueError(f"Expression matrix is empty: {path}")
    if expression.columns.duplicated().any():
        raise ValueError(f"Expression matrix contains duplicate gene names: {path}")
    if expression.isna().any().any():
        raise ValueError(f"Expression matrix contains missing values: {path}")
    return expression.apply(pd.to_numeric, errors="raise")


def load_labels(path: str, label_column: str, expected_rows: int) -> pd.Series:
    labels_frame = pd.read_csv(path)
    if label_column not in labels_frame.columns:
        available = ", ".join(labels_frame.columns)
        raise ValueError(
            f"Label column '{label_column}' was not found in {path}. "
            f"Available columns: {available}"
        )
    labels = labels_frame[label_column].copy()
    if len(labels) != expected_rows:
        raise ValueError(
            f"Label count ({len(labels)}) does not match expression row count "
            f"({expected_rows}) in {path}"
        )
    if labels.isna().any():
        raise ValueError(f"Labels contain missing values: {path}")
    return labels.astype(str)


def coefficient_table(
    genes: list[str], coefficients, classes: list[str]
) -> pd.DataFrame:
    coefficient_array = coefficients
    if len(classes) == 2:
        positive = pd.DataFrame(
            {
                "Gene": genes,
                "Coefficient": coefficient_array[0],
            }
        )
        positive["AbsoluteCoefficient"] = positive["Coefficient"].abs()
        positive["Direction"] = positive["Coefficient"].map(
            lambda value: "positive" if value >= 0 else "negative"
        )
        return positive.sort_values(
            ["AbsoluteCoefficient", "Gene"], ascending=[False, True]
        )

    rows = []
    for class_index, class_name in enumerate(classes):
        for gene, coefficient in zip(genes, coefficient_array[class_index]):
            rows.append(
                {
                    "Gene": gene,
                    "Class": class_name,
                    "Coefficient": coefficient,
                    "AbsoluteCoefficient": abs(coefficient),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["AbsoluteCoefficient", "Gene", "Class"], ascending=[False, True, True]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train logistic regression on GSE164378 and test on GSE149652."
    )
    parser.add_argument(
        "--train-expression",
        default="GSE164378_expression.csv",
        help="Training expression CSV",
    )
    parser.add_argument(
        "--train-labels",
        default="GSE164378_labels.csv",
        help="Training labels CSV",
    )
    parser.add_argument(
        "--test-expression",
        default="GSE149652_expression.csv",
        help="Test expression CSV",
    )
    parser.add_argument(
        "--test-labels",
        default="GSE149652_labels.csv",
        help="Test labels CSV",
    )
    parser.add_argument(
        "--train-label-column",
        default="label",
        help="Column containing training labels",
    )
    parser.add_argument(
        "--test-label-column",
        default="label",
        help="Column containing test labels",
    )
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--top-genes", type=int, default=20)
    parser.add_argument(
        "--cd8-threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for predicting CD8 in a CD4/CD8 model",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for result CSV and JSON files",
    )
    args = parser.parse_args(argv)

    X_train = load_expression(args.train_expression)
    y_train = load_labels(
        args.train_labels, args.train_label_column, len(X_train)
    )
    X_test = load_expression(args.test_expression)
    y_test = load_labels(
        args.test_labels, args.test_label_column, len(X_test)
    )

    if y_train.nunique() < 2:
        raise ValueError("Training labels must contain at least two classes")
    if not 0 < args.cd8_threshold < 1:
        raise ValueError("--cd8-threshold must be greater than 0 and less than 1")

    train_genes = set(X_train.columns)
    test_genes = set(X_test.columns)
    shared_genes = [gene for gene in X_train.columns if gene in test_genes]
    if not shared_genes:
        raise ValueError("Training and test expression matrices share no genes")

    if len(shared_genes) != len(train_genes) or len(shared_genes) != len(test_genes):
        print(
            f"Aligned {len(shared_genes)} shared genes "
            f"(training-only: {len(train_genes - test_genes)}, "
            f"test-only: {len(test_genes - train_genes)})"
        )

    X_train = X_train.loc[:, shared_genes]
    X_test = X_test.loc[:, shared_genes]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(
        max_iter=args.max_iter,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)
    classes = [str(value) for value in model.classes_]
    if set(classes) == {"CD4", "CD8"}:
        cd8_index = classes.index("CD8")
        cd8_probabilities = model.predict_proba(X_test_scaled)[:, cd8_index]
        predictions = np.where(
            cd8_probabilities >= args.cd8_threshold, "CD8", "CD4"
        )
    else:
        predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)

    print("Training complete")
    print(f"Accuracy: {accuracy:.6f}")
    print(report)

    genes = list(shared_genes)
    detailed_coefficients = coefficient_table(
        genes, model.coef_, [str(value) for value in model.classes_]
    )
    top_coefficients = detailed_coefficients.head(args.top_genes)
    print("Top genes:")
    print(top_coefficients.to_string(index=False))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    top_coefficients.to_csv(output_dir / "top_genes.csv", index=False)
    pd.DataFrame(
        {
            "Sample": X_test.index,
            "Actual": y_test.to_numpy(),
            "Predicted": predictions,
        }
    ).to_csv(output_dir / "predictions.csv", index=False)
    detailed_coefficients.to_csv(output_dir / "gene_coefficients.csv", index=False)

    metrics = {
        "accuracy": accuracy,
        "classes": [str(value) for value in model.classes_],
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_genes": len(X_train.columns),
        "shared_genes": len(shared_genes),
        "cd8_threshold": args.cd8_threshold if set(classes) == {"CD4", "CD8"} else None,
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
