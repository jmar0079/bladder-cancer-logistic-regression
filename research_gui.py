import io
import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd


ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
COLORS = {
    "background": "#F3F6FB",
    "surface": "#FFFFFF",
    "ink": "#17233B",
    "muted": "#66738A",
    "line": "#E1E7F0",
    "blue": "#3157D5",
    "blue_light": "#EAF0FF",
    "green": "#138A68",
    "green_light": "#E8F7F1",
    "orange": "#B66513",
    "orange_light": "#FFF4E5",
}


class ResearchApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CellScope | Cross-dataset classifier")
        self.root.geometry("1120x900")
        self.root.minsize(900, 700)
        self.root.configure(bg=COLORS["background"])

        self.train_expression = tk.StringVar(
            value=str(ROOT / "GSE164378_expression.csv")
        )
        self.train_labels = tk.StringVar(value=str(ROOT / "GSE164378_labels.csv"))
        self.test_expression = tk.StringVar(
            value=str(ROOT / "GSE149652_expression.csv")
        )
        self.test_labels = tk.StringVar(value=str(ROOT / "GSE149652_labels.csv"))
        self.output_dir = tk.StringVar(value=str(ROOT / "output"))
        self.label_column = tk.StringVar(value="label")
        self.cd8_threshold = tk.StringVar(value="0.5")
        self.status = tk.StringVar(value="Ready to run")
        self.events: queue.Queue = queue.Queue()
        self.running = False

        self._configure_styles()
        self._build_layout()
        self._load_existing_results()
        self.root.after(150, self._poll_events)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["surface"],
            background=COLORS["surface"],
            foreground=COLORS["ink"],
            bordercolor=COLORS["line"],
            padding=7,
        )
        style.configure(
            "Treeview",
            background=COLORS["surface"],
            fieldbackground=COLORS["surface"],
            foreground=COLORS["ink"],
            rowheight=30,
            bordercolor=COLORS["line"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background="#F6F8FC",
            foreground=COLORS["muted"],
            font=("Segoe UI Semibold", 9),
            relief="flat",
            padding=8,
        )
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=COLORS["blue_light"],
            background=COLORS["blue"],
            bordercolor=COLORS["blue_light"],
        )

    def _build_layout(self) -> None:
        outer = tk.Frame(self.root, bg=COLORS["background"])
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            outer, bg=COLORS["background"], highlightthickness=0, borderwidth=0
        )
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        content = tk.Frame(canvas, bg=COLORS["background"], padx=30, pady=24)
        content_window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(content_window, width=event.width),
        )
        canvas.bind_all(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(int(-event.delta / 120), "units"),
        )

        header = tk.Frame(content, bg=COLORS["background"])
        header.pack(fill="x", pady=(0, 20))
        tk.Label(
            header,
            text="CELLSCOPE  /  RESEARCH WORKBENCH",
            bg=COLORS["background"],
            fg=COLORS["blue"],
            font=("Segoe UI Semibold", 9),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Cross-dataset cell classifier",
            bg=COLORS["background"],
            fg=COLORS["ink"],
            font=("Segoe UI Semibold", 25),
        ).pack(anchor="w", pady=(5, 2))
        tk.Label(
            header,
            text="Train on GSE164378 • Evaluate on GSE149652 • CD4 vs CD8",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 11),
        ).pack(anchor="w")

        self._build_data_card(content)
        self._build_expected_card(content)
        self._build_results_card(content)
        self._build_interpretation_card(content)
        self._build_log_card(content)

    def _card(self, parent: tk.Widget, title: str, subtitle: str = "") -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=COLORS["surface"],
            highlightbackground=COLORS["line"],
            highlightthickness=1,
            padx=20,
            pady=17,
        )
        card.pack(fill="x", pady=(0, 14))
        tk.Label(
            card,
            text=title,
            bg=COLORS["surface"],
            fg=COLORS["ink"],
            font=("Segoe UI Semibold", 13),
        ).pack(anchor="w")
        if subtitle:
            tk.Label(
                card,
                text=subtitle,
                bg=COLORS["surface"],
                fg=COLORS["muted"],
                font=("Segoe UI", 9),
                justify="left",
                wraplength=950,
            ).pack(anchor="w", pady=(4, 10))
        return card

    def _build_data_card(self, parent: tk.Widget) -> None:
        card = self._card(
            parent,
            "1. Data and run settings",
            "The model learns from the training set, then evaluates predictions against the held-out GSE149652 labels.",
        )
        self._path_row(card, "Training expression", self.train_expression)
        self._path_row(card, "Training labels", self.train_labels)
        self._path_row(card, "Test expression", self.test_expression)
        self._path_row(card, "Test labels", self.test_labels)

        options = tk.Frame(card, bg=COLORS["surface"])
        options.pack(fill="x", pady=(8, 0))
        tk.Label(
            options,
            text="Label column",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        tk.Entry(
            options,
            textvariable=self.label_column,
            width=14,
            bg="#F8FAFD",
            fg=COLORS["ink"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["line"],
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(8, 20), ipady=5)
        tk.Label(
            options,
            text="Save results to",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        tk.Entry(
            options,
            textvariable=self.output_dir,
            bg="#F8FAFD",
            fg=COLORS["ink"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["line"],
            font=("Segoe UI", 9),
        ).pack(side="left", fill="x", expand=True, padx=8, ipady=5)
        tk.Button(
            options,
            text="Browse",
            command=self._browse_output,
            bg="#F2F5FA",
            fg=COLORS["ink"],
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="left")
        threshold_row = tk.Frame(card, bg=COLORS["surface"])
        threshold_row.pack(fill="x", pady=(8, 0))
        tk.Label(
            threshold_row,
            text="CD8 probability cutoff",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        tk.Entry(
            threshold_row,
            textvariable=self.cd8_threshold,
            width=8,
            bg="#F8FAFD",
            fg=COLORS["ink"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["line"],
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(8, 10), ipady=5)
        tk.Label(
            threshold_row,
            text="Lower cutoffs identify more CD8 cells but can increase false positives. "
            "Use the held-out evaluation only once; do not tune the cutoff on its labels.",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")

        controls = tk.Frame(card, bg=COLORS["surface"])
        controls.pack(fill="x", pady=(15, 0))
        self.run_button = tk.Button(
            controls,
            text="▶   Run training and evaluation",
            command=self._run_model,
            bg=COLORS["blue"],
            fg="white",
            activebackground="#2548BF",
            activeforeground="white",
            relief="flat",
            padx=18,
            pady=10,
            font=("Segoe UI Semibold", 10),
            cursor="hand2",
        )
        self.run_button.pack(side="left")
        self.progress = ttk.Progressbar(
            controls, mode="indeterminate", length=160, style="Horizontal.TProgressbar"
        )
        self.progress.pack(side="left", padx=14)
        tk.Label(
            controls,
            textvariable=self.status,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")

    def _path_row(self, parent, label: str, variable: tk.StringVar) -> None:
        row = tk.Frame(parent, bg=COLORS["surface"])
        row.pack(fill="x", pady=3)
        tk.Label(
            row,
            text=label,
            width=20,
            anchor="w",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        tk.Entry(
            row,
            textvariable=variable,
            bg="#F8FAFD",
            fg=COLORS["ink"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["line"],
            font=("Segoe UI", 9),
        ).pack(side="left", fill="x", expand=True, ipady=5)
        tk.Button(
            row,
            text="Choose file",
            command=lambda: self._browse_file(variable),
            bg="#F2F5FA",
            fg=COLORS["ink"],
            relief="flat",
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))

    def _build_expected_card(self, parent: tk.Widget) -> None:
        card = self._card(
            parent,
            "2. Expected output  →  What to look for",
            "These are the outputs a successful run should produce—not a promised accuracy score. The observed performance is shown below.",
        )
        grid = tk.Frame(card, bg=COLORS["surface"])
        grid.pack(fill="x", pady=(2, 0))
        items = [
            ("TWO CLASSES", "CD4 and CD8 labels are recognized in both datasets."),
            ("FAIR COMPARISON", "Only genes present in both datasets are used."),
            ("PREDICTIONS", "Every test cell gets an actual label and a predicted label."),
            ("INTERPRETABLE SIGNAL", "Gene coefficients show which features push predictions toward each class."),
        ]
        for column, (heading, detail) in enumerate(items):
            tile = tk.Frame(
                grid, bg="#F7F9FD", padx=12, pady=11,
                highlightbackground="#EDF1F7", highlightthickness=1,
            )
            tile.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
            grid.columnconfigure(column, weight=1)
            tk.Label(
                tile, text=heading, bg="#F7F9FD", fg=COLORS["blue"],
                font=("Segoe UI Semibold", 8),
            ).pack(anchor="w")
            tk.Label(
                tile, text=detail, bg="#F7F9FD", fg=COLORS["muted"],
                font=("Segoe UI", 9), justify="left", wraplength=205,
            ).pack(anchor="w", pady=(5, 0))

    def _build_results_card(self, parent: tk.Widget) -> None:
        card = self._card(
            parent,
            "3. Actual results",
            "Populates from the most recent successful run. Accuracy is overall correctness; recall shows how many cells of each true class the model found.",
        )
        metrics = tk.Frame(card, bg=COLORS["surface"])
        metrics.pack(fill="x", pady=(0, 13))
        self.accuracy_value = self._metric_tile(metrics, "TEST ACCURACY", "—", "overall correct")
        self.samples_value = self._metric_tile(metrics, "TEST CELLS", "—", "held-out samples")
        self.genes_value = self._metric_tile(metrics, "SHARED GENES", "—", "features aligned")
        self.train_value = self._metric_tile(metrics, "TRAIN CELLS", "—", "used to fit model")

        table_frame = tk.Frame(card, bg=COLORS["surface"])
        table_frame.pack(fill="x")
        columns = ("class", "precision", "recall", "f1", "support")
        self.metrics_table = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=2
        )
        headings = {
            "class": "Class",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1 score",
            "support": "Actual cells",
        }
        widths = {"class": 150, "precision": 120, "recall": 120, "f1": 120, "support": 160}
        for key in columns:
            self.metrics_table.heading(key, text=headings[key])
            self.metrics_table.column(key, width=widths[key], anchor="center")
        self.metrics_table.pack(fill="x")

        genes_label = tk.Label(
            card,
            text="Top coefficient signals",
            bg=COLORS["surface"],
            fg=COLORS["ink"],
            font=("Segoe UI Semibold", 10),
        )
        genes_label.pack(anchor="w", pady=(15, 5))
        self.genes_table = ttk.Treeview(
            card,
            columns=("gene", "coefficient", "direction", "meaning"),
            show="headings",
            height=6,
        )
        for key, label, width, anchor in (
            ("gene", "Gene", 150, "w"),
            ("coefficient", "Coefficient", 130, "center"),
            ("direction", "Pushes toward", 150, "center"),
            ("meaning", "How to read it", 430, "w"),
        ):
            self.genes_table.heading(key, text=label)
            self.genes_table.column(key, width=width, anchor=anchor)
        self.genes_table.pack(fill="x")

    def _metric_tile(self, parent, title: str, value: str, caption: str) -> tk.StringVar:
        tile = tk.Frame(
            parent,
            bg="#F7F9FD",
            padx=13,
            pady=10,
            highlightbackground="#EDF1F7",
            highlightthickness=1,
        )
        tile.pack(side="left", fill="x", expand=True, padx=(0, 8))
        tk.Label(
            tile, text=title, bg="#F7F9FD", fg=COLORS["muted"],
            font=("Segoe UI Semibold", 8),
        ).pack(anchor="w")
        value_var = tk.StringVar(value=value)
        tk.Label(
            tile, textvariable=value_var, bg="#F7F9FD", fg=COLORS["ink"],
            font=("Segoe UI Semibold", 20),
        ).pack(anchor="w", pady=(3, 0))
        tk.Label(
            tile, text=caption, bg="#F7F9FD", fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(anchor="w")
        return value_var

    def _build_interpretation_card(self, parent: tk.Widget) -> None:
        card = self._card(
            parent,
            "4. How to interpret this study",
            "Focus on the per-class recall as well as overall accuracy. A high accuracy can hide a class the model frequently misses, especially when class counts are unbalanced.",
        )
        explanation = (
            "Precision asks: when the model predicts this class, how often is it right?   "
            "Recall asks: of the real cells in this class, how many did it find?   "
            "F1 balances precision and recall.\n\n"
            "For this binary model, positive coefficients point toward CD8 and negative "
            "coefficients toward CD4. Coefficients describe model associations, not "
            "biological cause. Strong markers such as CD8A/CD8B are useful sanity checks; "
            "unexpected signals may reflect dataset, batch, or cell-composition effects.\n\n"
            "Because evaluation uses a separate GEO dataset, the result tests transfer "
            "between datasets. Cells from the same donor or sample can be correlated, so "
            "this cell-level score is not equivalent to independent donor-level validation."
        )
        tk.Label(
            card,
            text=explanation,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            justify="left",
            wraplength=1000,
        ).pack(anchor="w")

    def _build_log_card(self, parent: tk.Widget) -> None:
        card = self._card(parent, "Run log", "Messages from the training script.")
        self.log_text = tk.Text(
            card,
            height=7,
            wrap="word",
            bg="#111B2D",
            fg="#DDE7F7",
            insertbackground="white",
            relief="flat",
            padx=12,
            pady=10,
            font=("Consolas", 9),
        )
        self.log_text.pack(fill="x")
        self.log_text.configure(state="disabled")

    def _browse_file(self, variable: tk.StringVar) -> None:
        selected = filedialog.askopenfilename(
            title="Choose a CSV file",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if selected:
            variable.set(selected)

    def _browse_output(self) -> None:
        selected = filedialog.askdirectory(title="Choose results folder")
        if selected:
            self.output_dir.set(selected)

    def _run_model(self) -> None:
        if self.running:
            return
        paths = {
            "training expression": self.train_expression.get(),
            "training labels": self.train_labels.get(),
            "test expression": self.test_expression.get(),
            "test labels": self.test_labels.get(),
        }
        missing = [name for name, value in paths.items() if not Path(value).is_file()]
        if missing:
            messagebox.showerror(
                "Missing input files",
                "Could not find these input files:\n\n" + "\n".join(missing),
            )
            return
        if not self.label_column.get().strip():
            messagebox.showerror("Missing label column", "Enter the labels column name.")
            return
        try:
            threshold = float(self.cd8_threshold.get())
        except ValueError:
            messagebox.showerror(
                "Invalid CD8 cutoff", "Enter a number strictly between 0 and 1."
            )
            return
        if not 0 < threshold < 1:
            messagebox.showerror(
                "Invalid CD8 cutoff", "Enter a number strictly between 0 and 1."
            )
            return

        arguments = [
            "--train-expression",
            self.train_expression.get(),
            "--train-labels",
            self.train_labels.get(),
            "--test-expression",
            self.test_expression.get(),
            "--test-labels",
            self.test_labels.get(),
            "--train-label-column",
            self.label_column.get().strip(),
            "--test-label-column",
            self.label_column.get().strip(),
            "--output-dir",
            self.output_dir.get(),
            "--cd8-threshold",
            str(threshold),
        ]
        self.running = True
        self.run_button.configure(state="disabled", text="Running model…")
        self.progress.start(12)
        self.status.set("Loading data and fitting model…")
        self._write_log("Starting training and external test evaluation…")
        threading.Thread(
            target=self._execute_model, args=(arguments,), daemon=True
        ).start()

    def _execute_model(self, arguments: list[str]) -> None:
        if getattr(sys, "frozen", False):
            output = io.StringIO()
            try:
                from logistic_regression import main as train_model

                with redirect_stdout(output), redirect_stderr(output):
                    train_model(arguments)
                self.events.put(("complete", 0, output.getvalue(), ""))
            except Exception as error:
                self.events.put(
                    (
                        "complete",
                        1,
                        output.getvalue(),
                        f"{type(error).__name__}: {error}",
                    )
                )
            return

        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "logistic_regression.py"),
                    *arguments,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.events.put(("complete", completed.returncode, completed.stdout, completed.stderr))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "complete":
                    _, return_code, stdout, stderr = event
                    if stdout.strip():
                        self._write_log(stdout.strip())
                    if stderr.strip():
                        self._write_log(stderr.strip())
                    self.running = False
                    self.progress.stop()
                    self.run_button.configure(
                        state="normal", text="▶   Run training and evaluation"
                    )
                    if return_code == 0:
                        self.status.set("Run complete")
                        self._load_existing_results()
                    else:
                        self.status.set("Run failed — see log")
                        messagebox.showerror(
                            "Training failed",
                            "The model did not complete successfully. See the run log for details.",
                        )
                elif event[0] == "error":
                    self.running = False
                    self.progress.stop()
                    self.run_button.configure(
                        state="normal", text="▶   Run training and evaluation"
                    )
                    self.status.set("Could not start training")
                    self._write_log(event[1])
                    messagebox.showerror("Could not start training", event[1])
        except queue.Empty:
            pass
        self.root.after(150, self._poll_events)

    def _load_existing_results(self) -> None:
        output = Path(self.output_dir.get())
        metrics_path = output / "metrics.json"
        genes_path = output / "top_genes.csv"
        if not metrics_path.exists():
            return
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            report = metrics["classification_report"]
            self.accuracy_value.set(f"{metrics['accuracy']:.1%}")
            self.samples_value.set(f"{metrics['test_samples']:,}")
            self.genes_value.set(f"{metrics['shared_genes']:,}")
            self.train_value.set(f"{metrics['train_samples']:,}")
            if metrics.get("cd8_threshold") is not None:
                self.cd8_threshold.set(f"{metrics['cd8_threshold']:.3f}")
            for item in self.metrics_table.get_children():
                self.metrics_table.delete(item)
            for class_name in metrics["classes"]:
                class_result = report.get(class_name, {})
                self.metrics_table.insert(
                    "",
                    "end",
                    values=(
                        class_name,
                        self._format_percent(class_result.get("precision")),
                        self._format_percent(class_result.get("recall")),
                        self._format_percent(class_result.get("f1-score")),
                        f"{int(class_result.get('support', 0)):,}",
                    ),
                )
            for item in self.genes_table.get_children():
                self.genes_table.delete(item)
            if genes_path.exists():
                genes = pd.read_csv(genes_path)
                for _, row in genes.iterrows():
                    gene = str(row.get("Gene", ""))
                    coefficient = float(row.get("Coefficient", 0))
                    direction = "CD8" if coefficient >= 0 else "CD4"
                    meaning = (
                        f"Higher value pushes toward {direction}; "
                        "association, not cause."
                    )
                    self.genes_table.insert(
                        "",
                        "end",
                        values=(gene, f"{coefficient:+.3f}", direction, meaning),
                    )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._write_log(f"Could not load previous results: {error}")

    @staticmethod
    def _format_percent(value) -> str:
        return "—" if value is None else f"{value:.1%}"

    def _write_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text.rstrip() + "\n\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--run-training":
        from logistic_regression import main as train_model

        train_model(sys.argv[2:])
        return
    root = tk.Tk()
    ResearchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
