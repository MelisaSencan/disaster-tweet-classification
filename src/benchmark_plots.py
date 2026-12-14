"""Publication figures from finalized benchmark data."""

from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

NAMES = {"textcnn": "TextCNN", "bilstm": "BiLSTM", "bert_full": "BERT Full", "bert_lora": "BERT LoRA"}
MODEL_COLORS = dict(zip(NAMES, ("#A63D2D", "#BD9149", "#24483D", "#81967B")))
MODEL_LINES = dict(zip(NAMES, ("-", "--", "-.", ":")))
MODEL_MARKERS = dict(zip(NAMES, ("o", "s", "D", "^")))
CATEGORY_COLORS = ("#24483D", "#A63D2D", "#956524", "#557052", "#624d65", "#456579")
PLOT_STYLE = {
    "font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#fbf5e9", "axes.facecolor": "#fbf5e9",
    "axes.labelcolor": "#252824", "text.color": "#252824",
    "axes.edgecolor": "#b6a991", "grid.color": "#ded3c0",
    "grid.linewidth": .65, "axes.axisbelow": True,
}
HEATMAP = LinearSegmentedColormap.from_list("crisislens_forest", ["#fbf5e9", "#adc1a6", "#24483D"])


def render_figures(output: Path, results: dict, labels: list[str], *, synthetic: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    models = list(results)
    names = [NAMES[model] for model in models]
    display_labels = [fill(label.replace("_", " "), 24) for label in labels]

    def save(figure, filename: str) -> None:
        if synthetic:
            figure.suptitle("SYNTHETIC TEST DATA", fontweight="bold")
        for format_name in ("png", "pdf"):
            figure.savefig(output / f"{filename}.{format_name}", dpi=300, bbox_inches="tight")
        plt.close(figure)

    def bars(filename: str, title: str, ylabel: str, series: dict, *, bounded: bool = False) -> None:
        figure, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
        ticks = np.arange(len(names))
        width = 0.75 / len(series)
        if all(value is None for values in series.values() for value in values):
            ax.set(title=title, xticks=ticks, xticklabels=names, yticks=[], xlim=(-.5, len(names)-.5))
            ax.text(.5, .5, "Comparable measurements unavailable", transform=ax.transAxes,
                    color="#555555", ha="center", va="center")
            save(figure, filename)
            return
        ax.grid(axis="y")
        for index, (caption, values) in enumerate(series.items()):
            positions = ticks + (index - (len(series) - 1) / 2) * width
            available = [i for i, value in enumerate(values) if value is not None]
            bars = ax.bar(positions[available], [values[i] for i in available], width,
                          color=[MODEL_COLORS[models[i]] for i in available],
                          edgecolor="#594b3d", linewidth=.45,
                          hatch=("", "//", "..")[index], label=caption)
            ax.bar_label(bars, fmt="%.3f" if bounded else "%.3g", padding=3, fontsize=8)
            for missing in set(range(len(values))) - set(available):
                ax.text(positions[missing], 0, "N/A", fontsize=8, ha="center", va="bottom")
        ax.set(xticks=ticks, xticklabels=names, title=title, ylabel=ylabel)
        if bounded:
            ax.set_ylim(0, 1.07)
        else:
            ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.12)
        if len(series) > 1:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        save(figure, filename)

    with plt.rc_context(PLOT_STYLE):
        metrics = [entry["metrics"] for entry in results.values()]
        bars("accuracy", "Model Accuracy Comparison", "Accuracy",
             {"Accuracy": [item["accuracy"] for item in metrics]}, bounded=True)
        for average in ("macro", "weighted"):
            bars(f"{average}_scores", f"Model {average.title()} Precision, Recall and F1-score",
                 "Score", {kind.upper() if kind == "f1" else kind.title():
                           [item[f"{average}_{kind}"] for item in metrics]
                           for kind in ("precision", "recall", "f1")}, bounded=True)

        figure, ax = plt.subplots(figsize=(9, max(4, len(labels) * .55)), layout="constrained")
        for index, (name, item) in enumerate(zip(names, metrics)):
            ax.barh(np.arange(len(labels)) + (index - (len(names)-1)/2) * .18,
                    [item["per_class"][label]["f1"] for label in labels],
                    height=.18, color=MODEL_COLORS[models[index]], label=name)
        ax.set(yticks=np.arange(len(labels)), yticklabels=display_labels, xlim=(0, 1),
               xlabel="F1-score", title="Per-class F1-score Comparison")
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.legend(frameon=False, loc="lower right")
        save(figure, "per_class_f1")

        for model, name, entry in zip(models, names, results.values()):
            item = entry["metrics"]
            for normalized in (False, True):
                key = ("normalized_" if normalized else "") + "confusion_matrix"
                matrix = np.asarray(item[key])
                figure, ax = plt.subplots(figsize=(9, 7), layout="constrained")
                image = ax.imshow(matrix, cmap=HEATMAP, vmin=0, vmax=1 if normalized else None)
                figure.colorbar(image, ax=ax, label="Row proportion" if normalized else "Count")
                for row, col in np.ndindex(matrix.shape):
                    val = matrix[row, col]
                    ax.text(col,row,f"{val:.2f}" if normalized else str(val),ha="center",va="center",
                            color="white" if val > image.norm.vmax * .6 else "black",fontsize=8)
                ax.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=display_labels,
                       xlabel="Predicted class", ylabel="True class",
                       title=f"{name} — {'Normalized ' if normalized else ''}Confusion Matrix")
                ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=8)
                save(figure, f"{model}_{key}")

            figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
            for index, (label, curve) in enumerate(item["roc"]["per_class"].items()):
                if curve:
                    ax.plot(curve["fpr"], curve["tpr"], label=f"{label.replace('_', ' ')} ({curve['auc']:.2f})",
                            color=CATEGORY_COLORS[index % len(CATEGORY_COLORS)], linestyle="-" if index < len(CATEGORY_COLORS) else "--")
            valid = [curve for curve in item["roc"]["per_class"].values() if curve]
            if valid:
                grid = np.linspace(0, 1, 501)
                mean_tpr = np.mean([np.interp(grid, curve["fpr"], curve["tpr"]) for curve in valid], axis=0)
                ax.plot(grid, mean_tpr, color="#222222", linestyle="--",
                        label=f"Macro average ({item['roc_auc_macro']:.2f})")
            micro = item["roc"]["micro"]
            ax.plot(micro["fpr"], micro["tpr"], color="#222222", linestyle="-.",
                    label=f"Micro average ({micro['auc']:.2f})")
            ax.plot([0,1], [0,1], color="#999999", linestyle=":")
            ax.set(xlabel="False positive rate", ylabel="True positive rate",
                   title=f"{name} — Multi-class ROC Curves (OvR)")
            ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left", fontsize=8)
            save(figure, f"{model}_roc")

            history = entry["history"]
            epochs = [row["epoch"] for row in history]
            for filename, title, curves in (
                ("loss", "Training and Validation Loss", {
                    "Training": [row["train_loss"] for row in history],
                    "Validation": [row["validation"]["loss"] for row in history]}),
                ("performance", "Training and Validation Performance", {
                    "Training accuracy": [row["train_accuracy"] for row in history],
                    "Validation accuracy": [row["validation"]["accuracy"] for row in history],
                    "Validation Macro F1": [row["validation"]["macro_f1"] for row in history]}),
            ):
                figure, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
                for i, (caption, values) in enumerate(curves.items()):
                    ax.plot(epochs, values, marker=("o", "s", "D")[i], label=caption,
                            color=MODEL_COLORS[model], linestyle=("-", "--", ":")[i])
                ax.grid(axis="y")
                ax.set(title=f"{name} — {title}", xlabel="Epoch", xticks=epochs)
                ax.legend(frameon=False)
                save(figure, f"{model}_{filename}")

        def resource(key: str, scale: float = 1) -> list:
            values = [item["resources"].get(key) for item in results.values()]
            return [value / scale if value is not None else None for value in values]

        bars("parameters", "Trainable Parameter Comparison", "Millions of parameters",
             {"Trainable": resource("trainable_parameters", 1e6), "Total": resource("total_parameters", 1e6)})
        bars("training_time", "Training Time Comparison", "Seconds",
             {"Training and validation": resource("comparable_seconds")})
        bars("gpu_memory", "Peak GPU Memory Comparison", "MiB allocated",
             {"Peak": resource("comparable_cuda_peak_bytes", 2**20)})
        bars("checkpoint_size", "Checkpoint Size Comparison", "MiB",
             {"Best checkpoint": resource("best_checkpoint_bytes", 2**20),
              "Deployment": resource("deployment_bytes", 2**20)})
