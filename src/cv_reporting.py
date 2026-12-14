"""Export fold-level CV records and summarize only complete five-fold series."""

import json
from pathlib import Path
from statistics import mean, stdev
from textwrap import fill

import numpy as np
from matplotlib import pyplot as plt

from src.benchmark import write_csv
from src.benchmark_plots import MODEL_COLORS, MODEL_LINES, MODEL_MARKERS, NAMES, PLOT_STYLE
from src.cross_validation import SCORE_KEYS
from src.cv_splits import plan_digest, write_json_atomic

MEASURES = (*SCORE_KEYS, "training_and_validation_seconds", "cuda_peak_allocated_bytes")


def summarize(values: list[float | None]) -> dict:
    """Report arithmetic mean and sample standard deviation for a complete series."""
    observed = [value for value in values if value is not None]
    complete = len(observed) == len(values) and len(values) >= 2
    return {"mean": mean(observed) if complete else None,
            "std": stdev(observed) if complete else None,
            "observed": len(observed)}


def read_folds(output: Path, plan: dict) -> dict:
    digest = plan_digest(plan)
    found = {}
    for model in NAMES:
        folds = []
        controls = None
        for fold in plan["folds"]:
            number = fold["fold"]
            path = output / model / f"fold_{number:02d}.json"
            if not path.is_file():
                continue
            entry = json.loads(path.read_text(encoding="utf-8"))
            context = entry["context"]
            if (entry["status"] != "completed"
                or (context["kind"], context["model"], context["fold"], context["plan_digest"])
                    != (plan["kind"], model, number, digest)):
                raise ValueError(f"Incompatible fold record: {path}")
            # Seed increases by fold; all other model/training controls must agree.
            current = {key: value for key, value in context.items() if key not in {"fold", "settings"}}
            current["settings"] = {key: value for key, value in context["settings"].items() if key != "seed"}
            if controls is not None and current != controls:
                raise ValueError(f"Inconsistent experiment controls for {model}: {path}")
            controls = current
            folds.append(entry)
        if folds:
            found[model] = folds
    return found


def aggregates(folds: dict) -> dict:
    results = {}
    for model, entries in folds.items():
        if len(entries) != 5:
            continue
        per_class = {
            label: {metric: summarize([row["per_class"][label][metric] for row in entries])
                    for metric in ("precision", "recall", "f1", "support")}
            for label in entries[0]["per_class"]
        }
        scores = {metric: summarize([row["metrics"][metric] for row in entries]) for metric in SCORE_KEYS}
        resources = {metric: summarize([row[metric] for row in entries]) for metric in MEASURES[len(SCORE_KEYS):]}
        results[model] = {**scores, **resources, "per_class": per_class}
    return results


def plot_cv(path: Path, summaries: dict, completed: dict, *, smoke: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    models = list(summaries)
    names = [NAMES[model] for model in models]

    def save(fig, filename):
        if smoke:
            fig.suptitle("SMOKE TEST — PIPELINE VERIFICATION", fontsize=10, fontweight="bold")
        for extension in ("png", "pdf"):
            fig.savefig(path / f"{filename}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    with plt.rc_context(PLOT_STYLE):
        for measure, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1")):
            fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
            bars = ax.bar(names, [summaries[model][measure]["mean"] for model in models],
                   yerr=[summaries[model][measure]["std"] for model in models],
                   capsize=4, color=[MODEL_COLORS[model] for model in models])
            ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=9)
            ax.grid(axis="y")
            ax.set(title=f"Cross-Validation {label} Comparison", ylabel=f"{label} (mean ± SD)", ylim=(0, 1))
            save(fig, measure)
        fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
        for model in models:
            ax.plot(range(1, 6), [row["metrics"]["macro_f1"] for row in completed[model]],
                    marker=MODEL_MARKERS[model], color=MODEL_COLORS[model],
                    linestyle=MODEL_LINES[model], label=NAMES[model])
        ax.set(title="Fold-wise Model Performance", xlabel="Fold", ylabel="Macro F1",
               xticks=range(1, 6), ylim=(0, 1))
        ax.grid(axis="y")
        ax.legend(frameon=False)
        save(fig, "fold_performance")

        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        categories = ("Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1")
        ticks = np.arange(len(SCORE_KEYS))
        width = .74 / len(models)
        for i, model in enumerate(models):
            ax.errorbar(ticks + width * (i - (len(models)-1)/2),
                        [summaries[model][key]["mean"] for key in SCORE_KEYS],
                        yerr=[summaries[model][key]["std"] for key in SCORE_KEYS],
                        fmt=MODEL_MARKERS[model], capsize=3, color=MODEL_COLORS[model], label=NAMES[model])
        ax.set(title="Mean and Standard Deviation Comparison", xticks=ticks, xticklabels=categories,
               ylabel="Score (mean ± SD)", ylim=(0, 1))
        ax.grid(axis="y")
        ax.legend(frameon=False)
        save(fig, "mean_standard_deviation")

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
        for ax, measure, label in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1")):
            plot = ax.boxplot([[entry["metrics"][measure] for entry in completed[model]] for model in models],
                       tick_labels=names, patch_artist=True, medianprops={"color": "#252824"})
            for box, model in zip(plot["boxes"], models):
                box.set(facecolor=MODEL_COLORS[model], alpha=.7)
            ax.grid(axis="y")
            ax.tick_params(axis="x", rotation=20)
            ax.set(ylabel=label, ylim=(0, 1))
        axes[0].set_title("Cross-Validation Boxplots")
        save(fig, "boxplots")

        labels = list(summaries[models[0]]["per_class"])
        fig, ax = plt.subplots(figsize=(9, max(4, len(labels) * .55)), layout="constrained")
        for i, model in enumerate(models):
            ax.barh(np.arange(len(labels)) + width * (i - (len(models)-1)/2),
                    [summaries[model]["per_class"][label]["f1"]["mean"] for label in labels],
                    height=width, color=MODEL_COLORS[model], label=NAMES[model],
                    xerr=[summaries[model]["per_class"][label]["f1"]["std"] for label in labels],
                    error_kw={"elinewidth": .65, "capsize": 2, "ecolor": "#252824"})
        ax.set(title="Per-class Performance Comparison", xlabel="Mean F1 across folds", xlim=(0, 1),
               yticks=range(len(labels)), yticklabels=[fill(label.replace("_", " "), 24) for label in labels])
        ax.invert_yaxis()
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        save(fig, "per_class")


def report_cv(output: Path, plan: dict) -> Path:
    folds = read_folds(output, plan)
    if not folds:
        raise ValueError("No completed folds are available to report.")
    summary = aggregates(folds)
    target = output / "report"
    target.mkdir(parents=True, exist_ok=True)
    kind = plan["kind"]
    write_json_atomic(target / "summary.json", {
        "kind": kind, "primary_metric": "macro_f1", "std_ddof": 1,
        "plan_digest": plan_digest(plan), "completed_folds": {name: len(folds.get(name, [])) for name in NAMES},
        "summary": summary, "fold_records": folds,
    })
    write_csv(target / "folds.csv", ["kind", "model", "fold", *MEASURES], (
        {"kind": kind, "model": name, "fold": row["context"]["fold"], **row["metrics"],
         **{metric: row[metric] for metric in MEASURES[len(SCORE_KEYS):]}}
        for name, entries in folds.items() for row in entries
    ))
    write_csv(target / "summary.csv", ["kind", "model", "metric", "mean", "std", "observed"], (
        {"kind": kind, "model": name, "metric": metric, **stats[metric]}
        for name, stats in summary.items() for metric in MEASURES
    ))
    write_csv(target / "per_class.csv",
              ["kind", "model", "fold", "label", "precision", "recall", "f1", "support", "roc_auc"], (
        {"kind": kind, "model": name, "fold": row["context"]["fold"], "label": label, **values}
        for name, entries in folds.items() for row in entries for label, values in row["per_class"].items()
    ))
    if summary:
        caption = "Smoke test of five-fold reporting" if kind == "smoke" else "Stratified five-fold cross-validation"
        rows = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}. Mean $pm$ sample SD.}}",
                r"\begin{tabular}{lrrrrr}", r"\toprule", 
                r"Model & Acc. & Macro P & Macro R & Macro F1 & Weighted F1 \\", r"\midrule"]
        for name, values in summary.items():
            cells = [f"${values[key]['mean']:.3f} \\pm {values[key]['std']:.3f}$" for key in SCORE_KEYS]
            rows.append(" & ".join([NAMES[name], *cells]) + r" \\")
        rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (target / "comparison.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
        plot_cv(target / "figures", summary, folds, smoke=kind == "smoke")
    return target
