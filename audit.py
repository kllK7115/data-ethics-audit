"""Audit a synthetic loan-screening model for selection and error disparities."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def simulate(seed=42, size=6000):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, size)
    cash_flow = rng.normal(0, 1, size)
    debt = rng.normal(0, 1, size)
    proxy = group + rng.normal(0, 0.35, size)
    latent_score = cash_flow - 0.8 * debt + rng.normal(0, 0.7, size)
    reference = latent_score > 0
    historical = latent_score > 0.85 * group
    return np.column_stack((cash_flow, debt, proxy)), group, reference, historical


def metrics(prediction, reference, groups):
    for group in (0, 1):
        mask = groups == group
        approved = prediction[mask]
        qualified = reference[mask]
        yield {
            "group": "AB"[group],
            "n": int(mask.sum()),
            "reference_qualified": int(qualified.sum()),
            "selection_rate": approved.mean(),
            "true_positive_rate": approved[qualified].mean(),
            "false_positive_rate": approved[~qualified].mean(),
            "accuracy": (approved == qualified).mean(),
        }


def main():
    features, group, reference, historical = simulate()
    train, test = train_test_split(
        np.arange(len(group)), test_size=0.3, random_state=42, stratify=group
    )
    rows = []
    configurations = (
        ("Historical + proxy", features, historical),
        ("Historical without proxy", features[:, :2], historical),
        ("Reference without proxy", features[:, :2], reference),
    )
    for name, inputs, labels in configurations:
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(inputs[train], labels[train])
        prediction = model.predict_proba(inputs[test])[:, 1] >= 0.5
        rows.extend(
            {"model": name, **row}
            for row in metrics(prediction, reference[test], group[test])
        )

    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    with (output / "group_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    positions = np.arange(len(configurations))
    labels = ["Historical\n+ proxy", "Historical\nwithout proxy", "Reference\nwithout proxy"]
    for axis, field, title in zip(
        axes,
        ("selection_rate", "true_positive_rate"),
        ("Share approved", "Share of qualified applicants approved"),
    ):
        axis.bar(positions - 0.18, [row[field] for row in rows[::2]], 0.36,
                 label="Group A", color="#2457A6")
        axis.bar(positions + 0.18, [row[field] for row in rows[1::2]], 0.36,
                 label="Group B", color="#D36A24", hatch="//", edgecolor="#4A260D")
        axis.set(xticks=positions, xticklabels=labels, ylim=(0, 1), title=title)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left")
    fig.suptitle("Fairness audit on 1,800 held-out synthetic applicants")
    fig.savefig(output / "fairness_audit.png", dpi=160)
    plt.close(fig)

    # The same observations are rendered twice to isolate the effect of the axis.
    comparison = [row["selection_rate"] for row in rows[-2:]]
    lower = np.floor(min(comparison) * 100) / 100 - 0.01
    upper = np.ceil(max(comparison) * 100) / 100 + 0.01
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
    for axis, limits, title in zip(
        axes, [(0, 1), (lower, upper)],
        ["Zero baseline", "Truncated baseline (teaching example)"],
    ):
        bars = axis.bar(["Group A", "Group B"], comparison, color="#2457A6")
        axis.bar_label(bars, labels=[f"{rate:.2%}" for rate in comparison], padding=3)
        axis.set(ylim=limits, title=title, ylabel="Selection rate")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Same rates, different visual impressions")
    fig.savefig(output / "axis_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
