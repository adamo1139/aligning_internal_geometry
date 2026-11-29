"""Plot sampled token coefficients and conditional expert means from expert_load.py."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.5]})
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#dcdcdc")
    for row, (name, model) in enumerate(report["models"].items()):
        label = "Baza" if name.startswith("Poziomka-Baza") else "Alfa"
        layers = model["layers"]
        example = layers[str(args.layer)]["example"]
        idx = np.asarray(example["experts"])
        order = np.argsort(idx)
        ids = idx[order]
        weights = np.asarray(example["weights"])[order]
        ax = axes[row, 0]
        ax.bar(np.arange(len(ids)), weights, color=["#246e92" if i//16 % 2 else "#2b9279" for i in ids])
        equal = model["routed_scaling_factor"] / model["top_k"]
        ax.axhline(equal, linestyle="--", linewidth=1, color="#333333", label=f"równa waga = {equal:g}")
        ax.set_xticks(np.arange(len(ids)), ids, rotation=90 if len(ids)>8 else 0, fontsize=8)
        ax.set_xlabel("ID wybranego eksperta")
        ax.set_ylabel("Waga routera")
        ax.set_title(f"{label} · jeden token · warstwa {args.layer}", loc="left")
        ax.legend(fontsize=8)
        means = np.array([v["mean_when_selected"] for v in layers.values()], dtype=float)
        ax = axes[row, 1]
        im = ax.imshow(means, cmap=cmap, aspect="auto", interpolation="nearest", origin="lower",
                       extent=(-0.5, means.shape[1]-0.5, 0.5, len(means)+0.5),
                       norm=Normalize(0, np.nanmax(means)))
        for boundary in range(16, means.shape[1], 16):
            ax.axvline(boundary-0.5, color="white", linewidth=0.45, alpha=0.7)
        ax.set_title(f"{label} · średnia waga przy wyborze eksperta",loc="left")
        ax.set_xlabel("ID eksperta")
        ax.set_ylabel("Warstwa MoE")
        ax.set_yticks([1, 3, 5, 7, 9, 11, 13, 15])
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(f"Wagi routerów · {report['tokens']:,} tokenów · szare pola = brak wywołań".replace(",", " "))
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
