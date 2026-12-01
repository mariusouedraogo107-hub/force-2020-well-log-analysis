"""Comparer les lithologies et repérer des intervalles de grès candidats."""

import argparse
import csv
from pathlib import Path

import lasio
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from analyser_puits import plt
from classifier_lithologie import TARGET
from estimer_vsh import shale_index


SANDSTONE = 30000
MAX_VSH = 0.35
MIN_POROSITY = 0.12
MAX_POROSITY = 0.40
MIN_THICKNESS = 2.0
MATRIX_DENSITY = 2.65
FLUID_DENSITY = 1.00
LITHOLOGIES = {
    30000: "Grès", 65000: "Shale", 65030: "Grès/shale", 70000: "Calcaire",
    70032: "Craie", 74000: "Dolomie", 80000: "Marne", 86000: "Anhydrite",
    88000: "Halite", 90000: "Charbon", 93000: "Socle", 99000: "Tuf",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("las", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    las = lasio.read(args.las, null_policy="strict")
    depth = las.index
    with np.load(args.predictions) as data:
        if not np.array_equal(depth, data["depth"]):
            parser.error("Les profondeurs des prédictions et du LAS diffèrent.")
        predicted = data["predicted"]
    differences = np.diff(depth)
    step = np.median(differences)
    if not len(differences) or not np.allclose(differences, step) or step <= 0:
        parser.error("Ce calcul d'épaisseur requiert un pas de profondeur régulier et positif.")

    interpreted = las[TARGET]
    comparable = np.isfinite(interpreted) & np.isfinite(predicted)
    print(f"Accord sur le puits : {np.mean(predicted[comparable] == interpreted[comparable]):.1%} ({comparable.sum()} points)")
    index, *_ = shale_index(las)
    vsh = np.clip(index, 0, 1)
    porosity = (MATRIX_DENSITY - las["RHOB"]) / (MATRIX_DENSITY - FLUID_DENSITY)
    candidate = (
        (predicted == SANDSTONE) & (vsh <= MAX_VSH)
        & (porosity >= MIN_POROSITY) & (porosity <= MAX_POROSITY)
    )
    changes = np.diff(np.r_[False, candidate, False].astype(int))
    intervals = []
    for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        thickness = (stop - start) * step
        if thickness >= MIN_THICKNESS:
            interval = slice(start, stop)
            intervals.append((
                depth[start] - step / 2, depth[stop - 1] + step / 2, thickness,
                vsh[interval].mean(), porosity[interval].mean(),
            ))

    with Path("intervalles_15_9-13.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("top_md_m", "base_md_m", "thickness_md_m", "mean_vsh", "mean_density_porosity"))
        writer.writerows([f"{value:.4f}" for value in interval] for interval in intervals)
    print(f"Intervalles retenus : {len(intervals)} | épaisseur cumulée : {sum(row[2] for row in intervals):.2f} m")
    for row in sorted(intervals, key=lambda item: item[2], reverse=True)[:5]:
        print(" ".join(f"{value:.3f}" for value in row))

    fig, axes = plt.subplots(1, 4, figsize=(10, 9), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": (1, 1, 2, 2)})
    codes = np.unique(np.concatenate((interpreted[np.isfinite(interpreted)], predicted[np.isfinite(predicted)])))
    palette = plt.get_cmap("tab20")
    colors = {int(code): palette(2 * i if i < 10 else 2 * (i - 10) + 1) for i, code in enumerate(LITHOLOGIES)}
    for ax, values, title in zip(axes[:2], (interpreted, predicted), ("Interprétée", "Prédite")):
        for code in codes:
            positions = depth[values == code]
            segments = np.stack((np.column_stack((np.zeros_like(positions), positions)),
                                 np.column_stack((np.ones_like(positions), positions))), axis=1)
            ax.add_collection(LineCollection(segments, colors=[colors[int(code)]], linewidths=0.65))
        ax.set(xlim=(0, 1), xticks=[], title=title)

    axes[0].set(ylabel="Profondeur mesurée [m]", ylim=(depth.max(), depth.min()))
    axes[2].plot(vsh, depth, linewidth=0.65, color="#996044")
    axes[2].axvline(MAX_VSH, linestyle="--", color="#666666", linewidth=0.8)
    axes[2].set(xlim=(0, 1), title="Volume de shale", xlabel="Fraction")
    axes[3].plot(porosity, depth, linewidth=0.65, color="#174e69")
    for limit in (MIN_POROSITY, MAX_POROSITY):
        axes[3].axvline(limit, linestyle="--", color="#666666", linewidth=0.8)
    axes[3].set(xlim=(0, 0.65), title="Porosité densité", xlabel="Fraction")
    for ax in axes[2:]:
        for top, base, *_ in intervals:
            ax.axhspan(top, base, color="#2d8b60", alpha=0.35)
        ax.grid(alpha=0.2)
    handles = [Line2D([0], [0], color=colors[int(code)], lw=4, label=LITHOLOGIES[int(code)]) for code in codes]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle("15/9-13 · Lithologies et intervalles candidats (en vert)")
    fig.savefig("intervalles_15_9-13.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
