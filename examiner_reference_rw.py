"""Examiner les deux niveaux envisagés comme références aquifères."""

import argparse
import csv
from pathlib import Path

import lasio
import numpy as np

from analyser_puits import plt
from classifier_lithologie import TARGET
from reperer_intervalles import FLUID_DENSITY, MATRIX_DENSITY, SANDSTONE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("las", type=Path)
    parser.add_argument("intervals", type=Path)
    args = parser.parse_args()
    las = lasio.read(args.las, null_policy="strict")
    depth, rt = las.index, las["RDEP"]
    phi = (MATRIX_DENSITY - las["RHOB"]) / (MATRIX_DENSITY - FLUID_DENSITY)
    labels = las[TARGET]
    valid = np.isfinite(phi) & (phi > 0) & (phi < 1) & np.isfinite(rt) & (rt > 0)
    with args.intervals.open(newline="", encoding="utf-8") as source:
        intervals = [
            (float(row["top_md_m"]), float(row["base_md_m"])) for row in csv.DictReader(source)
            if 2435 <= float(row["top_md_m"]) < 2440
        ]
    if len(intervals) != 2:
        parser.error("Les deux intervalles attendus entre 2 435 et 2 440 m sont introuvables.")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    neighbor = valid & (depth >= 2390) & (depth <= 2450) & (labels == SANDSTONE)
    for top, base in intervals:
        neighbor &= ~((depth >= top) & (depth < base))
    ax.scatter(phi[neighbor], rt[neighbor], s=10, color="#777777", alpha=0.45, label="Grès interprétés voisins")
    for (top, base), color in zip(intervals, ("#066b87", "#b34f28")):
        mask = valid & (depth >= top) & (depth < base)
        if not mask.any():
            parser.error(f"Aucune paire porosité/résistivité entre {top} et {base} m.")
        rwa = rt[mask] * phi[mask] ** 2
        codes, counts = np.unique(labels[mask & np.isfinite(labels)], return_counts=True)
        summary = ", ".join(f"{int(code)}: {count}" for code, count in zip(codes, counts))
        rmed = las["RMED"][mask]
        delta = las["NPHI"][mask] - phi[mask]
        print(f"{top:.3f}-{base:.3f} m | n={mask.sum()} | lithologies interprétées : {summary}")
        print(f"Rwa P10/P50/P90 : {np.percentile(rwa, [10, 50, 90]).round(3)}")
        print(f"RDEP/RMED médianes : {np.median(rt[mask]):.3f}/{np.nanmedian(rmed):.3f}")
        print(f"Écart neutron moins densité médian : {np.nanmedian(delta):+.3f}")
        ax.scatter(phi[mask], rt[mask], color=color, s=23, label=f"{top:.2f}–{base:.2f} m")

    grid = np.geomspace(0.15, 0.48, 100)
    for rw in (0.06, 0.10, 0.20):
        ax.plot(grid, rw / grid**2, linestyle="--", linewidth=0.9, label=f"Rw = {rw:.2f} Ω·m si Sw = 100 %")
    ax.set(xscale="log", yscale="log", xlabel="Porosité densité [fraction]",
           ylabel="RDEP [Ω·m]", title="15/9-13 · Diagramme de Pickett (a = 1, m = 2)")
    ax.grid(alpha=0.2, which="both")
    ax.legend(fontsize=8)
    fig.savefig("pickett_15_9-13.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
