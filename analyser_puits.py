"""Inventorier et tracer les diagraphies d'un puits depuis un fichier LAS."""

import argparse
from pathlib import Path

import lasio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("las", type=Path)
    parser.add_argument("--figure", type=Path, default=Path("diagraphies.png"))
    args = parser.parse_args()

    las = lasio.read(args.las, null_policy="strict")
    depth = las.index
    units = {curve.mnemonic: curve.unit for curve in las.curves}
    print(f"{las.well.WELL.value} | {len(depth):,} mesures")
    print(f"Profondeur : {depth.min():.2f} à {depth.max():.2f} {units[las.curves[0].mnemonic]}")
    print(f"Pas médian : {np.median(np.diff(depth)):.3f} | profondeur strictement croissante : {np.all(np.diff(depth) > 0)}")
    for curve in las.curves:
        valid = np.isfinite(curve.data)
        print(f"{curve.mnemonic:35s} {curve.unit:8s} {valid.sum():6d} / {len(depth)} ({valid.mean():6.1%})")

    lithology = "FORCE_2020_LITHOFACIES_LITHOLOGY"
    if lithology in units:
        labels = las[lithology]
        print("Codes lithologiques présents :", np.unique(labels[np.isfinite(labels)]).astype(int))

    tracks = [name for name in ("GR", "RDEP", "RHOB", "NPHI", "DTC") if name in units]
    if not tracks:
        parser.error("Le fichier ne contient aucune des courbes à tracer.")

    fig, axes = plt.subplots(1, len(tracks), figsize=(2.5 * len(tracks), 8),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, name, color in zip(axes[0], tracks, ("#47732e", "#a55732", "#174e69", "#693f78", "#355b51")):
        values = las[name]
        if name == "RDEP":
            values = np.where(values > 0, values, np.nan)
            ax.set_xscale("log")
        ax.plot(values, depth, color=color, linewidth=0.65)
        ax.set_title(f"{name} [{units[name]}]", fontsize=11)
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylim(depth.max(), depth.min())
    axes[0, 0].set_ylabel(f"Profondeur [{units[las.curves[0].mnemonic]}]")
    fig.suptitle(las.well.WELL.value, fontsize=15)
    fig.savefig(args.figure, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
