"""Estimer un volume apparent de shale par normalisation linéaire du GR."""

import argparse
from pathlib import Path

import lasio
import numpy as np
from analyser_puits import plt


def shale_index(las):
    gr = las["GR"]
    labels = las["FORCE_2020_LITHOFACIES_LITHOLOGY"]
    sandstone = gr[(labels == 30000) & np.isfinite(gr)]
    shale = gr[(labels == 65000) & np.isfinite(gr)]
    if not sandstone.size or not shale.size:
        raise ValueError("Les deux classes de référence doivent contenir du GR.")
    gr_clean, gr_shale = np.percentile(sandstone, 5), np.percentile(shale, 95)
    if gr_shale <= gr_clean:
        raise ValueError("La référence shale doit dépasser celle du grès.")
    index = (gr - gr_clean) / (gr_shale - gr_clean)
    return index, gr_clean, gr_shale, sandstone.size, shale.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("las", type=Path)
    parser.add_argument("--figure", type=Path, default=Path("vsh_15_9-13.png"))
    args = parser.parse_args()
    las = lasio.read(args.las, null_policy="strict")
    depth, gr = las.index, las["GR"]
    index, gr_clean, gr_shale, n_sandstone, n_shale = shale_index(las)
    vsh = np.clip(index, 0, 1)

    tracks = np.column_stack([las[name] for name in ("GR", "RDEP", "RHOB", "NPHI", "DTC")])
    overlap = np.isfinite(tracks).all(axis=1) & (las["RDEP"] > 0)
    print(f"Recouvrement des cinq courbes : {overlap.sum()} / {depth.size} ({overlap.mean():.1%})")
    if overlap.any():
        print(f"Bornes du recouvrement : {depth[overlap].min():.2f} a {depth[overlap].max():.2f} m")
    print(f"GR grès (P5, n={n_sandstone}) = {gr_clean:.2f} gAPI")
    print(f"GR shale (P95, n={n_shale}) = {gr_shale:.2f} gAPI")
    valid = np.isfinite(index)
    print(f"Indices bornés sous 0 / au-dessus de 1 : {(index < 0).sum()} / {(index > 1).sum()} sur {valid.sum()}")
    print(f"Pic GR : {np.nanmax(gr):.2f} gAPI a {depth[np.nanargmax(gr)]:.2f} m")

    fig, axes = plt.subplots(1, 2, figsize=(7, 8), sharey=True, layout="constrained")
    axes[0].plot(gr, depth, color="#47732e", linewidth=0.65)
    axes[0].axvline(gr_clean, color="#337eaa", linestyle="--", label="Grès P5")
    axes[0].axvline(gr_shale, color="#996044", linestyle="--", label="Shale P95")
    axes[0].legend(loc="upper right")
    axes[0].set_xlabel("Gamma ray [gAPI]")
    axes[0].set_ylabel("Profondeur [m]")
    axes[0].set_ylim(depth.max(), depth.min())
    axes[1].plot(vsh, depth, color="#996044", linewidth=0.65)
    axes[1].fill_betweenx(depth, 0, vsh, color="#996044", alpha=0.2)
    axes[1].set(xlim=(0, 1), xlabel="Volume apparent de shale [fraction]")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(f"{las.well.WELL.value} · Estimation linéaire par le GR")
    fig.savefig(args.figure, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
