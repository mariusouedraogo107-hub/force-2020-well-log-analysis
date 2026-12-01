"""Contrôler les diagraphies des intervalles candidats du puits pilote."""

import argparse
import csv
from pathlib import Path

import lasio
import numpy as np

from analyser_puits import plt
from reperer_intervalles import FLUID_DENSITY, MATRIX_DENSITY


def quantile(values, percentile=50):
    values = values[np.isfinite(values)]
    return float(np.percentile(values, percentile)) if values.size else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("las", type=Path)
    parser.add_argument("intervals", type=Path)
    args = parser.parse_args()
    las = lasio.read(args.las, null_policy="strict")
    depth = las.index
    density_porosity = (MATRIX_DENSITY - las["RHOB"]) / (MATRIX_DENSITY - FLUID_DENSITY)
    neutron = las["NPHI"]
    caliper, correction = las["CALI"], las["DRHO"]
    resistivity = np.where(las["RDEP"] > 0, las["RDEP"], np.nan)
    medium = np.where(las["RMED"] > 0, las["RMED"], np.nan)
    with args.intervals.open(newline="", encoding="utf-8") as source:
        intervals = list(csv.DictReader(source))
    if not intervals:
        parser.error("Aucun intervalle candidat à vérifier.")

    results = []
    for interval in intervals:
        top, base = (float(interval[key]) for key in ("top_md_m", "base_md_m"))
        inside = (depth >= top) & (depth < base)
        if not inside.any():
            parser.error(f"Aucune mesure entre {top} et {base} m.")
        paired = inside & np.isfinite(neutron) & np.isfinite(density_porosity)
        results.append({
            **interval,
            "samples": int(inside.sum()),
            "paired_porosity_samples": int(paired.sum()),
            "median_nphi_paired": quantile(neutron[paired]),
            "median_density_porosity_paired": quantile(density_porosity[paired]),
            "median_nphi_minus_density_porosity": quantile(neutron[paired] - density_porosity[paired]),
            "median_cali_in": quantile(caliper[inside]),
            "p95_cali_in": quantile(caliper[inside], 95),
            "median_drho_g_cm3": quantile(correction[inside]),
            "p95_abs_drho_g_cm3": quantile(np.abs(correction[inside]), 95),
            "median_rdep_ohm_m": quantile(resistivity[inside]),
            "median_rmed_ohm_m": quantile(medium[inside]),
        })
    with Path("controle_intervalles_15_9-13.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]))
        writer.writeheader()
        for result in results:
            writer.writerow({key: f"{value:.4f}" if isinstance(value, float) else value for key, value in result.items()})

    selected = max(intervals, key=lambda item: float(item["thickness_md_m"]))
    top, base = (float(selected[key]) for key in ("top_md_m", "base_md_m"))
    window = (depth >= top - 15) & (depth <= base + 15)
    fig, axes = plt.subplots(1, 4, figsize=(11, 7), sharey=True, layout="constrained")
    tracks = (
        (axes[0], "Porosité [fraction]", ((density_porosity, "Densité"), (neutron, "Neutron"))),
        (axes[1], "CALI [in]", ((caliper, "CALI"),)),
        (axes[2], "DRHO [g/cm³]", ((correction, "DRHO"),)),
        (axes[3], "Résistivité [Ω·m]", ((resistivity, "RDEP"), (medium, "RMED"))),
    )
    axes[2].axvline(0, color="#777777", linestyle="--", linewidth=0.8)
    axes[3].set_xscale("log")
    for ax, title, curves in tracks:
        for (values, label), color in zip(curves, ("#174e69", "#9d532c")):
            ax.plot(values[window], depth[window], label=label, color=color, linewidth=1)
        ax.axhspan(top, base, color="#2d8b60", alpha=0.13)
        ax.set_title(title)
        ax.grid(alpha=0.23)
        if len(curves) > 1:
            ax.legend(loc="best")
    axes[0].set(ylabel="Profondeur [m]", ylim=(base + 15, top - 15))
    fig.suptitle(f"{las.well.WELL.value} · Contrôle de l’intervalle {top:.2f}–{base:.2f} m")
    fig.savefig("controle_intervalles_15_9-13.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
