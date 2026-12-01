"""Tester la sensibilité d’Archie sur les intervalles candidats de 15/9-13."""

import argparse
import csv
from itertools import product
from pathlib import Path

import lasio
import numpy as np

from analyser_puits import plt
from reperer_intervalles import FLUID_DENSITY, MATRIX_DENSITY


RW = (0.03, 0.06, 0.10, 0.20)
A = (0.8, 1.0, 1.2)
M = (1.8, 2.0, 2.2)
N = (1.8, 2.0, 2.2)
REFERENCE = (0.10, 1.0, 2.0, 2.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("las", type=Path)
    parser.add_argument("intervals", type=Path)
    args = parser.parse_args()
    las = lasio.read(args.las, null_policy="strict")
    depth, rt = las.index, las["RDEP"]
    phi = (MATRIX_DENSITY - las["RHOB"]) / (MATRIX_DENSITY - FLUID_DENSITY)
    valid = np.isfinite(rt) & (rt > 0) & np.isfinite(phi) & (phi > 0) & (phi < 1)
    with args.intervals.open(newline="", encoding="utf-8") as source:
        intervals = list(csv.DictReader(source))
    if not intervals:
        parser.error("Aucun intervalle candidat.")
    main_interval = max(intervals, key=lambda row: float(row["thickness_md_m"]))

    rows, summaries = [], []
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for interval in intervals:
        top, base = (float(interval[key]) for key in ("top_md_m", "base_md_m"))
        mask = valid & (depth >= top) & (depth < base)
        if not mask.any():
            parser.error(f"Aucune paire porosité/résistivité valide entre {top} et {base} m.")
        interval_phi, interval_rt = phi[mask], rt[mask]
        # Valeur apparente selon Archie si le point est entièrement saturé en eau.
        rwa = interval_rt * interval_phi ** REFERENCE[2] / REFERENCE[1]
        scenarios = {}
        for rw, a, m, n in product(RW, A, M, N):
            sw = (a * rw / (interval_phi**m * interval_rt)) ** (1 / n)
            median = float(np.median(sw))
            scenarios[(rw, a, m, n)] = median
            rows.append((top, base, int(mask.sum()), rw, a, m, n, median, float(np.mean(sw > 1))))
        low, high = min(scenarios.values()), max(scenarios.values())
        rwa_median = float(np.median(rwa))
        central = scenarios[REFERENCE]
        summaries.append((top, base, rwa_median, central, low, high))
        print(f"{top:.2f}-{base:.2f} | Rwa={rwa_median:.3f} | Sw={central:.1%} | plage {low:.1%}-{high:.1%}")
        ref_values = [scenarios[(rw, *REFERENCE[1:])] for rw in RW]
        ax.plot(RW, 100 * np.array(ref_values), marker="o", label=f"{top:.0f}–{base:.0f} m")
        if interval == main_interval:
            ranges = [[value for params, value in scenarios.items() if params[0] == rw] for rw in RW]
            ax.fill_between(RW, [100 * min(values) for values in ranges],
                            [100 * max(values) for values in ranges], alpha=0.17, color="#555555",
                            label="Variation de a, m et n · intervalle principal")

    with Path("sensibilite_archie_15_9-13.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("top_md_m", "base_md_m", "samples", "rw_ohm_m", "a", "m", "n",
                         "median_sw_raw", "fraction_sw_above_one"))
        writer.writerows(rows)
    with Path("synthese_archie_15_9-13.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("top_md_m", "base_md_m", "median_rwa_ohm_m", "reference_median_sw",
                         "min_scenario_median_sw", "max_scenario_median_sw"))
        writer.writerows(summaries)
    ax.axhline(100, linestyle="--", color="#777777", linewidth=0.8)
    ax.set(xlabel="Rw supposée [Ω·m]", ylabel="Sw médiane brute [%]",
           title="15/9-13 · Sensibilité d’Archie à Rw")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.savefig("sensibilite_archie_15_9-13.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
