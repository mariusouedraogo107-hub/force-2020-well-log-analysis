"""Entraîner et évaluer une forêt aléatoire sur des puits FORCE 2020."""

import argparse
import json
from pathlib import Path

import lasio
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit


CURVES = ("GR", "RDEP", "RHOB", "NPHI", "DTC")
TARGET = "FORCE_2020_LITHOFACIES_LITHOLOGY"


def load_well(path):
    las = lasio.read(path, null_policy="strict")
    if TARGET not in las.keys():
        return None
    labels = las[TARGET]
    valid = np.isfinite(labels)
    features = np.column_stack([
        las[name] if name in las.keys() else np.full(labels.shape, np.nan)
        for name in CURVES
    ])
    valid &= np.isfinite(features).any(axis=1)
    if not valid.any():
        return None
    return features[valid], labels[valid].astype(int), np.full(valid.sum(), path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path, default=Path("resultats_lithologie.json"))
    parser.add_argument("--pilot-output", type=Path, help="Prédictions du puits 15/9-13 réservé au test.")
    args = parser.parse_args()
    paths = sorted(args.directory.rglob("*.las"))
    wells = []
    for path in paths:
        well = load_well(path)
        if well is not None:
            wells.append(well)
    if len(wells) < 2:
        parser.error("Au moins deux puits avec des lithologies et des courbes sont nécessaires.")
    features, labels, groups = (np.concatenate(parts) for parts in zip(*wells))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(features, labels, groups))
    train_wells = np.unique(groups[train]).tolist()
    test_wells = np.unique(groups[test]).tolist()
    assert set(train_wells).isdisjoint(test_wells)

    # Échantillonnage reproductible de l'entraînement. Le test conserve tous ses points.
    rng = np.random.default_rng(42)
    train = rng.choice(train, size=min(160_000, train.size), replace=False)
    model = RandomForestClassifier(
        n_estimators=48, max_depth=16, min_samples_leaf=8, n_jobs=4, random_state=42
    )
    model.fit(features[train], labels[train])
    predicted = model.predict(features[test])
    if args.pilot_output:
        pilot = "15_9-13"
        if pilot not in test_wells:
            parser.error("Le puits pilote doit appartenir au test.")
        las = lasio.read(next(path for path in paths if path.stem == pilot), null_policy="strict")
        pilot_features = np.column_stack([las[name] for name in CURVES])
        valid = np.isfinite(pilot_features).any(axis=1)
        pilot_predictions = np.full(las.index.shape, np.nan)
        pilot_predictions[valid] = model.predict(pilot_features[valid])
        np.savez_compressed(args.pilot_output, depth=las.index, predicted=pilot_predictions)
    classes, counts = np.unique(labels[train], return_counts=True)
    majority = np.full(test.shape, classes[counts.argmax()])
    report = {
        "features": CURVES,
        "las_files": len(paths),
        "train_wells": train_wells,
        "test_wells": test_wells,
        "train_points": train.size,
        "test_points": test.size,
        "train_classes": classes.tolist(),
        "test_classes": np.unique(labels[test]).tolist(),
        "accuracy": accuracy_score(labels[test], predicted),
        "macro_f1": f1_score(labels[test], predicted, average="macro", zero_division=0),
        "majority_accuracy": accuracy_score(labels[test], majority),
        "majority_macro_f1": f1_score(labels[test], majority, average="macro", zero_division=0),
        "per_class": classification_report(labels[test], predicted, output_dict=True, zero_division=0),
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(train_wells)} puits d'entraînement, {len(test_wells)} puits de test")
    print(f"Exactitude : {report['accuracy']:.1%} | F1 macro : {report['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
