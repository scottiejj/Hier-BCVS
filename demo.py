import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from hier_bcvs import fit, posthoc, predict
from simulate_data import simulate_data


def main(path=Path(__file__).parent / "config" / "simulation.yaml"):
    with open(path) as f:
        config = yaml.safe_load(f)
    data = simulate_data(**config["data"])
    X, patient, y = data["X"], data["patient"], data["y"]
    n_train = int(config["train_frac"] * len(y))
    train = patient < n_train
    print(f"Train: {n_train} patients, {train.sum()} cells. "
          f"Test: {len(y) - n_train} patients, {(~train).sum()} cells.")

    fitted = fit(X[train], patient[train], y[:n_train], config)
    probability, _ = predict(fitted, X[~train], patient[~train] - n_train, config)
    scores = posthoc(fitted, X[train], patient[train])

    selected = (scores["global_pip"] > 0.5).numpy()
    informative = np.arange(X.shape[1]) < config["data"]["K_true"]
    print(f"Held-out ROC AUC: {roc_auc_score(y[n_train:], probability.numpy()):.3f}")
    print(f"Training ROC AUC: {roc_auc_score(y[:n_train], (fitted['pi'] @ fitted['beta']).numpy()):.3f}")
    print(f"Adjusted Rand index of the cell clusters: "
          f"{adjusted_rand_score(data['cluster'][train], scores['cluster'].numpy()):.3f}")
    print(f"Selected features (PIP > 0.5): {(selected & informative).sum()} of "
          f"{informative.sum()} informative, {(selected & ~informative).sum()} of "
          f"{(~informative).sum()} noise")


if __name__ == "__main__":
    main(*sys.argv[1:2])
