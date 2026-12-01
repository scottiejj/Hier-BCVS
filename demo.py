import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from hier_bcvs import fit, posthoc, predict


def simulate(cfg):
    """Cells from J Gaussian clusters; the outcome depends on the patient's cluster proportions."""
    rng = np.random.RandomState(cfg["seed"])
    J, G, K, M = cfg["J"], cfg["G"], cfg["K_true"], cfg["n_patients"]
    h = J // 2
    beta = np.r_[np.full(h, cfg["beta_max"]), np.full(J - h, -cfg["beta_max"] * h / (J - h))]
    pi = rng.dirichlet(cfg["alpha_base"] * np.ones(J), size=M)
    y = rng.binomial(1, 1 / (1 + np.exp(-pi @ beta)))
    mu = np.zeros((J, G))
    mu[:, :K] = rng.normal(0, np.sqrt(cfg["signal_strength"]), size=(J, K))
    low, high = cfg["cells_per_patient"]
    n_cells = rng.randint(low, high + 1, size=M)
    patient = np.repeat(np.arange(M), n_cells)
    cluster = np.concatenate([rng.choice(J, size=n, p=p) for n, p in zip(n_cells, pi)])
    X = mu[cluster] + rng.normal(0, np.sqrt(cfg["noise_variance"]), size=(len(patient), G))
    return X.astype(np.float32), patient, y, cluster


def main(path=Path(__file__).parent / "config" / "simulation.yaml"):
    with open(path) as f:
        config = yaml.safe_load(f)
    data = config["data"]
    X, patient, y, cluster = simulate(data)
    n_train = int(data["train_frac"] * len(y))
    train = patient < n_train
    print(f"Train: {n_train} patients, {train.sum()} cells. "
          f"Test: {len(y) - n_train} patients, {(~train).sum()} cells.")

    fitted = fit(X[train], patient[train], y[:n_train], config)
    probability, _ = predict(fitted, X[~train], patient[~train] - n_train, config)
    scores = posthoc(fitted, X[train], patient[train])

    selected = (scores["global_pip"] > 0.5).numpy()
    informative = np.arange(X.shape[1]) < data["K_true"]
    print(f"Held-out ROC AUC: {roc_auc_score(y[n_train:], probability.numpy()):.3f}")
    print(f"Training ROC AUC: {roc_auc_score(y[:n_train], (fitted['pi'] @ fitted['beta']).numpy()):.3f}")
    print(f"Adjusted Rand index of the cell clusters: "
          f"{adjusted_rand_score(cluster[train], scores['cluster'].numpy()):.3f}")
    print(f"Selected features (PIP > 0.5): {(selected & informative).sum()} of "
          f"{informative.sum()} informative, {(selected & ~informative).sum()} of "
          f"{(~informative).sum()} noise")


if __name__ == "__main__":
    main(*sys.argv[1:2])
