# Hier-BCVS

Hier-BCVS clusters single cells, identifies features that distinguish the clusters, and predicts a binary patient outcome from each patient's cluster proportions.

## Install and run the simulation

Run these commands.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The demo fits 80 simulated patients and predicts outcomes for 20 held-out patients. It reports ROC AUC, cluster agreement with the simulated labels (adjusted Rand index), and how many informative and noise features were selected. The defaults in [config/simulation.yaml](config/simulation.yaml) reproduce the paper's base setting. To change the settings, copy the YAML file and run `python demo.py path/to/config.yaml`.

## Simulate a dataset in Python

`simulate_data()` draws cluster proportions for each patient, samples cells from those clusters, and generates a binary outcome from the patient's proportions. Here is a smaller example with 30 patients, three clusters, and 20 features. Only the first five features have cluster-specific means.

```python
from simulate_data import simulate_data

data = simulate_data(n_patients=30, cells_per_patient=(30, 60),
                     J=3, G=20, K_true=5, signal_strength=1.0, seed=42)
X, patient, y = data["X"], data["patient"], data["y"]

train = patient < 24
X_train, patient_train, y_train = X[train], patient[train], y[:24]
X_test, patient_test, y_test = X[~train], patient[~train] - 24, y[24:]
```

## Fit, predict, and select features

The example below continues with the simulated data. 

```python
import yaml
from hier_bcvs import fit, predict, posthoc

with open("config/simulation.yaml") as f:
    config = yaml.safe_load(f)
config["model"]["J"] = 3

fitted = fit(X_train, patient_train, y_train, config)
probability, pi_test = predict(fitted, X_test, patient_test, config)
scores = posthoc(fitted, X_train, patient_train)
selected = (scores["global_pip"] > 0.5).nonzero().flatten()
```

`predict` returns an outcome probability and cluster proportions for each test patient. `posthoc` returns a mixture weight (`phi`) and global posterior inclusion probability (`global_pip`) per feature, plus cluster probabilities (`cluster_prob`) and an assignment (`cluster`) per cell. To score held-out cells, use `posthoc(fitted, X_test, patient_test, pi=pi_test)`.

## Compare methods and plot simulation results

The [baselines](baselines/) package includes the three comparison methods used in the simulation study. Each returns one outcome probability per test patient.

| Function | Method |
| --- | --- |
| `gmm_lr` | Logistic regression on cluster proportions estimated by a Gaussian mixture. |
| `oracle_lr` | Logistic regression on proportions from true cell labels. |
| `cloudpred` | Polynomial classifier on soft cluster proportions. Adapted from [He et al.'s CloudPred](https://github.com/bryanhe/CloudPred). |

The example uses short fits to compare all four methods on the same patients at each cluster count (`J`) and seed.

```python
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from baselines import cloudpred, gmm_lr, oracle_lr
from hier_bcvs import fit, predict
from hier_bcvs.plots import plot_sweep
from simulate_data import simulate_data

with open("config/simulation.yaml") as f:
    config = yaml.safe_load(f)
config["training"].update(num_steps=200, pred_steps=100)

rows = []
for J in (2, 3):
    config["model"]["J"] = J
    for seed in (42, 123, 456):
        data = simulate_data(n_patients=60, cells_per_patient=(30, 60), J=J,
                             G=20, K_true=5, signal_strength=1.0, seed=seed)
        X, patient, y = data["X"], data["patient"], data["y"]
        train = patient < 48
        training = (X[train], patient[train], y[:48])
        testing = (X[~train], patient[~train] - 48)

        fitted = fit(*training, config)
        probability, _ = predict(fitted, *testing, config)
        gmm = gmm_lr(*training, *testing, J=J)
        cp = cloudpred(*training, *testing, J=J, num_steps=100, final_steps=50)
        z = data["cluster"]
        oracle = oracle_lr(z[train], patient[train], y[:48], z[~train], testing[1], J=J)

        predictions = {"hier_bcvs": probability, "gmm_lr": gmm["probability"],
                       "cloudpred": cp["probability"], "oracle_lr": oracle["probability"]}
        for method, p in predictions.items():
            rows.append({"J": J, "seed": seed, "method": method,
                         "test_auc": roc_auc_score(y[48:], p)})

results = pd.DataFrame(rows)
results.to_csv("simulation_auc.csv", index=False)
fig = plot_sweep(results, metric="test_auc", x_col="J",
                 x_label="Number of clusters", y_label="Held-out ROC AUC")
fig.savefig("auc_by_cluster_count.png", dpi=170, bbox_inches="tight")
```

Each box summarizes held-out AUC across seeds for one method and cluster count. 

## COMBAT posthoc plot

This example fits COVID-19 status for all 140 blood samples from the COMBAT atlas (COMBAT Consortium, *Cell*, 2022) using 500 principal components. 

```python
import numpy as np
import pandas as pd
import yaml
from hier_bcvs import fit, posthoc
from hier_bcvs.plots import plot_cluster_summary

X = np.load("data/combat_pcs.npy")
cells = pd.read_csv("data/combat_cells.csv.gz")
samples = pd.read_csv("data/combat_samples.csv").sort_values("sample")
with open("config/combat.yaml") as f:
    config = yaml.safe_load(f)

sample = cells["sample"].to_numpy()
fitted = fit(X, sample, samples["covid"].to_numpy(), config)
scores = posthoc(fitted, X, sample)
fig = plot_cluster_summary(fitted, scores["cluster"], cells["cell_type"])
fig.savefig("combat_cluster_summary.png", dpi=170, bbox_inches="tight")
```

![Cluster coefficients and cell type composition in COMBAT](figures/combat_cluster_summary.png)


Zexi Rao, Division of Biostatistics and Health Data Science, University of Minnesota · [MIT License](LICENSE)
