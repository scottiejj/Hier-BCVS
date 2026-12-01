# Hier-BCVS

Hier-BCVS is a hierarchical Bayesian model that jointly identifies latent cell clusters, selects features that distinguish these clusters, and predicts binary patient outcomes from patient-specific cluster proportions. The proportions follow a Dirichlet prior and enter the outcome model through logistic regression. Each cell-level feature follows a mixture of cluster-specific and shared background Gaussian components, weighted by a feature-specific probability shared across cells and patients. Posterior inference uses stochastic variational inference implemented in Pyro.

| File | Content |
| --- | --- |
| `hier_bcvs/model.py` | Model, variational guide, `fit` and `predict` |
| `hier_bcvs/posthoc.py` | Feature scores and cell cluster probabilities |
| `config/combat.yaml` | Settings of the COMBAT analysis |
| `config/simulation.yaml` | Base setting of the simulation study |
| `demo.py` | Simulates one data set and fits it |

## Install


```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the demo

```sh
python demo.py
```

The demo generates one data set from the base setting of the simulation study: 100 patients with 100 to 500 cells each, 10 clusters, and 500 features of which the first 25 have cluster-specific means. The script fits the first 80 patients, predicts the remaining 20, and prints the held-out ROC AUC, the adjusted Rand index of the cell clusters, and the number of selected features.

All settings are in `config/simulation.yaml`. To use another configuration file, run `python demo.py path/to/config.yaml`.

## Use your own data

Supply a matrix of continuous features with one row per cell, one integer patient index per row, and one binary training outcome per patient. Number patients from zero within each split so that `y_train[m]` labels patient `m`. 
The inputs are NumPy arrays or torch tensors. An example dataset looks like this:

```python
import numpy as np

X_train = np.array([[ 0.21, -1.30,  0.75],   # patient 0
                    [ 1.42,  0.08, -0.33],   # patient 0
                    [-0.57,  0.91,  1.10],   # patient 0
                    [ 0.66, -0.24, -1.85],   # patient 1
                    [-1.02,  1.37,  0.48]],  # patient 1
                   dtype=np.float32)         # cells x features
patient_train = np.array([0, 0, 0, 1, 1])    # one index per cell
y_train = np.array([1, 0])                   # one outcome per patient
```

`X_test` and `patient_test` have the same layout.

```python
import yaml
from hier_bcvs import fit, predict, posthoc

with open("config/combat.yaml") as f:
    config = yaml.safe_load(f)

fitted = fit(X_train, patient_train, y_train, config)
probability, pi_test = predict(fitted, X_test, patient_test, config)
scores = posthoc(fitted, X_train, patient_train)
selected_columns = (scores["global_pip"] > 0.5).nonzero().flatten()
```

`fit` initializes with a diagonal Gaussian mixture and uses mean-field variational inference in Pyro. It sums over cell cluster membership exactly and prints the loss every `print_every` steps.

`predict` holds the fitted global parameters fixed and estimates only the new patients' proportions. It returns one probability per patient and a patients-by-clusters matrix, both in patient index order.


## Configuration

The `model` block sets the number of clusters `J`, the prior hyperparameters, and the variance floor `reg_var`. The `training` block sets the optimizer, the cell minibatch, early stopping, the held-out inference, the device, and the seed. `device: auto` uses a GPU when one is available.

`config/combat.yaml` holds the settings of the COMBAT analysis. 

## Posthoc outputs

`posthoc` uses variational point estimates, including the median for each variance. For test cells, pass `pi=pi_test`. Feature scores follow the input column order.

| Output | Interpretation |
| --- | --- |
| `phi` | Fitted mean of the feature's cluster-component mixture weight. |
| `global_pip` | Posthoc probability from comparing one cluster-mixture model against one background model for the feature across all supplied cells, using `phi` as the prior weight. |
| `cluster_prob` | Cells-by-clusters matrix of posterior cluster probabilities, in input row order. |
| `cluster` | Most probable cluster for each cell. |

## Author

Zexi Rao, Division of Biostatistics and Health Data Science, University of Minnesota

## License

MIT. See `LICENSE`.
