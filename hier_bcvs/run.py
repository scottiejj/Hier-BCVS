"""Fit Hier-BCVS by stochastic variational inference and predict held-out patients."""

import math

import numpy as np
import pyro
import torch
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import ClippedAdam
from sklearn.mixture import GaussianMixture

from .model import guide, heldout_guide, heldout_model, model, proportions


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def check_cells(X, patient, device):
    X = torch.as_tensor(X, dtype=torch.float32, device=device)
    patient = torch.as_tensor(patient, device=device)
    if X.ndim != 2 or min(X.shape) == 0 or not X.isfinite().all():
        raise ValueError("X must be a nonempty, finite cells-by-features matrix")
    if patient.shape != (len(X),) or patient.is_floating_point() or patient.is_complex():
        raise ValueError("Supply one integer patient index per cell")
    patient = patient.long()
    ids = patient.unique()
    if not torch.equal(ids, torch.arange(len(ids), device=device)):
        raise ValueError("Number patients consecutively from zero within each dataset")
    return X, patient, len(ids)


def gmm_init(X, patient, n_patients, n_clusters, n_init, seed):
    """Cluster means and patient-by-cluster cell counts from a diagonal Gaussian mixture."""
    gmm = GaussianMixture(n_clusters, covariance_type="diag", reg_covar=0.01,
                          n_init=n_init, random_state=seed)
    cells = X.cpu().numpy().astype(np.float64)
    gmm.fit(cells)
    counts = X.new_full((n_patients, n_clusters), 0.1)
    counts.index_add_(0, patient, X.new_tensor(gmm.predict_proba(cells)))
    return X.new_tensor(gmm.means_), counts


def optimize(model, guide, args, steps, lr, print_every, patience, window, rel_tol, label):
    """Run SVI. With patience > 0, stop once the windowed mean loss stops improving."""
    svi = SVI(model, guide, ClippedAdam({"lr": lr, "clip_norm": 10.0}), loss=Trace_ELBO())
    losses, best, stalled = [], math.inf, 0
    for step in range(1, steps + 1):
        loss = svi.step(*args)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        losses.append(loss)
        if print_every and (step == 1 or step % print_every == 0):
            print(f"[{label}] step {step:6d}  loss {loss:.1f}", flush=True)
        if patience and step % window == 0:
            current = float(np.mean(losses[-window:]))
            if math.isinf(best) or (best - current) / abs(best) > rel_tol:
                best, stalled = current, 0
            else:
                stalled += 1
            if stalled >= patience:
                print(f"[{label}] stopped at step {step}", flush=True)
                break
    return losses


def fit(X, patient, y, config):
    """Fit the variational posterior. y[m] is the outcome of patient m."""
    m, t = config["model"], config["training"]
    device = resolve_device(t["device"])
    X, patient, n_patients = check_cells(X, patient, device)
    y = torch.as_tensor(y, dtype=X.dtype, device=device)
    if y.shape != (n_patients,) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Supply one binary outcome per patient in index order")
    reg_var, seed = float(m["reg_var"]), int(t["seed"])
    means, counts = gmm_init(X, patient, n_patients, int(m["J"]), int(t["gmm_n_init"]), seed)

    pyro.set_rng_seed(seed)
    with pyro.get_param_store().scope():
        optimize(model, guide, (X, patient, y, means, counts, m, t["batch_size"]),
                 int(t["num_steps"]), float(t["lr"]), int(t["print_every"]),
                 int(t["es_patience"]) if t["early_stop"] else 0, int(t["es_window"]),
                 float(t["es_rel_tol"]), "fit")
        p = {k: v.detach().cpu() for k, v in pyro.get_param_store().items()}
        pi = proportions().cpu()
    return dict(phi=p["phi_a"] / (p["phi_a"] + p["phi_b"]), mu=p["mu_loc"], mu0=p["mu0_loc"],
                sigma=p["var_loc"].exp().clamp_min(reg_var).sqrt(),
                sigma0=p["var0_loc"].exp().clamp_min(reg_var).sqrt(),
                beta=p["beta_loc"], beta_sd=p["beta_sd"], pi=pi, alpha=float(m["alpha"]))


def predict(fitted, X, patient, config):
    """Infer proportions of new patients from their cells. Return probabilities and proportions."""
    t = config["training"]
    device = resolve_device(t["device"])
    X, patient, n_patients = check_cells(X, patient, device)
    if X.shape[1] != len(fitted["phi"]):
        raise ValueError("Use the same feature columns as in training")
    beta = fitted["beta"].to(device)
    components = tuple(fitted[k].to(device) for k in ("phi", "mu", "sigma", "mu0", "sigma0"))
    initial = X.new_ones(n_patients, len(beta))

    pyro.set_rng_seed(int(t["seed"]) + 1)
    with pyro.get_param_store().scope():
        optimize(heldout_model, heldout_guide,
                 (X, patient, initial, fitted["alpha"], components, t["batch_size"]),
                 int(t["pred_steps"]), float(t["lr"]), int(t["pred_print_every"]),
                 int(t["pred_es_patience"]), int(t["pred_es_window"]),
                 float(t["pred_es_rel_tol"]), "predict")
        pi = proportions()
    return torch.sigmoid(pi @ beta).cpu(), pi.cpu()
