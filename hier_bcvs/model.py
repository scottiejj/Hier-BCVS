"""Hier-BCVS: joint cell clustering, feature selection and patient outcome prediction."""

import math

import numpy as np
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import ClippedAdam
from sklearn.mixture import GaussianMixture
from torch.distributions import constraints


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


def log_components(X, phi, mu, sigma, mu0, sigma0):
    """Background, cluster and mixture log densities, shapes (n, 1, K), (n, J, K), (n, J, K)."""
    phi = phi.clamp(1e-6, 1 - 1e-6)
    background = dist.Normal(mu0, sigma0).log_prob(X)[:, None, :]
    cluster = dist.Normal(mu, sigma).log_prob(X[:, None, :])
    mixture = torch.logaddexp(phi.log() + cluster, torch.log1p(-phi) + background)
    return background, cluster, mixture


def observe_cells(X, patient, pi, components, batch_size):
    size = None if not batch_size or batch_size >= len(X) else int(batch_size)
    with pyro.plate("cells", len(X), subsample_size=size, device=X.device) as idx:
        _, _, mixture = log_components(X[idx], *components)
        joint = pi[patient[idx]].clamp_min(1e-30).log() + mixture.sum(-1)
        pyro.factor("cell_likelihood", joint.logsumexp(dim=1))


def pi_guide(initial):
    concentration = pyro.param("alpha_q", initial, constraint=constraints.positive)
    return pyro.sample("pi", dist.Dirichlet(concentration).to_event(1))


def location_scale(name, initial, scale, family):
    loc = pyro.param(name + "_loc", initial)
    sd = pyro.param(name + "_sd", torch.full_like(initial, scale), constraint=constraints.positive)
    return pyro.sample(name, family(loc, sd).to_event(initial.ndim))


def optimize(model, guide, steps, lr, print_every, patience, window, rel_tol, label):
    """Run SVI. With patience > 0, stop once the windowed mean loss stops improving."""
    svi = SVI(model, guide, ClippedAdam({"lr": lr, "clip_norm": 10.0}), loss=Trace_ELBO())
    losses, best, stalled = [], math.inf, 0
    for step in range(1, steps + 1):
        loss = svi.step()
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


def proportions():
    concentration = pyro.param("alpha_q").detach()
    return concentration / concentration.sum(-1, keepdim=True)


def fit(X, patient, y, config):
    """Fit the variational posterior. y[m] is the outcome of patient m."""
    m, t = config["model"], config["training"]
    device = resolve_device(t["device"])
    X, patient, n_patients = check_cells(X, patient, device)
    y = torch.as_tensor(y, dtype=X.dtype, device=device)
    if y.shape != (n_patients,) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Supply one binary outcome per patient in index order")
    n_clusters, n_features = int(m["J"]), X.shape[1]
    reg_var, seed = float(m["reg_var"]), int(t["seed"])
    prior = {k: X.new_tensor(float(m[k]))
             for k in ("alpha", "tau", "phi_a0", "phi_b0", "sigma_mu", "sigma_mu0", "a0", "b0")}

    gmm = GaussianMixture(n_clusters, covariance_type="diag", reg_covar=0.01,
                          n_init=int(t["gmm_n_init"]), random_state=seed)
    cells = X.cpu().numpy().astype(np.float64)
    gmm.fit(cells)
    means = X.new_tensor(gmm.means_)
    counts = X.new_full((n_patients, n_clusters), 0.1)
    counts.index_add_(0, patient, X.new_tensor(gmm.predict_proba(cells)))
    zeros = X.new_zeros(n_features)

    def model():
        phi = pyro.sample("phi", dist.Beta(prior["phi_a0"], prior["phi_b0"])
                          .expand([n_features]).to_event(1))
        mu = pyro.sample("mu", dist.Normal(zeros, prior["sigma_mu"]).expand(means.shape).to_event(2))
        mu0 = pyro.sample("mu0", dist.Normal(zeros, prior["sigma_mu0"]).to_event(1))
        variance_prior = dist.InverseGamma(prior["a0"], prior["b0"]).expand([n_features]).to_event(1)
        var = pyro.sample("var", variance_prior)
        var0 = pyro.sample("var0", variance_prior)
        beta = pyro.sample("beta", dist.Normal(X.new_zeros(n_clusters), prior["tau"]).to_event(1))
        pi = pyro.sample("pi", dist.Dirichlet(prior["alpha"] * torch.ones_like(counts)).to_event(1))
        pyro.sample("y", dist.Bernoulli(logits=pi @ beta).to_event(1), obs=y)
        components = (phi, mu, var.clamp_min(reg_var).sqrt(), mu0, var0.clamp_min(reg_var).sqrt())
        observe_cells(X, patient, pi, components, t["batch_size"])

    def guide():
        a = pyro.param("phi_a", torch.full_like(zeros, 2.), constraint=constraints.positive)
        b = pyro.param("phi_b", torch.full_like(zeros, 2.), constraint=constraints.positive)
        pyro.sample("phi", dist.Beta(a, b).to_event(1))
        location_scale("mu", means, 0.5, dist.Normal)
        location_scale("mu0", zeros, 0.5, dist.Normal)
        location_scale("var", zeros, 0.1, dist.LogNormal)
        location_scale("var0", zeros, 0.1, dist.LogNormal)
        location_scale("beta", X.new_zeros(n_clusters), 0.5, dist.Normal)
        pi_guide(counts)

    pyro.set_rng_seed(seed)
    with pyro.get_param_store().scope():
        optimize(model, guide, int(t["num_steps"]), float(t["lr"]), int(t["print_every"]),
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

    def model():
        pi = pyro.sample("pi", dist.Dirichlet(fitted["alpha"] * initial).to_event(1))
        observe_cells(X, patient, pi, components, t["batch_size"])

    pyro.set_rng_seed(int(t["seed"]) + 1)
    with pyro.get_param_store().scope():
        optimize(model, lambda: pi_guide(initial), int(t["pred_steps"]), float(t["lr"]),
                 int(t["pred_print_every"]), int(t["pred_es_patience"]), int(t["pred_es_window"]),
                 float(t["pred_es_rel_tol"]), "predict")
        pi = proportions()
    return torch.sigmoid(pi @ beta).cpu(), pi.cpu()
