"""Hier-BCVS model and mean-field variational guide."""

import pyro
import pyro.distributions as dist
import torch
from torch.distributions import constraints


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


def location_scale(name, initial, scale, family):
    loc = pyro.param(name + "_loc", initial)
    sd = pyro.param(name + "_sd", torch.full_like(initial, scale), constraint=constraints.positive)
    return pyro.sample(name, family(loc, sd).to_event(initial.ndim))


def model(X, patient, y, means, counts, m, batch_size):
    """m is the model block of the configuration; means and counts set the shapes."""
    prior = {k: X.new_tensor(float(m[k]))
             for k in ("alpha", "tau", "phi_a0", "phi_b0", "sigma_mu", "sigma_mu0", "a0", "b0")}
    reg_var = float(m["reg_var"])
    zeros = X.new_zeros(X.shape[1])
    phi = pyro.sample("phi", dist.Beta(prior["phi_a0"], prior["phi_b0"]).expand(zeros.shape).to_event(1))
    mu = pyro.sample("mu", dist.Normal(zeros, prior["sigma_mu"]).expand(means.shape).to_event(2))
    mu0 = pyro.sample("mu0", dist.Normal(zeros, prior["sigma_mu0"]).to_event(1))
    variance_prior = dist.InverseGamma(prior["a0"], prior["b0"]).expand(zeros.shape).to_event(1)
    var = pyro.sample("var", variance_prior)
    var0 = pyro.sample("var0", variance_prior)
    beta = pyro.sample("beta", dist.Normal(X.new_zeros(len(means)), prior["tau"]).to_event(1))
    pi = pyro.sample("pi", dist.Dirichlet(prior["alpha"] * torch.ones_like(counts)).to_event(1))
    pyro.sample("y", dist.Bernoulli(logits=pi @ beta).to_event(1), obs=y)
    components = (phi, mu, var.clamp_min(reg_var).sqrt(), mu0, var0.clamp_min(reg_var).sqrt())
    observe_cells(X, patient, pi, components, batch_size)


def guide(X, patient, y, means, counts, m, batch_size):
    """means and counts are the initial cluster means and patient-by-cluster cell counts."""
    zeros = X.new_zeros(X.shape[1])
    a = pyro.param("phi_a", torch.full_like(zeros, 2.), constraint=constraints.positive)
    b = pyro.param("phi_b", torch.full_like(zeros, 2.), constraint=constraints.positive)
    pyro.sample("phi", dist.Beta(a, b).to_event(1))
    location_scale("mu", means, 0.5, dist.Normal)
    location_scale("mu0", zeros, 0.5, dist.Normal)
    location_scale("var", zeros, 0.1, dist.LogNormal)
    location_scale("var0", zeros, 0.1, dist.LogNormal)
    location_scale("beta", X.new_zeros(len(means)), 0.5, dist.Normal)
    pi_guide(counts)


def heldout_model(X, patient, initial, alpha, components, batch_size):
    """Proportions of new patients given fixed fitted components."""
    pi = pyro.sample("pi", dist.Dirichlet(alpha * initial).to_event(1))
    observe_cells(X, patient, pi, components, batch_size)


def heldout_guide(X, patient, initial, alpha, components, batch_size):
    pi_guide(initial)


def pi_guide(initial):
    concentration = pyro.param("alpha_q", initial, constraint=constraints.positive)
    return pyro.sample("pi", dist.Dirichlet(concentration).to_event(1))


def proportions():
    concentration = pyro.param("alpha_q").detach()
    return concentration / concentration.sum(-1, keepdim=True)
