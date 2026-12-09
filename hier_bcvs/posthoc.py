"""Post hoc feature scores and cell cluster probabilities at the variational point estimates."""

import torch

from .model import log_components
from .run import check_cells, resolve_device


@torch.no_grad()
def posthoc(fitted, X, patient, pi=None, device="auto", chunk_size=4096):
    """Score the supplied cells. For held-out patients pass the proportions returned by predict."""
    device = resolve_device(device)
    X, patient, n_patients = check_cells(X, patient, device)
    pi = (fitted["pi"] if pi is None else pi).to(device)
    phi = fitted["phi"].to(device).clamp(1e-6, 1 - 1e-6)
    components = tuple(fitted[k].to(device) for k in ("mu", "sigma", "mu0", "sigma0"))
    if X.shape[1] != len(phi) or pi.shape != (n_patients, len(fitted["beta"])):
        raise ValueError("Match feature columns and patient proportions to the supplied cells")

    llr = torch.zeros(len(phi), dtype=torch.float64, device=device)
    cluster_prob = []
    for cells, ids in zip(X.split(chunk_size), patient.split(chunk_size)):
        background, cluster, mixture = log_components(cells, phi, *components)
        log_pi = pi[ids].clamp_min(1e-30).log()
        llr += ((log_pi[:, :, None] + cluster).logsumexp(1) - background[:, 0]).sum(0, dtype=torch.float64)
        cluster_prob.append((log_pi + mixture.sum(-1)).softmax(dim=1).cpu())
    cluster_prob = torch.cat(cluster_prob)
    return dict(phi=phi.cpu(),
                global_pip=(phi.double().logit() + llr).sigmoid().cpu(),
                cluster_prob=cluster_prob,
                cluster=cluster_prob.argmax(dim=1))
