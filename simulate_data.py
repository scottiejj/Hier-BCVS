"""Data-generating mechanism of the simulation study."""

import numpy as np


def simulate_data(n_patients=100, cells_per_patient=(100, 500), J=10, G=500, K_true=25,
                  signal_strength=0.1, noise_variance=1.0, alpha_base=1.0, beta_max=8.0, seed=42):
    """Simulate cells from J Gaussian clusters and a binary outcome per patient.

    The first J // 2 clusters have coefficient beta_max and the others a negative
    coefficient that makes the coefficients sum to zero. The first K_true of the G
    features have cluster-specific means with variance signal_strength.
    """
    rng = np.random.RandomState(seed)
    h = J // 2
    beta = np.r_[np.full(h, beta_max), np.full(J - h, -beta_max * h / (J - h))]
    pi = rng.dirichlet(alpha_base * np.ones(J), size=n_patients)
    rng.normal(size=n_patients)  # unused; keeps the random stream of the paper's data sets
    y = rng.binomial(1, 1 / (1 + np.exp(-pi @ beta)))
    mu = np.zeros((J, G))
    mu[:, :K_true] = rng.normal(0, np.sqrt(signal_strength), size=(J, K_true))
    low, high = cells_per_patient
    n_cells = rng.randint(low, high + 1, size=n_patients)

    X, cluster = [], []
    for i in range(n_patients):
        z = rng.choice(J, size=n_cells[i], p=pi[i])
        X.append(mu[z] + rng.normal(0, np.sqrt(noise_variance), size=(n_cells[i], G)))
        cluster.append(z)
    return dict(X=np.concatenate(X).astype(np.float32),
                patient=np.repeat(np.arange(n_patients), n_cells),
                y=y, cluster=np.concatenate(cluster), beta=beta, pi=pi, mu=mu)
