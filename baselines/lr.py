"""Logistic regression on cluster proportions, with fitted (GMM + LR) or true (Oracle LR) clusters."""

import numpy as np
import statsmodels.api as sm
from sklearn.mixture import GaussianMixture


def proportions(cluster, patient, J):
    P = np.zeros((patient.max() + 1, J))
    np.add.at(P, (patient, cluster), 1)
    return P / P.sum(1, keepdims=True)


def logistic(P, y):
    """Unpenalised, without intercept: the proportions sum to one."""
    try:
        return sm.Logit(y, P).fit(method="newton", maxiter=500, disp=0).params
    except Exception:
        return sm.Logit(y, P).fit(method="bfgs", maxiter=5000, disp=0).params


def probability(P, beta):
    return 1 / (1 + np.exp(-P @ beta))


def gmm_lr(X, patient, y, X_test, patient_test, J, n_init=5, seed=0, reg_covar=0.01):
    X, X_test = np.asarray(X, dtype=np.float64), np.asarray(X_test, dtype=np.float64)
    gmm = GaussianMixture(J, covariance_type="diag", n_init=n_init, random_state=seed, reg_covar=reg_covar).fit(X)
    cluster = gmm.predict(X)
    beta = logistic(proportions(cluster, patient, J), y)
    return dict(probability=probability(proportions(gmm.predict(X_test), patient_test, J), beta),
                beta=beta, cluster=cluster)


def oracle_lr(cluster, patient, y, cluster_test, patient_test, J):
    beta = logistic(proportions(cluster, patient, J), y)
    return dict(probability=probability(proportions(cluster_test, patient_test, J), beta), beta=beta)
