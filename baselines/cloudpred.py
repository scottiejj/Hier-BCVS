"""CloudPred (He et al., 2022), adapted from https://github.com/bryanhe/CloudPred.

Fixed learning rates replace the learning rate search on a validation set.
"""

import copy
import math

import numpy as np
import torch
from sklearn.mixture import GaussianMixture


class Gaussian(torch.nn.Module):
    def __init__(self, mu, invvar):
        super().__init__()
        self.mu = torch.nn.Parameter(mu)
        self.invvar = torch.nn.Parameter(invvar)

    def forward(self, x):
        invvar = torch.abs(self.invvar).clamp(1e-5)
        return -0.5 * (math.log(2 * math.pi) - torch.sum(torch.log(invvar))
                       + torch.sum((self.mu - x) ** 2 * invvar, dim=1))


class Mixture(torch.nn.Module):
    def __init__(self, components, weights):
        super().__init__()
        self.component = torch.nn.ModuleList(components)
        self.weights = torch.nn.Parameter(torch.Tensor(weights).unsqueeze(1))

    def log_density(self, x):
        return torch.cat([c(x).unsqueeze(0) for c in self.component])

    def forward(self, x):
        logp = self.log_density(x)
        p = torch.exp(logp - logp.max(0)[0]) * self.weights
        return torch.mean(p / torch.sum(p, 0), 1)


class Polynomial(torch.nn.Module):
    def __init__(self, centers, degree=2):
        super().__init__()
        self.degree = degree
        self.a = torch.nn.Parameter(torch.zeros(degree, centers))
        self.c = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = torch.sum(sum(self.a[i] * x ** (i + 1) for i in range(self.degree)), dim=1) + self.c
        return torch.stack([torch.zeros_like(z), z], dim=1)

    def least_squares(self, x, y):
        x = np.concatenate([x ** (i + 1) for i in range(self.degree)] + [np.ones((len(x), 1))], axis=1)
        w = np.linalg.pinv(x) @ (2 * y - 1)
        self.a.data = torch.Tensor(w[:-1].reshape(self.a.shape))
        self.c.data = torch.Tensor([w[-1]])


class Classifier(torch.nn.Module):
    def __init__(self, mixture, centers):
        super().__init__()
        self.mixture = mixture
        self.polynomial = Polynomial(centers)

    def forward(self, x):
        return self.polynomial(self.mixture(x).unsqueeze(0))


def bags(X, patient):
    X = np.asarray(X, dtype=np.float32)
    return [torch.from_numpy(X[patient == m]) for m in range(patient.max() + 1)]


def cloudpred(X, patient, y, X_test, patient_test, J, lr=1e-3, num_steps=1000, final_steps=1000,
              final_lr=1e-4, seed=0):
    train = bags(X, patient)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    gmm = GaussianMixture(J, covariance_type="diag", random_state=seed).fit(torch.cat(train).numpy())
    mixture = Mixture([Gaussian(torch.Tensor(gmm.means_[j]), torch.Tensor(1 / gmm.covariances_[j]))
                       for j in range(J)], gmm.weights_)
    classifier = Classifier(mixture, J)
    loss_fn = torch.nn.CrossEntropyLoss()

    features = torch.stack([mixture(x).detach() for x in train])
    classifier.polynomial.least_squares(features.numpy(), y.numpy())
    optimizer = torch.optim.SGD(classifier.polynomial.parameters(), lr=lr, momentum=0.9)
    for _ in range(num_steps):
        loss = loss_fn(classifier.polynomial(features), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    optimizer = torch.optim.SGD(classifier.parameters(), lr=final_lr, momentum=0.9)
    best, best_state = float("inf"), copy.deepcopy(classifier.state_dict())
    for _ in range(final_steps):
        total = 0.0
        for x, label in zip(train, y):
            loss = loss_fn(classifier(x), label.unsqueeze(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if total / len(train) < best:
            best, best_state = total / len(train), copy.deepcopy(classifier.state_dict())
    classifier.load_state_dict(best_state)

    with torch.no_grad():
        probability = torch.cat([torch.softmax(classifier(x), dim=1)[:, 1] for x in bags(X_test, patient_test)])
        cells = torch.from_numpy(np.asarray(X, dtype=np.float32))
        cluster = (mixture.log_density(cells).T + torch.log(mixture.weights.squeeze() + 1e-10)).argmax(1)
    return dict(probability=probability.numpy(), beta=classifier.polynomial.a[0].detach().numpy(),
                cluster=cluster.numpy())
