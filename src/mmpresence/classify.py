"""Small multiclass classifier for per-window features.

Multinomial logistic regression (softmax over linear scores) with an L2
penalty, fitted with L-BFGS. A few hundred windows of five or so
features do not need more than that, and the weights can be read: after
standardising, each weight says how far one standard deviation of a
feature moves a class score.

Features are standardised with the training mean and std, so the penalty
treats a feature in Hz and one in log energy alike. A feature that is
constant over the training set gets std 1 instead of 0.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import beta, binom


@dataclass
class Softmax:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray  # (n_features + 1, n_classes), last row is the bias

    def scores(self, x):
        z = (np.asarray(x, dtype=float) - self.mean) / self.std
        return z @ self.weights[:-1] + self.weights[-1]

    def predict_proba(self, x):
        s = self.scores(x)
        return np.exp(s - logsumexp(s, axis=1, keepdims=True))

    def predict(self, x):
        return np.argmax(self.scores(x), axis=1)


def fit_softmax(x, y, n_classes=None, l2=1e-2):
    """Fit Softmax to features x (n, d) and integer labels y (n,).

    l2 multiplies the sum of squared weights (bias left out) and is added
    to the mean cross-entropy. Raises ValueError on non-finite features,
    which would otherwise come out as NaN weights.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    n, d = x.shape
    k = int(y.max()) + 1 if n_classes is None else n_classes
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    z = np.hstack([(x - mean) / std, np.ones((n, 1))])
    onehot = np.eye(k)[y]
    mask = np.ones((d + 1, k))
    mask[-1] = 0.0  # no penalty on the bias

    def loss_grad(w_flat):
        w = w_flat.reshape(d + 1, k)
        s = z @ w
        lse = logsumexp(s, axis=1, keepdims=True)
        loss = np.mean(lse[:, 0] - np.sum(s * onehot, axis=1))
        loss += l2 * np.sum((w * mask) ** 2)
        grad = z.T @ (np.exp(s - lse) - onehot) / n + 2 * l2 * w * mask
        return loss, grad.ravel()

    res = minimize(loss_grad, np.zeros((d + 1) * k), jac=True, method="L-BFGS-B")
    return Softmax(mean, std, res.x.reshape(d + 1, k))


def confusion_matrix(y_true, y_pred, n_classes):
    """Counts, rows the true class and columns the predicted one."""
    m = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return m


def rate_interval(k, n, conf=0.95):
    """Clopper-Pearson interval for a rate seen as k events in n trials.

    Exact (beta quantiles), so it never covers less than conf; with k = 0
    the lower end is 0 and the upper end is 1 - ((1 - conf) / 2) ** (1 / n),
    about 3.7 / n at 95 %. Returns (low, high).
    """
    if not 0 <= k <= n or n < 1:
        raise ValueError(f"need 0 <= k <= n and n >= 1, got k={k}, n={n}")
    a = (1 - conf) / 2
    low = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    high = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(low), float(high)


def paired_sign_test(a_right, b_right):
    """Exact McNemar test for two classifiers counted on the same windows.

    a_right and b_right say, per window, whether each got it right. Only
    the windows where they differ carry information: n_a where only A is
    right, n_b where only B is. Under "equally good" each of those is a
    fair coin, so the two-sided p value is twice the binomial tail of the
    smaller count, capped at 1. Returns (n_a, n_b, p).
    """
    a_right = np.asarray(a_right, dtype=bool)
    b_right = np.asarray(b_right, dtype=bool)
    if a_right.shape != b_right.shape:
        raise ValueError("a_right and b_right must be the same length")
    n_a = int(np.count_nonzero(a_right & ~b_right))
    n_b = int(np.count_nonzero(b_right & ~a_right))
    if n_a + n_b == 0:
        return n_a, n_b, 1.0
    p = min(1.0, 2 * binom.cdf(min(n_a, n_b), n_a + n_b, 0.5))
    return n_a, n_b, float(p)
