import numpy as np
import pytest

from mmpresence.classify import (
    confusion_matrix,
    fit_kernel_softmax,
    fit_softmax,
    paired_sign_test,
    rate_interval,
)


def blobs(rng, n=200):
    # three classes around corners of a triangle, one useless feature on
    # a scale 1000x larger
    centres = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    y = rng.integers(0, 3, n)
    x = centres[y] + rng.normal(size=(n, 2))
    junk = rng.normal(scale=1000.0, size=(n, 1))
    return np.hstack([x, junk]), y


def test_separates_three_blobs_on_new_draws():
    rng = np.random.default_rng(0)
    model = fit_softmax(*blobs(rng))
    x, y = blobs(rng, 2000)
    # Bayes error for unit blobs 4 apart is about 3 %
    assert (model.predict(x) == y).mean() > 0.94


def test_probabilities_sum_to_one_and_follow_scores():
    rng = np.random.default_rng(1)
    model = fit_softmax(*blobs(rng))
    x, _ = blobs(rng, 50)
    p = model.predict_proba(x)
    assert p.sum(axis=1) == pytest.approx(np.ones(50))
    assert np.array_equal(p.argmax(axis=1), model.predict(x))


def test_balanced_classes_with_no_signal_give_flat_probabilities():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 2))
    y = np.arange(3000) % 3
    p = fit_softmax(x, y).predict_proba(rng.normal(size=(100, 2)))
    assert p == pytest.approx(np.full((100, 3), 1 / 3), abs=0.06)


def test_junk_feature_on_a_large_scale_gets_a_small_weight():
    # standardising puts all features on one scale, so the penalty can
    # pull the useless one down to the same small size as noise
    rng = np.random.default_rng(3)
    model = fit_softmax(*blobs(rng, 2000))
    w = np.abs(model.weights[:-1])
    assert w[2].max() < 0.1 * w[:2].max()


def test_constant_feature_does_not_break_the_fit():
    rng = np.random.default_rng(4)
    x, y = blobs(rng)
    x[:, 2] = 7.0
    model = fit_softmax(x, y)
    assert np.isfinite(model.weights).all()
    assert (model.predict(x) == y).mean() > 0.9


def test_non_finite_features_are_rejected():
    x = np.array([[0.0], [np.nan]])
    with pytest.raises(ValueError):
        fit_softmax(x, np.array([0, 1]))


def test_fit_lands_where_the_stated_objective_is_flat():
    # the docstring's objective, rebuilt here: mean cross-entropy plus l2
    # times the squared weights without the bias
    rng = np.random.default_rng(5)
    x, y = blobs(rng, 40)
    z = np.hstack([(x - x.mean(0)) / x.std(0), np.ones((40, 1))])
    onehot = np.eye(3)[y]
    mask = np.ones((4, 3))
    mask[-1] = 0
    l2 = 0.05

    def grad(w):
        s = z @ w.reshape(4, 3)
        p = np.exp(s) / np.exp(s).sum(1, keepdims=True)
        return (z.T @ (p - onehot) / 40 + 2 * l2 * w.reshape(4, 3) * mask).ravel()

    w_fit = fit_softmax(x, y, l2=l2).weights.ravel()
    assert np.abs(grad(w_fit)).max() < 1e-4


def disc_and_ring(rng, n):
    # class 1 surrounds class 0, so no flat border splits them
    y = rng.integers(0, 2, n)
    r = np.where(y == 0, rng.uniform(0, 1, n), rng.uniform(1.5, 2.5, n))
    angle = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([r * np.cos(angle), 100 * r * np.sin(angle)]), y


def test_kernel_softmax_splits_a_ring_the_linear_one_cannot():
    rng = np.random.default_rng(6)
    x, y = disc_and_ring(rng, 300)
    x_new, y_new = disc_and_ring(rng, 1000)
    assert (fit_softmax(x, y).predict(x_new) == y_new).mean() < 0.7
    assert (fit_kernel_softmax(x, y).predict(x_new) == y_new).mean() > 0.98


def test_kernel_softmax_lands_where_its_objective_is_flat():
    # for f = K a + b the gradient in f's own space is
    # (p - onehot) / n + 2 l2 a, and the bias takes the column sums of p
    rng = np.random.default_rng(7)
    x, y = blobs(rng, 60)
    l2 = 0.01
    model = fit_kernel_softmax(x, y, l2=l2, width=0.5)
    s = model.scores(x)
    p = np.exp(s) / np.exp(s).sum(1, keepdims=True)
    miss = (p - np.eye(3)[y]) / 60
    assert np.abs(miss + 2 * l2 * model.coef).max() < 1e-4
    assert np.abs(miss.sum(0)).max() < 1e-4


def test_kernel_softmax_far_from_every_window_falls_back_to_the_bias():
    rng = np.random.default_rng(8)
    model = fit_kernel_softmax(*blobs(rng))
    assert model.scores([[1e3, 1e3, 0.0]])[0] == pytest.approx(model.bias)


def test_confusion_matrix_counts_true_rows_against_predicted_columns():
    m = confusion_matrix([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 0, 2], 3)
    assert m.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 2]]


def test_rate_interval_with_no_events_has_the_closed_form_upper_end():
    low, high = rate_interval(0, 100)
    assert low == 0.0
    assert high == pytest.approx(1 - 0.025 ** (1 / 100))


def test_rate_interval_is_mirrored_for_k_and_n_minus_k():
    low, high = rate_interval(3, 50)
    low2, high2 = rate_interval(47, 50)
    assert (low, high) == pytest.approx((1 - high2, 1 - low2))


def test_rate_interval_covers_at_least_the_stated_share():
    # exact coverage over every k for a true rate of 2 % in 300 trials
    from scipy.stats import binom

    n, p = 300, 0.02
    covered = sum(
        binom.pmf(k, n, p)
        for k in range(n + 1)
        if rate_interval(k, n)[0] <= p <= rate_interval(k, n)[1]
    )
    assert covered >= 0.95


def test_rate_interval_rejects_k_outside_0_to_n():
    with pytest.raises(ValueError):
        rate_interval(5, 4)


def test_paired_sign_test_counts_only_the_windows_where_they_differ():
    a = [True, True, True, False, False, True]
    b = [True, False, False, True, False, True]
    n_a, n_b, _ = paired_sign_test(a, b)
    assert (n_a, n_b) == (2, 1)


def test_paired_sign_test_matches_the_hand_binomial_tail():
    # 1 window against 9: 2 * (1 + 10) / 2**10
    a = [True] + [False] * 9 + [True] * 50
    b = [False] + [True] * 9 + [True] * 50
    n_a, n_b, p = paired_sign_test(a, b)
    assert (n_a, n_b) == (1, 9)
    assert p == pytest.approx(22 / 1024)


def test_paired_sign_test_is_1_for_a_tie_and_for_no_disagreement():
    assert paired_sign_test([True, False], [False, True])[2] == 1.0
    assert paired_sign_test([True, False], [True, False]) == (0, 0, 1.0)


def test_paired_sign_test_rejects_different_lengths():
    with pytest.raises(ValueError):
        paired_sign_test([True, False], [True])
