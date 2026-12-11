"""
Extension 3: a feed-forward neural network (multilayer perceptron) written from
scratch in numpy (AIMA 4e, Ch. 21: 21.1 networks, 21.4 backpropagation /
SGD, 21.5 generalization: weight decay, dropout, early stopping).

Architecture:  x -> [Linear -> ReLU -> Dropout] x L -> Linear -> sigmoid -> P(at_risk)

Training objective (class-weighted binary cross-entropy + L2 weight decay):

    L(theta) = - (1 / sum_i w_i) * sum_i w_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ]
               + (lambda / 2) * sum_l ||W_l||_F^2

with w_i = n / (2 n_{y_i}) so both classes contribute equally (the data is ~2:1).
Gradients are computed by backpropagation and applied with Adam on mini-batches.
Early stopping restores the weights with the lowest loss on a held-out slice of
the *training* fold. Inputs are min-max scaled with statistics from the
training fold only. Several networks with different seeds can be averaged
(n_ensemble) to reduce the variance that 395 training rows cause.
"""

import numpy as np

from .common import SEED, ProbaModel


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # numerically stable logistic


class _Net:
    """One MLP: parameters, forward pass, backpropagation and Adam state."""

    def __init__(self, sizes, rng):
        # He initialisation for ReLU layers.
        self.W = [rng.normal(0.0, np.sqrt(2.0 / m), size=(m, n)) for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(n) for n in sizes[1:]]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X, dropout=0.0, rng=None):
        """Return P(y=1) and the cache needed for backprop."""
        a, cache = X, []
        for l in range(len(self.W) - 1):
            z = a @ self.W[l] + self.b[l]
            h = np.maximum(z, 0.0)
            if dropout > 0.0:
                # Inverted dropout: scale at train time so inference needs no change.
                mask = (rng.random(h.shape) >= dropout) / (1.0 - dropout)
            else:
                mask = np.ones_like(h)
            cache.append((a, z, mask))
            a = h * mask
        z_out = a @ self.W[-1] + self.b[-1]
        cache.append((a, z_out, None))
        return _sigmoid(z_out[:, 0]), cache

    def loss(self, p, y, w, l2):
        eps = 1e-12
        bce = -np.sum(w * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))) / np.sum(w)
        return bce + 0.5 * l2 * sum(np.sum(W ** 2) for W in self.W)

    def backward(self, p, y, w, cache, l2):
        """Gradients of loss() w.r.t. every W and b."""
        # dL/dz_out for sigmoid + cross-entropy is w_i (p_i - y_i) / sum(w).
        delta = (w * (p - y) / np.sum(w))[:, None]
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for l in range(len(self.W) - 1, -1, -1):
            a_prev = cache[l][0]
            gW[l] = a_prev.T @ delta + l2 * self.W[l]
            gb[l] = delta.sum(axis=0)
            if l > 0:
                _, z_prev, mask_prev = cache[l - 1]
                delta = (delta @ self.W[l].T) * (z_prev > 0) * mask_prev
        return gW, gb

    def adam_step(self, gW, gb, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for params, grads, ms, vs in ((self.W, gW, self.mW, self.vW), (self.b, gb, self.mb, self.vb)):
            for i in range(len(params)):
                ms[i] = beta1 * ms[i] + (1 - beta1) * grads[i]
                vs[i] = beta2 * vs[i] + (1 - beta2) * grads[i] ** 2
                m_hat = ms[i] / (1 - beta1 ** self.t)
                v_hat = vs[i] / (1 - beta2 ** self.t)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def get_params(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def set_params(self, params):
        self.W, self.b = [w.copy() for w in params[0]], [b.copy() for b in params[1]]


class MLPClassifier(ProbaModel):
    """
    From-scratch MLP binary classifier.

    hidden: tuple of hidden-layer widths; dropout: drop probability for hidden
    units; l2: weight-decay strength lambda; lr: Adam step size; patience:
    epochs without validation improvement before stopping; val_fraction:
    share of the training data held out for early stopping; n_ensemble:
    number of independently initialised networks whose outputs are averaged.
    """

    name = "MLP (scratch)"

    def __init__(self, hidden=(32, 16), dropout=0.5, l2=1e-2, lr=3e-3, batch_size=32,
                 max_epochs=400, patience=40, val_fraction=0.2, n_ensemble=5,
                 class_weight="balanced", random_state=SEED):
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.l2 = l2
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.n_ensemble = n_ensemble
        self.class_weight = class_weight
        self.random_state = random_state

    # ----- helpers -----
    def _scale(self, X):
        return np.clip((X - self.min_) / self.range_, -1.0, 2.0)

    def _weights(self, y):
        if self.class_weight != "balanced":
            return np.ones(len(y))
        counts = np.bincount(y, minlength=2).astype(float)
        return (len(y) / (2.0 * np.maximum(counts, 1)))[y]

    def _stratified_holdout(self, y, rng):
        val = []
        for c in (0, 1):
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            val.extend(idx[: max(1, int(round(self.val_fraction * len(idx))))])
        val = np.array(sorted(val))
        return np.setdiff1d(np.arange(len(y)), val), val

    def _train_one(self, X, y, rng):
        net = _Net((X.shape[1],) + self.hidden + (1,), rng)
        tr, va = self._stratified_holdout(y, rng)
        w = self._weights(y)
        best_loss, best_params, best_epoch, wait = np.inf, net.get_params(), 0, 0
        history = []
        for epoch in range(self.max_epochs):
            order = rng.permutation(tr)
            for start in range(0, len(order), self.batch_size):
                b = order[start:start + self.batch_size]
                p, cache = net.forward(X[b], self.dropout, rng)
                gW, gb = net.backward(p, y[b], w[b], cache, self.l2)
                net.adam_step(gW, gb, self.lr)
            p_va, _ = net.forward(X[va])
            val_loss = net.loss(p_va, y[va], w[va], 0.0)
            p_tr, _ = net.forward(X[tr])
            history.append((net.loss(p_tr, y[tr], w[tr], 0.0), val_loss))
            if val_loss < best_loss - 1e-5:
                best_loss, best_params, best_epoch, wait = val_loss, net.get_params(), epoch, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.set_params(best_params)
        return net, best_epoch, history

    # ----- public API -----
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int).ravel()
        self.min_ = X.min(axis=0)
        rng_ = X.max(axis=0) - self.min_
        self.range_ = np.where(rng_ > 0, rng_, 1.0)
        Xs = self._scale(X)
        rng = np.random.default_rng(self.random_state)
        self.nets_, self.best_epochs_, self.histories_ = [], [], []
        for _ in range(self.n_ensemble):
            net, best_epoch, hist = self._train_one(Xs, y, rng)
            self.nets_.append(net)
            self.best_epochs_.append(best_epoch)
            self.histories_.append(hist)
        return self

    def predict_proba(self, X):
        Xs = self._scale(np.asarray(X, dtype=float))
        p1 = np.mean([net.forward(Xs)[0] for net in self.nets_], axis=0)
        return np.column_stack([1.0 - p1, p1])
