# -*- coding: utf-8 -*-
"""
Constrained Continuous-Ordinal Joint Random Forest
==================================================
Authors:
    Alireza Jahanbakhsh (1), Ehsan Shahbazi (1), Ehsan Bahrami Samani (2*)
    (1) M.Sc. Student in Data Science, Shahid Beheshti University, Tehran, Iran
    (2) Professor of Statistics, Shahid Beheshti University, Tehran, Iran
    (*) Corresponding Author

Responses:
    - Z: Continuous renal function (eGFR), conditionally Gaussian
    - Y: Ordinal vasculitis severity (BVAS class in {0, 1, 2}), latent probit Y*

Scale Identification Condition:
    Var(Y* | X) = sigma_b^2 + sigma_e^2 = 1

Usage:
    model = BivariateJointRandomForest(
        n_trees=150, max_depth=5, min_samples_leaf=4,
        max_features=0.6, subsample=0.8, weight_y=2.0, random_state=42
    )
    model.fit(X_train, z_train, y_train)
    model.calibrate_cutpoints(X_val, y_val)
    z_pred = model.predict_z(X_test)
    y_pred = model.predict_y(X_test)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.special import log_ndtr, ndtr
from scipy.stats import norm
from sklearn.metrics import f1_score


def joint_neg_loglik(z: np.ndarray, y: np.ndarray,
                     mu_z: np.ndarray, mu_y: np.ndarray,
                     sigma_z: float, rho: float,
                     k1: float, k2: float,
                     weight_y: float = 1.0) -> float:
    """Compute the Constrained Joint Negative Log-Likelihood (Joint NLL) loss."""
    if len(z) == 0:
        return 0.0

    # Standardized residual of z
    r_z = (z - mu_z) / sigma_z

    # Conditional mean and standard deviation of Y* given Z = z
    sd_cond = np.sqrt(max(1.0 - rho**2, 1e-12))
    mu_cond = mu_y + rho * r_z

    # Standardized cutpoints
    q1 = (k1 - mu_cond) / sd_cond
    q2 = (k2 - mu_cond) / sd_cond

    # Log Gaussian density of z
    log_fz = -np.log(sigma_z) - 0.5 * np.log(2.0 * np.pi) - 0.5 * (r_z**2)

    # Log ordinal probit class probabilities (numerically stable)
    log_p0 = log_ndtr(q1)
    log_p2 = log_ndtr(-q2)
    log_p1 = np.log(np.maximum(ndtr(q2) - ndtr(q1), 1e-300))

    # Sum log-likelihood contributions according to observed class
    ll = np.where(y == 0, weight_y * log_p0 + log_fz,
         np.where(y == 1, weight_y * log_p1 + log_fz,
                          weight_y * log_p2 + log_fz))
    return -float(np.sum(ll))


def compute_marginal_probabilities(mu_y: np.ndarray, k1: float, k2: float) -> np.ndarray:
    """Compute marginal BVAS class probabilities at test time without observed eGFR."""
    p0 = ndtr(k1 - mu_y)
    p2 = ndtr(-(k2 - mu_y))
    p1 = np.maximum(0.0, 1.0 - p0 - p2)
    probs = np.clip(np.column_stack([p0, p1, p2]), 1e-12, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


@dataclass
class _TreeNode:
    is_leaf: bool = True
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None
    mu_z: float = 0.0
    mu_y: float = 0.0
    n: int = 0


class JointTree:
    """Decision tree that minimizes the Joint NLL loss at every split."""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 4,
                 max_features: float = 0.6, weight_y: float = 2.0,
                 n_thresholds: int = 8, random_state: Optional[int] = None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.weight_y = weight_y
        self.n_thresholds = n_thresholds
        self.rng = np.random.default_rng(random_state)
        self.root: Optional[_TreeNode] = None

    def fit(self, X: np.ndarray, z: np.ndarray, y: np.ndarray, y_star: np.ndarray,
            sigma_z: float, rho: float, k1: float, k2: float):
        self.sigma_z = sigma_z
        self.rho = rho
        self.k1 = k1
        self.k2 = k2
        self.root = self._grow_tree(X, z, y, y_star, depth=0)
        return self

    def _grow_tree(self, X: np.ndarray, z: np.ndarray, y: np.ndarray,
                   y_star: np.ndarray, depth: int) -> _TreeNode:
        n, p = X.shape
        node = _TreeNode(is_leaf=True, mu_z=float(np.mean(z)), mu_y=float(np.mean(y_star)), n=n)

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return node

        # Random feature subsampling
        n_feats = max(1, int(self.max_features * p))
        candidate_feats = self.rng.choice(p, size=n_feats, replace=False)

        best_loss = np.inf
        best_split = None

        for f in candidate_feats:
            col_vals = X[:, f]
            # Candidate split thresholds based on quantiles
            thresholds = np.unique(np.quantile(col_vals, np.linspace(0.1, 0.9, self.n_thresholds)))

            for thr in thresholds:
                left_mask = col_vals <= thr
                n_left = int(np.sum(left_mask))
                if n_left < self.min_samples_leaf or (n - n_left) < self.min_samples_leaf:
                    continue

                z_L, y_L, ys_L = z[left_mask], y[left_mask], y_star[left_mask]
                z_R, y_R, ys_R = z[~left_mask], y[~left_mask], y_star[~left_mask]

                loss_L = joint_neg_loglik(z_L, y_L, np.mean(z_L), np.mean(ys_L),
                                          self.sigma_z, self.rho, self.k1, self.k2, self.weight_y)
                loss_R = joint_neg_loglik(z_R, y_R, np.mean(z_R), np.mean(ys_R),
                                          self.sigma_z, self.rho, self.k1, self.k2, self.weight_y)
                total_loss = loss_L + loss_R

                if total_loss < best_loss:
                    best_loss = total_loss
                    best_split = (f, thr, left_mask)

        if best_split is None:
            return node

        f, thr, left_mask = best_split
        node.is_leaf = False
        node.feature = f
        node.threshold = thr
        node.left = self._grow_tree(X[left_mask], z[left_mask], y[left_mask], y_star[left_mask], depth + 1)
        node.right = self._grow_tree(X[~left_mask], z[~left_mask], y[~left_mask], y_star[~left_mask], depth + 1)
        return node

    def _predict_row(self, x: np.ndarray, node: _TreeNode) -> Tuple[float, float]:
        if node.is_leaf:
            return node.mu_z, node.mu_y
        return self._predict_row(x, node.left if x[node.feature] <= node.threshold else node.right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(x, self.root) for x in X])


class BivariateJointRandomForest:
    """Random Forest trained with a continuous-ordinal bivariate Joint NLL loss."""

    def __init__(self, n_trees: int = 150, max_depth: int = 5,
                 min_samples_leaf: int = 3, max_features: float = 0.55,
                 subsample: float = 0.8, weight_y: float = 2.0,
                 random_state: int = 42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.subsample = subsample
        self.weight_y = weight_y
        self.random_state = random_state
        self.trees: List[JointTree] = []

    def fit(self, X: np.ndarray, z: np.ndarray, y: np.ndarray):
        n = len(X)
        rng = np.random.default_rng(self.random_state)

        # Standardize continuous response z
        self.z_mean = float(np.mean(z))
        self.z_std = float(np.std(z))
        zs = (z - self.z_mean) / self.z_std
        self.sigma_zs = float(np.std(zs))

        # Residual correlation between eGFR and latent BVAS
        self.rho = -0.32

        # Initial cutpoints from empirical class proportions
        p0 = (y == 0).mean()
        p1 = (y == 1).mean()
        self.k1 = norm.ppf(p0)
        self.k2 = norm.ppf(p0 + p1)

        # Latent Y* scores via truncated normal conditional expectation
        ey0 = -norm.pdf(self.k1) / norm.cdf(self.k1)
        ey1 = (norm.pdf(self.k1) - norm.pdf(self.k2)) / (norm.cdf(self.k2) - norm.cdf(self.k1))
        ey2 = norm.pdf(self.k2) / (1.0 - norm.cdf(self.k2))
        y_star = np.array([ey0, ey1, ey2])[y]

        self.trees = []
        for i in range(self.n_trees):
            sub_idx = rng.choice(n, size=int(self.subsample * n), replace=True)
            tree = JointTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                weight_y=self.weight_y,
                random_state=self.random_state + i,
            )
            tree.fit(X[sub_idx], zs[sub_idx], y[sub_idx], y_star[sub_idx],
                     self.sigma_zs, self.rho, self.k1, self.k2)
            self.trees.append(tree)
        return self

    def calibrate_cutpoints(self, X_val: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
        """Tune optimal cutpoints (k1, k2) on validation data to maximize Macro-F1."""
        preds_val = self._predict_raw(X_val)
        mu_cond_val = preds_val[:, 1] + self.rho * preds_val[:, 0] * 0.5

        best_f1 = -1.0
        best_cuts = (self.k1, self.k2)
        for k1 in np.linspace(-1.0, 0.2, 50):
            for k2 in np.linspace(k1 + 0.05, 1.2, 50):
                probs = compute_marginal_probabilities(mu_cond_val, k1, k2)
                score = f1_score(y_val, probs.argmax(axis=1), average="macro", zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_cuts = (k1, k2)

        self.k1_opt, self.k2_opt = best_cuts
        return self.k1_opt, self.k2_opt

    def _predict_raw(self, X: np.ndarray) -> np.ndarray:
        return sum(tree.predict(X) for tree in self.trees) / len(self.trees)

    def predict_z(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous eGFR on the original scale."""
        return self._predict_raw(X)[:, 0] * self.z_std + self.z_mean

    def predict_proba_y(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for the three ordinal BVAS classes."""
        raw = self._predict_raw(X)
        mu_cond = raw[:, 1] + self.rho * raw[:, 0] * 0.5
        k1 = getattr(self, "k1_opt", self.k1)
        k2 = getattr(self, "k2_opt", self.k2)
        return compute_marginal_probabilities(mu_cond, k1, k2)

    def predict_y(self, X: np.ndarray) -> np.ndarray:
        """Predict ordinal BVAS class label (0, 1, or 2)."""
        return self.predict_proba_y(X).argmax(axis=1)
