"""Dense spectral SoftAbs metric and its Fréchet derivative.

The input is the Hessian of the potential energy (negative log density).
No numerical differentiation, diagonal jitter, or eigenvector derivatives
are needed. Near zero and near repeated eigenvalues use stable expansions.
"""

from dataclasses import dataclass

import numpy as np


def _alpha(alpha):
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0 or alpha < 1 / np.finfo(float).max:
        raise ValueError("alpha must be positive, finite, with a finite reciprocal")
    return alpha


def _symmetric(value):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Expected a square Hessian or directional derivative")
    if not np.isfinite(a).all() or not np.allclose(a, a.T, rtol=1e-9, atol=1e-12):
        raise ValueError("Expected a finite symmetric matrix")
    return 0.5 * a + 0.5 * a.T


def _spectral_values(magnitude, alpha):
    with np.errstate(over="ignore"):
        t = alpha * magnitude
    result = magnitude.copy()
    small = t < 1e-3
    middle = (t >= 1e-3) & (t < 20)
    x = t[small] ** 2
    result[small] = (1 + x * (1 / 3 + x * (-1 / 45 + x / 945))) / alpha
    result[middle] = magnitude[middle] / np.tanh(t[middle])
    return result


def _slope(magnitude, alpha):
    with np.errstate(over="ignore"):
        t = alpha * magnitude
    result = np.ones_like(t)
    small = t < 1e-2
    middle = (t >= 1e-2) & (t < 20)
    x = t[small]
    result[small] = x * (2 / 3 + x**2 * (-4 / 45 + x**2 * (6 / 945 - x**2 * 8 / 4725)))
    x = t[middle]
    result[middle] = 1 / np.tanh(x) - x / np.sinh(x) ** 2
    return result


def _loewner(eigenvalues, values, alpha):
    # SoftAbs is even. First divide differences in nonnegative magnitudes,
    # then multiply by (|a|-|b|)/(a-b). This handles opposite-sign equal
    # magnitudes without subtracting nearly equal spectral values twice.
    a, b = np.abs(eigenvalues)[:, None], np.abs(eigenvalues)[None, :]
    da = a - b
    scale = np.maximum(np.maximum(a, b), 1 / alpha)
    near = np.abs(da) / scale <= np.cbrt(np.finfo(float).eps)
    divided = np.empty_like(da)
    np.divide(values[:, None] - values[None, :], da, out=divided, where=~near)
    midpoint = 0.5 * a + 0.5 * b
    divided[near] = _slope(midpoint[near], alpha)
    # For very small magnitudes use the divided Taylor polynomial, even
    # when the difference is large relative to magnitude. Avoid cancellation
    # between nearly identical values of order 1/alpha.
    with np.errstate(over="ignore"):
        ta, tb = alpha * a, alpha * b
    small = np.maximum(ta, tb) < 1e-2
    x, y = np.broadcast_arrays(ta, tb)
    x, y = x[small], y[small]
    xx, yy = x * x, y * y
    divided[small] = (x + y) * (1 / 3 - (xx + yy) / 45 + (xx * xx + xx * yy + yy * yy) / 945)
    signs = np.sign(eigenvalues)
    # Same-sign entries use +/-1 (including diagonal limits). For opposite
    # signs use a scaled ratio so lambda_i - lambda_j cannot overflow.
    same = signs[:, None] == signs[None, :]
    ratio = np.broadcast_to(signs[:, None], da.shape).copy()
    m = np.maximum(a, b)
    z = np.where(m > 0, m, 1)
    diff = eigenvalues[:, None] / z - eigenvalues[None, :] / z
    np.divide(da / z, diff, out=ratio, where=~same)
    return divided * ratio


@dataclass(frozen=True, eq=False)
class SoftAbsMetric:
    """Positive-definite spectral metric G = Q diag(lambda*coth(alpha*lambda)) Q.T.

    Construct with :meth:`from_hessian`. Eigenvalues/eigenvectors are of the
    **potential** Hessian. Arrays are read-only snapshots, independent of the
    model or position. The metric is dense; eigendecomposition costs O(D^3).
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    metric_eigenvalues: np.ndarray
    alpha: float

    @classmethod
    def from_hessian(cls, hessian, *, alpha=1.0):
        """Build from the Hessian of the negative log density."""
        alpha = _alpha(alpha)
        eigenvalues, eigenvectors = np.linalg.eigh(_symmetric(hessian))
        values = _spectral_values(np.abs(eigenvalues), alpha)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("SoftAbs metric eigenvalues are not representable")
        for a in (eigenvalues, eigenvectors, values):
            a.setflags(write=False)
        return cls(eigenvalues, eigenvectors, values, alpha)

    @property
    def matrix(self):
        return (self.eigenvectors * self.metric_eigenvalues) @ self.eigenvectors.T

    @property
    def logdet(self):
        return float(np.log(self.metric_eigenvalues).sum())

    def solve(self, value):
        """Compute G^-1 value for a vector (D,) or column matrix (D,K)."""
        value = np.asarray(value, dtype=np.float64)
        if value.ndim not in (1, 2) or value.shape[0] != self.eigenvalues.size:
            raise ValueError("Wrong metric solve shape")
        coordinates = self.eigenvectors.T @ value
        scale = self.metric_eigenvalues if value.ndim == 1 else self.metric_eigenvalues[:, None]
        return self.eigenvectors @ (coordinates / scale)

    def sample_momentum(self, rng):
        """Draw N(0,G) using the caller's numpy.random.Generator."""
        return self.eigenvectors @ (
            np.sqrt(self.metric_eigenvalues) * rng.standard_normal(self.eigenvalues.size)
        )

    @property
    def divided_differences(self):
        """Loewner matrix of the spectral transform, including repeated eigenvalues."""
        return _loewner(self.eigenvalues, self.metric_eigenvalues, self.alpha)

    def directional(self, hessian_direction):
        """Fréchet derivative DG[E] for a symmetric potential-Hessian direction E."""
        direction = _symmetric(hessian_direction)
        if direction.shape != self.eigenvectors.shape:
            raise ValueError("Wrong Hessian direction shape")
        q = self.eigenvectors
        result = q @ (self.divided_differences * (q.T @ direction @ q)) @ q.T
        return 0.5 * result + 0.5 * result.T
