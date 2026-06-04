import numpy as np
from dataclasses import dataclass


@dataclass
class PronyResult:
    weights: np.ndarray
    lambdas: np.ndarray
    coeffs: np.ndarray
    reconstruction: np.ndarray
    residual: np.ndarray
    energy_ratio: float
    frequencies_hz: np.ndarray
    decay_rates: np.ndarray


def hankel_history(x: np.ndarray, order: int) -> np.ndarray:
    """
    Builds F such that each row is:
        [x_n, x_{n+1}, ..., x_{n+order-1}]
    """
    x = np.asarray(x)
    n_rows = len(x) - order + 1
    if n_rows <= 0:
        raise ValueError("order must be smaller than chunk length")

    return np.stack([x[i:i + order] for i in range(n_rows)], axis=0)


def fit_prony_chunk(
    x: np.ndarray,
    sample_rate: float = 44100.0,
    order: int = 40,
    n_modes: int | None = None,
    root_radius_max: float = 1.05,
) -> PronyResult:
    """
    Fits

        x_n ≈ sum_j c_j lambda_j^n

    using an approximate linear recurrence

        sum_k w_k x_{n+k} ≈ 0.
    """

    x = np.asarray(x, dtype=float)
    x_fit = x.copy()

    # 1. Build history matrix
    F = hankel_history(x_fit, order)

    # 2. Find approximate null vector of F
    #    This is more stable than explicitly forming F.T @ F.
    M = F.T @ F
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    index_sort = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[index_sort]
    eigenvectors = eigenvectors[:, index_sort]
    w = eigenvectors[:, 0]

    # 3. Polynomial equation:
    #
    #    sum_k w_k lambda^k = 0
    #
    # np.roots expects highest power first, hence w[::-1].
    lambdas = np.roots(w[::-1])


    # Optional: keep only strongest / most relevant modes later
    n = np.arange(len(x_fit))

    # 5. Build Vandermonde-like matrix
    V = lambdas[None, :] ** n[:, None]

    # 6. Fit coefficients
    coeffs, *_ = np.linalg.lstsq(V, x_fit, rcond=None)

    # 7. If desired, keep only the largest modes
    if n_modes is not None and n_modes < len(coeffs):
        strength = np.abs(coeffs)
        idx = np.argsort(strength)[-n_modes:]
        idx = np.sort(idx)

        lambdas = lambdas[idx]
        coeffs = coeffs[idx]
        V = lambdas[None, :] ** n[:, None]

        coeffs, *_ = np.linalg.lstsq(V, x_fit, rcond=None)

    reconstruction = np.real(V @ coeffs)
    residual = x_fit - reconstruction

    energy_ratio = 1.0 - np.sum(residual**2) / np.sum(x_fit**2)

    # 8. Interpret roots
    frequencies_hz = np.angle(lambdas) * sample_rate / (2 * np.pi)
    decay_rates = np.log(np.abs(lambdas)) * sample_rate

    return PronyResult(
        weights=w,
        lambdas=lambdas,
        coeffs=coeffs,
        reconstruction=reconstruction,
        residual=residual,
        energy_ratio=energy_ratio,
        frequencies_hz=frequencies_hz,
        decay_rates=decay_rates,
    )