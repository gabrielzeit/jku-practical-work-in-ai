"""NACA 4-digit and CST airfoil geometry generators in Selig surface format."""

from __future__ import annotations

from math import comb

import numpy as np


def _cosine_x_pair(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cosine-spaced x arrays for upper (TE->LE) and lower (after LE->TE) surfaces."""
    if n_points < 20:
        raise ValueError("n_points must be >= 20")
    n_upper = n_points // 2 + 1
    n_lower = n_points - n_upper
    beta_u = np.linspace(0.0, np.pi, n_upper)
    x_u = 0.5 * (1.0 - np.cos(beta_u))[::-1]  # 1 -> 0
    beta_l = np.linspace(0.0, np.pi, n_lower + 1)[1:]
    x_l = 0.5 * (1.0 - np.cos(beta_l))  # >0 -> 1
    return x_u, x_l


def generate_naca4(m: float, p: float, t: float, n_points: int = 160) -> np.ndarray:
    """Generate a NACA 4-digit airfoil in Selig order (TE -> upper -> LE -> lower -> TE)."""
    x_u, x_l = _cosine_x_pair(n_points)

    def thickness(x: np.ndarray) -> np.ndarray:
        return (
            5.0
            * t
            * (
                0.2969 * np.sqrt(np.clip(x, 0.0, 1.0))
                - 0.1260 * x
                - 0.3516 * x**2
                + 0.2843 * x**3
                - 0.1015 * x**4
            )
        )

    def camber_and_slope(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if m == 0.0 or p <= 0.0 or p >= 1.0:
            return np.zeros_like(x), np.zeros_like(x)
        yc = np.where(
            x < p,
            (m / p**2) * (2.0 * p * x - x**2),
            (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
        dyc = np.where(
            x < p,
            (2.0 * m / p**2) * (p - x),
            (2.0 * m / (1.0 - p) ** 2) * (p - x),
        )
        return yc, dyc

    yc_u, dyc_u = camber_and_slope(x_u)
    yt_u = thickness(x_u)
    th_u = np.arctan(dyc_u)
    xu = x_u - yt_u * np.sin(th_u)
    yu = yc_u + yt_u * np.cos(th_u)

    yc_l, dyc_l = camber_and_slope(x_l)
    yt_l = thickness(x_l)
    th_l = np.arctan(dyc_l)
    xl = x_l + yt_l * np.sin(th_l)
    yl = yc_l - yt_l * np.cos(th_l)

    coords = np.column_stack([np.concatenate([xu, xl]), np.concatenate([yu, yl])])
    coords[:, 0] = np.clip(coords[:, 0], 0.0, 1.0)
    return coords.astype(np.float32)


def generate_cst(
    weights_upper: np.ndarray,
    weights_lower: np.ndarray,
    n_points: int = 160,
    te_thickness: float = 0.002,
) -> np.ndarray:
    """Generate a CST-parameterized airfoil in Selig surface point format."""
    x_u, x_l = _cosine_x_pair(n_points)

    def eval_surface(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        c = np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - x)
        k = len(weights) - 1
        s = np.zeros_like(x)
        for i, w in enumerate(weights):
            s += w * comb(k, i) * (x**i) * ((1.0 - x) ** (k - i))
        return c * s

    yu = eval_surface(x_u, weights_upper) + 0.5 * te_thickness * x_u
    yl = -eval_surface(x_l, weights_lower) - 0.5 * te_thickness * x_l

    coords = np.column_stack([np.concatenate([x_u, x_l]), np.concatenate([yu, yl])])
    return coords.astype(np.float32)


def sample_airfoil_geometries(
    n_airfoils: int,
    seed: int = 42,
    n_points: int = 160,
    family: str = "mixed",
) -> list[tuple[str, np.ndarray]]:
    """Deterministically sample a diverse set of NACA4 and CST airfoils."""
    rng = np.random.default_rng(seed)
    geometries: list[tuple[str, np.ndarray]] = []

    for idx in range(n_airfoils):
        use_naca = family == "naca" or (family == "mixed" and idx % 2 == 0)
        if use_naca:
            if idx == 0:
                m, p, t = 0.0, 0.0, 0.12  # Always include NACA 0012 anchor
                aid = "naca0012_0000"
            else:
                m = float(rng.uniform(0.0, 0.05))
                p = float(rng.uniform(0.25, 0.55))
                t = float(rng.uniform(0.08, 0.18))
                aid = f"naca_{idx:04d}"
            coords = generate_naca4(m=m, p=p, t=t, n_points=n_points)
        else:
            wu = rng.uniform(0.12, 0.30, size=4)
            wl = rng.uniform(0.08, 0.22, size=4)
            aid = f"cst_{idx:04d}"
            coords = generate_cst(wu, wl, n_points=n_points)
        geometries.append((aid, coords))

    return geometries
