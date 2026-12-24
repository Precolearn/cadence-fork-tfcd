"""Minimal A2 operators vendored from platonic-manifolds 0.17.0.

Apache-2.0. See tfcd/NOTICE.apache.
Source: zero_nn/nematic_lohe.py, zero_nn/burg_resolvent.py, zero_nn/procrustes.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def row_l2_normalize(z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    norms = np.linalg.norm(z, axis=-1, keepdims=True)
    return z / np.maximum(norms, eps)


def tangent_project(z: np.ndarray, g: np.ndarray) -> np.ndarray:
    return g - np.sum(g * z, axis=-1, keepdims=True) * z


@dataclass(frozen=True)
class FrozenBurgBath:
    z_anc: np.ndarray
    c_inv: np.ndarray
    m_anc: np.ndarray
    alpha: float
    eps: float
    gamma_mean: float


def solve_burg_logdet_lohe(
    coupling: np.ndarray,
    dim: int,
    *,
    alpha: float = 3.0,
    eps_scale: float = 0.2,
    gamma_mean: float = 0.5,
    steps: int = 40,
    dt: float = 0.20,
    tol: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, FrozenBurgBath]:
    coupling = np.asarray(coupling, dtype=np.float64)
    n_tr = coupling.shape[0]
    rng = np.random.default_rng(int(seed))
    z = row_l2_normalize(rng.standard_normal((n_tr, int(dim))))
    eps = float(eps_scale) / float(dim)
    eye = np.eye(int(dim), dtype=np.float64)
    for st in range(int(steps)):
        cov = (z.T @ z) / float(n_tr)
        c_inv = np.linalg.inv(cov + eps * eye)
        mean = z.mean(axis=0, keepdims=True)
        g = (coupling @ z) + (float(alpha) / float(dim)) * (z @ c_inv) - float(gamma_mean) * mean
        v = tangent_project(z, g)
        vmax = float(np.linalg.norm(v, axis=1).max())
        step = min(float(dt), 0.5 / max(vmax, 1e-12))
        zn = row_l2_normalize(z + step * v)
        moved = float(np.linalg.norm(zn - z, axis=1).max())
        z = zn
        if moved < tol and st >= 30:
            break
    cov = (z.T @ z) / float(n_tr)
    bath = FrozenBurgBath(
        z_anc=z.copy(),
        c_inv=np.linalg.inv(cov + eps * eye),
        m_anc=z.mean(axis=0, keepdims=True),
        alpha=float(alpha),
        eps=eps,
        gamma_mean=float(gamma_mean),
    )
    return z, bath


def insert_online_burg_lohe(
    query: np.ndarray,
    bath: FrozenBurgBath,
    *,
    steps: int = 40,
    dt: float = 0.20,
    tol: float = 1e-4,
) -> np.ndarray:
    k = np.asarray(query, dtype=np.float64)
    single = k.ndim == 1
    if single:
        k = k[None, :]
    pull = k @ bath.z_anc
    pnorm = np.linalg.norm(pull, axis=1, keepdims=True)
    isolated = pnorm[:, 0] < 1e-12
    z = np.where(pnorm > 1e-12, pull / np.maximum(pnorm, 1e-12), 0.0)
    dim = bath.z_anc.shape[1]
    active = ~isolated
    for st in range(int(steps)):
        if not np.any(active):
            break
        g = pull + (bath.alpha / float(dim)) * (z @ bath.c_inv) - bath.gamma_mean * bath.m_anc
        v = tangent_project(z, g)
        vnorm = np.linalg.norm(v, axis=1, keepdims=True)
        step = np.minimum(float(dt), 0.5 / np.maximum(vnorm, 1e-12))
        zn = row_l2_normalize(z + step * v)
        row_diff = np.linalg.norm(zn - z, axis=1)
        z = np.where(active[:, None], zn, z)
        if st >= 20:
            active = active & (row_diff >= tol)
    z[isolated] = 0.0
    return z[0] if single else z


@dataclass(frozen=True)
class ProcrustesChart:
    z_mu: np.ndarray
    h_mu: np.ndarray
    pz: np.ndarray
    ph: np.ndarray
    rotation: np.ndarray

    def transform_source(self, z: np.ndarray) -> np.ndarray:
        zp = row_l2_normalize((np.asarray(z, dtype=np.float64) - self.z_mu) @ self.pz)
        return row_l2_normalize(zp @ self.rotation)

    def project_target(self, h: np.ndarray) -> np.ndarray:
        return row_l2_normalize((np.asarray(h, dtype=np.float64) - self.h_mu) @ self.ph)


def fit_rigid_procrustes(z_tr: np.ndarray, h_tr: np.ndarray) -> ProcrustesChart:
    z_tr = np.asarray(z_tr, dtype=np.float64)
    h_tr = np.asarray(h_tr, dtype=np.float64)
    n_tr = z_tr.shape[0]
    d_eff = min(z_tr.shape[1], h_tr.shape[1], n_tr - 1)
    z_mu = z_tr.mean(axis=0, keepdims=True)
    h_mu = h_tr.mean(axis=0, keepdims=True)
    _, _, vt_z = np.linalg.svd(z_tr - z_mu, full_matrices=False)
    _, _, vt_h = np.linalg.svd(h_tr - h_mu, full_matrices=False)
    pz = vt_z[:d_eff].T
    ph = vt_h[:d_eff].T
    z_p = row_l2_normalize((z_tr - z_mu) @ pz)
    h_p = row_l2_normalize((h_tr - h_mu) @ ph)
    u, _, vt = np.linalg.svd(z_p.T @ h_p, full_matrices=False)
    rotation = u @ vt
    return ProcrustesChart(z_mu=z_mu, h_mu=h_mu, pz=pz, ph=ph, rotation=rotation)


def pad_sphere(vec: np.ndarray, dim: int) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    if v.size < dim:
        v = np.pad(v, (0, dim - v.size))
    elif v.size > dim:
        v = v[:dim]
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        out = np.zeros(dim, dtype=np.float64)
        out[0] = 1.0
        return out
    return v / n
