"""Barrier-constrained dasymetric and Tobler pycnophylactic interpolation.

Implements:
  - :class:`BarrierDasymetric`: Binary and multi-class auxiliary raster weight
    redistribution with strict physical barrier masking and exact per-zone mass
    conservation.
  - :class:`BarrierPycnophylactic`: Barrier-constrained Tobler (1979) volume-
    preserving smooth interpolation on a 2D raster grid using finite-difference
    Laplacian relaxation with Neumann zero-flux boundary conditions across
    barrier cells and exact per-zone volume renormalization at every iteration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ducksupport.contract import SupportContract


@dataclass
class DasymetricResult:
    """Output of :class:`BarrierDasymetric` redistribution."""

    surface: np.ndarray
    per_zone_totals: dict[int, float]
    max_rel_error: float
    barrier_leakage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.surface.shape),
            "total_mass": float(np.sum(self.surface)),
            "per_zone_totals": {int(k): float(v) for k, v in self.per_zone_totals.items()},
            "max_rel_error": float(self.max_rel_error),
            "barrier_leakage": float(self.barrier_leakage),
        }


@dataclass
class PycnophylacticResult:
    """Output of :class:`BarrierPycnophylactic` volume-preserving smoothing."""

    surface: np.ndarray
    iterations: int
    converged: bool
    final_delta: float
    max_rel_error: float
    barrier_leakage: float
    per_zone_totals: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.surface.shape),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "final_delta": float(self.final_delta),
            "max_rel_error": float(self.max_rel_error),
            "barrier_leakage": float(self.barrier_leakage),
            "total_mass": float(np.sum(self.surface)),
            "per_zone_totals": {int(k): float(v) for k, v in self.per_zone_totals.items()},
        }


class BarrierDasymetric:
    """Barrier-constrained binary and multi-class dasymetric disaggregation."""

    def __init__(self, *, contract: SupportContract | None = None) -> None:
        self.contract = contract or SupportContract()

    def disaggregate(
        self,
        zone_grid: np.ndarray,
        zone_values: Mapping[int, float],
        *,
        barrier_mask: np.ndarray | None = None,
        aux_weights: np.ndarray | None = None,
        landcover_grid: np.ndarray | None = None,
        class_weights: Mapping[int, float] | None = None,
    ) -> DasymetricResult:
        """Redistribute zonal extensive totals onto a 2D raster grid.

        Supports either:
          - Binary dasymetric mapping (only ``barrier_mask`` provided, uniform
            weight 1.0 on all habitable cells).
          - Continuous auxiliary weights (``aux_weights`` array).
          - Multi-class dasymetric mapping (``landcover_grid`` + ``class_weights``).

        Barrier cells are strictly zeroed and excluded from weight normalization,
        guaranteeing zero barrier leakage and exact per-zone mass conservation.
        """
        zgrid = np.asarray(zone_grid)
        bmask = (
            np.zeros(zgrid.shape, dtype=bool)
            if barrier_mask is None
            else np.asarray(barrier_mask, dtype=bool)
        )

        if landcover_grid is not None:
            if class_weights is None:
                raise ValueError("class_weights must be provided when landcover_grid is given.")
            lc = np.asarray(landcover_grid)
            if lc.shape != zgrid.shape:
                raise ValueError(
                    f"landcover_grid shape {lc.shape} does not match zone_grid shape {zgrid.shape}."
                )
            weights = np.zeros(zgrid.shape, dtype=np.float64)
            for cls_id, w in class_weights.items():
                if w < 0.0 or not np.isfinite(w):
                    raise ValueError(f"Invalid weight {w} for landcover class {cls_id}.")
                weights[lc == cls_id] = float(w)
        elif aux_weights is not None:
            weights = np.asarray(aux_weights, dtype=np.float64)
        else:
            weights = np.ones(zgrid.shape, dtype=np.float64)

        self.contract.validate_barrier_grid(
            zgrid,
            zone_values,
            barrier_mask=bmask,
            aux_weights=weights,
            raise_on_error=True,
        )

        eff_weights = np.where(bmask, 0.0, weights)
        surface = np.zeros(zgrid.shape, dtype=np.float64)
        per_zone_totals: dict[int, float] = {}
        max_rel_err = 0.0

        for zid, target_total in zone_values.items():
            z_mask = (zgrid == zid) & (~bmask)
            w_sum = float(eff_weights[z_mask].sum())
            if target_total == 0.0:
                surface[z_mask] = 0.0
                achieved = 0.0
            else:
                surface[z_mask] = eff_weights[z_mask] * (float(target_total) / w_sum)
                achieved = float(surface[z_mask].sum())

            per_zone_totals[int(zid)] = achieved
            if abs(target_total) > 0.0:
                rel_err = abs(achieved - float(target_total)) / abs(float(target_total))
                max_rel_err = max(max_rel_err, rel_err)

        # Enforce strict zero inside barrier cells
        surface[bmask] = 0.0
        barrier_leakage = float(np.sum(np.abs(surface[bmask]))) if np.any(bmask) else 0.0

        return DasymetricResult(
            surface=surface,
            per_zone_totals=per_zone_totals,
            max_rel_error=max_rel_err,
            barrier_leakage=barrier_leakage,
        )


class BarrierPycnophylactic:
    """Barrier-constrained Tobler (1979) volume-preserving smooth interpolation.

    Solves discrete Laplacian smoothing on active (in-domain, non-barrier) cells
    with Neumann zero-flux boundary conditions (``du/dn = 0``) across both
    outer domain edges and every barrier cell, followed by exact per-zone volume
    renormalization at each iteration.

    Because barrier cells are excluded from the 4-neighbor finite-difference
    stencil, density gradients cannot diffuse across physical barriers (rivers,
    coastlines, highways), guaranteeing mathematically zero cross-barrier leakage.
    """

    def __init__(
        self,
        *,
        max_iter: int = 500,
        tol: float = 1e-8,
        relaxation: float = 0.5,
        contract: SupportContract | None = None,
    ) -> None:
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if not (0.0 < relaxation <= 1.0):
            raise ValueError("relaxation must be in (0, 1]")
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.relaxation = float(relaxation)
        self.contract = contract or SupportContract()

    def interpolate(
        self,
        zone_grid: np.ndarray,
        zone_values: Mapping[int, float],
        *,
        barrier_mask: np.ndarray | None = None,
    ) -> PycnophylacticResult:
        """Run barrier-constrained Tobler pycnophylactic smoothing on a 2D grid."""
        zgrid = np.asarray(zone_grid)
        bmask = (
            np.zeros(zgrid.shape, dtype=bool)
            if barrier_mask is None
            else np.asarray(barrier_mask, dtype=bool)
        )

        self.contract.validate_barrier_grid(
            zgrid,
            zone_values,
            barrier_mask=bmask,
            aux_weights=None,
            raise_on_error=True,
        )

        # Precompute zone masks and active domain mask
        zone_masks: dict[int, np.ndarray] = {}
        active = np.zeros(zgrid.shape, dtype=bool)
        for zid in zone_values:
            zm = (zgrid == zid) & (~bmask)
            zone_masks[int(zid)] = zm
            active |= zm

        # Initialize uniform density per zone on active cells
        u = np.zeros(zgrid.shape, dtype=np.float64)
        for zid, val in zone_values.items():
            zm = zone_masks[int(zid)]
            cnt = int(zm.sum())
            if cnt > 0 and val > 0.0:
                u[zm] = float(val) / float(cnt)

        # Precompute 4-neighbor Neumann zero-flux connectivity masks
        # A neighbor contributes ONLY if it is also an active (non-barrier, in-domain) cell.
        h, w = zgrid.shape
        has_up = np.zeros((h, w), dtype=bool)
        has_down = np.zeros((h, w), dtype=bool)
        has_left = np.zeros((h, w), dtype=bool)
        has_right = np.zeros((h, w), dtype=bool)

        has_up[1:, :] = active[:-1, :] & active[1:, :]
        has_down[:-1, :] = active[1:, :] & active[:-1, :]
        has_left[:, 1:] = active[:, :-1] & active[:, 1:]
        has_right[:, :-1] = active[:, 1:] & active[:, :-1]

        degree = (
            has_up.astype(np.float64)
            + has_down.astype(np.float64)
            + has_left.astype(np.float64)
            + has_right.astype(np.float64)
        )
        has_neighbors = degree > 0.0

        omega = self.relaxation
        converged = False
        final_delta = float("inf")
        iterations = 0

        for it in range(1, self.max_iter + 1):
            iterations = it
            u_prev = u.copy()

            # Vectorized 4-neighbor sum with strict Neumann zero-flux across barriers
            nbr_sum = np.zeros_like(u)
            nbr_sum[1:, :] += np.where(has_up[1:, :], u[:-1, :], 0.0)
            nbr_sum[:-1, :] += np.where(has_down[:-1, :], u[1:, :], 0.0)
            nbr_sum[:, 1:] += np.where(has_left[:, 1:], u[:, :-1], 0.0)
            nbr_sum[:, :-1] += np.where(has_right[:, :-1], u[:, 1:], 0.0)

            nbr_mean = np.where(has_neighbors, nbr_sum / np.where(has_neighbors, degree, 1.0), u)
            u_next = np.where(active, (1.0 - omega) * u + omega * nbr_mean, 0.0)
            np.maximum(u_next, 0.0, out=u_next)
            u_next[bmask] = 0.0

            # Exact per-zone volume renormalization
            for zid, target_val in zone_values.items():
                zm = zone_masks[int(zid)]
                tval = float(target_val)
                if tval == 0.0:
                    u_next[zm] = 0.0
                    continue
                cur_sum = float(u_next[zm].sum())
                if cur_sum > 0.0:
                    u_next[zm] *= tval / cur_sum
                else:
                    cnt = int(zm.sum())
                    if cnt > 0:
                        u_next[zm] = tval / float(cnt)

            u = u_next
            scale = max(float(np.max(u)), 1.0)
            final_delta = float(np.max(np.abs(u - u_prev))) / scale
            if final_delta < self.tol:
                converged = True
                break

        # Final audit of per-zone conservation and barrier leakage
        per_zone_totals: dict[int, float] = {}
        max_rel_err = 0.0
        for zid, target_val in zone_values.items():
            zm = zone_masks[int(zid)]
            achieved = float(u[zm].sum())
            per_zone_totals[int(zid)] = achieved
            if abs(target_val) > 0.0:
                rel_err = abs(achieved - float(target_val)) / abs(float(target_val))
                max_rel_err = max(max_rel_err, rel_err)

        barrier_leakage = float(np.sum(np.abs(u[bmask]))) if np.any(bmask) else 0.0

        return PycnophylacticResult(
            surface=u,
            iterations=iterations,
            converged=converged,
            final_delta=final_delta,
            max_rel_error=max_rel_err,
            barrier_leakage=barrier_leakage,
            per_zone_totals=per_zone_totals,
        )
