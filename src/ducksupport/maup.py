"""Modifiable Areal Unit Problem (MAUP) sensitivity auditor.

Provides :class:`MAUPAuditor`, which takes any point or polygon GeoDataFrame
and a user-supplied spatial statistic callable (e.g., Pearson r, OLS slope,
Moran's I), automatically runs multi-scale grid aggregation (Scale Effect) and
random origin-shift / rotation perturbations (Zonation Effect), and returns a
variance decomposition and structured JSON/Markdown report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Callable, Sequence

import geopandas as gpd
import numpy as np
from shapely import affinity
from shapely.geometry import box

from ducksupport.areal import DuckArealInterpolator
from ducksupport.contract import SupportContract


@dataclass(frozen=True)
class ScaleSummary:
    """Summary statistics of a spatial statistic across zonations at one scale."""

    scale: float
    n_valid_runs: int
    mean: float
    std: float
    variance: float
    min_val: float
    max_val: float
    median: float
    mean_cell_count: float


@dataclass
class MAUPAuditReport:
    """Structured MAUP sensitivity report with Scale vs. Zonation variance decomposition."""

    stat_name: str
    scales: list[float]
    n_zonations: int
    include_rotation: bool
    scale_curve: list[ScaleSummary]
    total_variance: float
    scale_variance: float
    zonation_variance: float
    scale_variance_share: float
    zonation_variance_share: float
    overall_mean: float
    overall_min: float
    overall_max: float
    stat_range: float
    sign_flip_detected: bool
    raw_runs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stat_name": self.stat_name,
            "scales": [float(s) for s in self.scales],
            "n_zonations": int(self.n_zonations),
            "include_rotation": bool(self.include_rotation),
            "variance_decomposition": {
                "total_variance": float(self.total_variance),
                "scale_variance": float(self.scale_variance),
                "zonation_variance": float(self.zonation_variance),
                "scale_variance_share": float(self.scale_variance_share),
                "zonation_variance_share": float(self.zonation_variance_share),
            },
            "summary": {
                "overall_mean": float(self.overall_mean),
                "overall_min": float(self.overall_min),
                "overall_max": float(self.overall_max),
                "stat_range": float(self.stat_range),
                "sign_flip_detected": bool(self.sign_flip_detected),
            },
            "scale_curve": [asdict(s) for s in self.scale_curve],
            "raw_runs": self.raw_runs,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        lines = [
            f"# MAUP Sensitivity Audit: `{self.stat_name}`",
            "",
            "## Variance Decomposition (Scale vs. Zonation)",
            f"- **Total Variance:** `{self.total_variance:.6g}`",
            f"- **Scale Effect Variance:** `{self.scale_variance:.6g}` ({self.scale_variance_share * 100:.1f}%)",
            f"- **Zonation Effect Variance:** `{self.zonation_variance:.6g}` ({self.zonation_variance_share * 100:.1f}%)",
            f"- **Observed Range:** `[{self.overall_min:.6g}, {self.overall_max:.6g}]` (span `{self.stat_range:.6g}`)",
            f"- **Sign Flip Detected:** `{self.sign_flip_detected}`",
            "",
            "## Scale Sensitivity Curve",
            "| Scale | Valid Runs | Mean | Std | Min | Max | Mean Cells |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in self.scale_curve:
            lines.append(
                f"| {s.scale:.4g} | {s.n_valid_runs} | {s.mean:.6g} | {s.std:.6g} "
                f"| {s.min_val:.6g} | {s.max_val:.6g} | {s.mean_cell_count:.1f} |"
            )
        return "\n".join(lines) + "\n"


def _build_perturbed_grid(
    bounds: tuple[float, float, float, float],
    crs: Any,
    cell_size: float,
    dx: float,
    dy: float,
    angle_deg: float,
) -> gpd.GeoDataFrame:
    """Create a shifted and optionally rotated regular square grid covering ``bounds``."""
    minx, miny, maxx, maxy = bounds
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)

    # Expand grid extent by diagonal padding so rotated grid fully covers bounds
    width = maxx - minx
    height = maxy - miny
    diag = math.hypot(width, height)
    pad = 0.5 * (diag - min(width, height)) + cell_size * 2.0

    gx0 = minx - pad + dx
    gy0 = miny - pad + dy
    gx1 = maxx + pad + cell_size
    gy1 = maxy + pad + cell_size

    xs = np.arange(gx0, gx1, cell_size)
    ys = np.arange(gy0, gy1, cell_size)

    cells = []
    for x in xs:
        for y in ys:
            cells.append(box(float(x), float(y), float(x + cell_size), float(y + cell_size)))

    grid = gpd.GeoDataFrame(
        {"cell_id": np.arange(len(cells), dtype=np.int64)},
        geometry=cells,
        crs=crs,
    )
    if angle_deg != 0.0:
        grid["geometry"] = grid.geometry.apply(
            lambda g: affinity.rotate(g, angle_deg, origin=(cx, cy))
        )

    # Keep only cells intersecting the input bounding box
    bbox_poly = box(minx, miny, maxx, maxy)
    grid = grid[grid.geometry.intersects(bbox_poly)].reset_index(drop=True)
    grid["cell_id"] = np.arange(len(grid), dtype=np.int64)
    return grid


class MAUPAuditor:
    """Audit sensitivity of any spatial statistic to Scale and Zonation effects."""

    def __init__(
        self,
        *,
        contract: SupportContract | None = None,
        seed: int = 42,
    ) -> None:
        self.contract = contract or SupportContract(
            min_coverage_error=0.0, min_coverage_warn=0.0
        )
        self.seed = int(seed)

    def audit(
        self,
        gdf: gpd.GeoDataFrame,
        stat_fn: Callable[[gpd.GeoDataFrame], float],
        *,
        scales: Sequence[float],
        extensive: Sequence[str] | None = None,
        intensive: Sequence[str] | None = None,
        n_zonations: int = 8,
        include_rotation: bool = True,
        min_populated_cells: int = 3,
        stat_name: str = "statistic",
    ) -> MAUPAuditReport:
        """Run multi-scale and multi-zonation perturbation audit.

        Args:
            gdf: Input point or polygon GeoDataFrame in a projected CRS.
            stat_fn: Callable taking an aggregated cell GeoDataFrame and
                returning a scalar float statistic.
            scales: Sequence of grid cell sizes (in CRS linear units).
            extensive: Columns aggregated by sum / area-weighted extensive interpolation.
            intensive: Columns aggregated by mean / area-weighted intensive interpolation.
            n_zonations: Number of random origin-shift (+ optional rotation) grids per scale.
            include_rotation: If True, apply random grid rotation in ``[0, 90)`` degrees.
            min_populated_cells: Minimum populated cells required to evaluate ``stat_fn``.
            stat_name: Display name for the audited statistic.
        """
        if gdf.crs is None:
            raise ValueError("Input GeoDataFrame must define a CRS.")
        if gdf.crs.is_geographic:
            raise ValueError(
                "MAUPAuditor requires a projected CRS (geographic CRS like EPSG:4326 is blocked)."
            )
        if not scales or any(s <= 0.0 for s in scales):
            raise ValueError("scales must be a non-empty sequence of positive cell sizes.")
        if n_zonations < 1:
            raise ValueError("n_zonations must be >= 1.")

        ext_cols = list(extensive or [])
        int_cols = list(intensive or [])
        if not ext_cols and not int_cols:
            raise ValueError("Specify at least one column in 'extensive' or 'intensive'.")

        geom_types = set(gdf.geometry.geom_type.unique())
        is_point = geom_types.issubset({"Point", "MultiPoint"})
        is_poly = geom_types.issubset({"Polygon", "MultiPolygon"})
        if not (is_point or is_poly):
            raise ValueError(
                f"MAUPAuditor supports homogeneous Point or Polygon layers, got {sorted(geom_types)}."
            )

        rng = np.random.default_rng(self.seed)
        bounds = tuple(float(v) for v in gdf.total_bounds)
        interpolator = DuckArealInterpolator(backend="geopandas", contract=self.contract)

        scale_curve: list[ScaleSummary] = []
        raw_runs: list[dict[str, Any]] = []
        per_scale_values: list[np.ndarray] = []

        for scale in [float(s) for s in scales]:
            vals: list[float] = []
            cell_counts: list[int] = []

            for z_idx in range(n_zonations):
                if z_idx == 0:
                    dx, dy, angle = 0.0, 0.0, 0.0
                else:
                    dx = float(rng.uniform(0.0, scale))
                    dy = float(rng.uniform(0.0, scale))
                    angle = float(rng.uniform(0.0, 90.0)) if include_rotation else 0.0

                grid = _build_perturbed_grid(bounds, gdf.crs, scale, dx, dy, angle)

                if is_point:
                    agg = self._aggregate_points(gdf, grid, ext_cols=ext_cols, int_cols=int_cols)
                else:
                    agg = interpolator.interpolate(
                        gdf,
                        grid,
                        extensive=ext_cols,
                        intensive=int_cols,
                        weight="total",
                    )
                    # Keep populated cells (non-zero extensive or finite intensive)
                    pop_mask = np.zeros(len(agg), dtype=bool)
                    for c in ext_cols:
                        pop_mask |= agg[c].to_numpy(dtype=np.float64) > 0.0
                    for c in int_cols:
                        pop_mask |= np.isfinite(agg[c].to_numpy(dtype=np.float64))
                    agg = agg[pop_mask].reset_index(drop=True)

                n_cells = int(len(agg))
                if n_cells < min_populated_cells:
                    continue

                stat_val = float(stat_fn(agg))
                if np.isfinite(stat_val):
                    vals.append(stat_val)
                    cell_counts.append(n_cells)
                    raw_runs.append(
                        {
                            "scale": scale,
                            "zonation_idx": z_idx,
                            "dx": dx,
                            "dy": dy,
                            "angle_deg": angle,
                            "n_cells": n_cells,
                            "stat": stat_val,
                        }
                    )

            arr = np.asarray(vals, dtype=np.float64)
            per_scale_values.append(arr)
            if len(arr) > 0:
                scale_curve.append(
                    ScaleSummary(
                        scale=scale,
                        n_valid_runs=int(len(arr)),
                        mean=float(np.mean(arr)),
                        std=float(np.std(arr, ddof=0)),
                        variance=float(np.var(arr, ddof=0)),
                        min_val=float(np.min(arr)),
                        max_val=float(np.max(arr)),
                        median=float(np.median(arr)),
                        mean_cell_count=float(np.mean(cell_counts)),
                    )
                )
            else:
                scale_curve.append(
                    ScaleSummary(
                        scale=scale,
                        n_valid_runs=0,
                        mean=float("nan"),
                        std=float("nan"),
                        variance=float("nan"),
                        min_val=float("nan"),
                        max_val=float("nan"),
                        median=float("nan"),
                        mean_cell_count=0.0,
                    )
                )

        # Law of Total Variance decomposition: Var(Y) = Var_S(E[Y|S]) + E_S[Var(Y|S)]
        non_empty = [a for a in per_scale_values if len(a) > 0]
        if not non_empty:
            raise RuntimeError("No valid MAUP runs produced finite statistics.")

        all_vals = np.concatenate(non_empty)
        n_total = float(len(all_vals))
        grand_mean = float(np.mean(all_vals))
        total_var = float(np.var(all_vals, ddof=0))

        # Weighted between-scale and within-scale variance (exact identity: between + within == total)
        scale_var = float(
            sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in non_empty) / n_total
        )
        zonation_var = float(
            sum(len(a) * float(np.var(a, ddof=0)) for a in non_empty) / n_total
        )

        if total_var > 0.0:
            scale_share = scale_var / total_var
            zonation_share = zonation_var / total_var
        else:
            scale_share = 0.0
            zonation_share = 0.0

        overall_min = float(np.min(all_vals))
        overall_max = float(np.max(all_vals))
        sign_flip = bool(overall_min < 0.0 < overall_max)

        return MAUPAuditReport(
            stat_name=stat_name,
            scales=[float(s) for s in scales],
            n_zonations=int(n_zonations),
            include_rotation=bool(include_rotation),
            scale_curve=scale_curve,
            total_variance=total_var,
            scale_variance=scale_var,
            zonation_variance=zonation_var,
            scale_variance_share=scale_share,
            zonation_variance_share=zonation_share,
            overall_mean=grand_mean,
            overall_min=overall_min,
            overall_max=overall_max,
            stat_range=overall_max - overall_min,
            sign_flip_detected=sign_flip,
            raw_runs=raw_runs,
        )

    @staticmethod
    def _aggregate_points(
        points_gdf: gpd.GeoDataFrame,
        grid: gpd.GeoDataFrame,
        *,
        ext_cols: list[str],
        int_cols: list[str],
    ) -> gpd.GeoDataFrame:
        joined = gpd.sjoin(
            points_gdf[ext_cols + int_cols + ["geometry"]],
            grid[["cell_id", "geometry"]],
            how="inner",
            predicate="within",
        )
        if len(joined) == 0:
            return grid.iloc[0:0].copy()

        agg_spec: dict[str, str] = {}
        for c in ext_cols:
            agg_spec[c] = "sum"
        for c in int_cols:
            agg_spec[c] = "mean"

        grouped = joined.groupby("cell_id", as_index=False).agg(agg_spec)
        merged = grid.merge(grouped, on="cell_id", how="inner")
        return merged.reset_index(drop=True)
