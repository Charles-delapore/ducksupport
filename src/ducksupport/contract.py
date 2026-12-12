"""Spatial contract guardrails for change-of-support operations.

Implements deterministic, fail-fast spatial contract rules (DS001-DS014) inspired
by ``geolint`` to prevent silent areal interpolation errors: undeclared extensive
vs. intensive semantics, geographic CRS area distortion, CRS mismatches, invalid
geometries, insufficient spatial coverage, DuckDB 2.0 axis-order hazards, and
raster pixel-center vs. pixel-corner misalignment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ContractViolation:
    """Single deterministic spatial contract violation or warning."""

    rule_id: str
    severity: str  # "ERROR" | "WARNING"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContractReport:
    """Structured audit report produced by :class:`SupportContract`."""

    passed: bool
    violations: list[ContractViolation] = field(default_factory=list)
    warnings: list[ContractViolation] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "error_count": len(self.violations),
            "warning_count": len(self.warnings),
            "violations": [asdict(v) for v in self.violations],
            "warnings": [asdict(w) for w in self.warnings],
            "metrics": self.metrics,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


class ContractViolationError(ValueError):
    """Raised when one or more fail-fast spatial contract rules fail."""

    def __init__(self, report: ContractReport) -> None:
        self.report = report
        summary = "; ".join(f"[{v.rule_id}] {v.message}" for v in report.violations)
        super().__init__(f"Spatial contract violation(s): {summary}")


@dataclass(frozen=True)
class RasterGridSpec:
    """Metadata contract for a 2D georeferenced raster grid."""

    crs: Any
    shape: tuple[int, int]  # (height, width)
    origin_x: float
    origin_y: float
    pixel_size_x: float
    pixel_size_y: float
    pixel_convention: str = "corner"  # "corner" (Area/GDAL top-left) or "center" (Point)

    def __post_init__(self) -> None:
        if self.pixel_convention not in ("corner", "center"):
            raise ValueError(
                f"pixel_convention must be 'corner' or 'center', got {self.pixel_convention!r}"
            )
        if self.pixel_size_x <= 0 or self.pixel_size_y <= 0:
            raise ValueError("pixel_size_x and pixel_size_y must be positive")
        if len(self.shape) != 2 or self.shape[0] <= 0 or self.shape[1] <= 0:
            raise ValueError("shape must be a 2-tuple of positive integers (height, width)")


class SupportContract:
    """Deterministic fail-fast validator for change-of-support workflows.

    Rules enforced:
      - DS001: Explicit extensive vs. intensive variable declaration (no guessing, no overlap).
      - DS002: Declared columns exist in source and are numeric.
      - DS003: Source and target CRS must both be defined.
      - DS004: Geographic CRS (e.g., EPSG:4326) is hard-blocked for planar area operations.
      - DS005: Source and target CRS must match exactly (no silent reprojection).
      - DS006: Source and target must contain no null or empty geometries.
      - DS007: Source and target geometries must be topologically valid.
      - DS008: Polygonal geometry type enforcement for areal interpolation.
      - DS009: Extensive columns must be finite and non-negative (unless opted out).
      - DS010: Source-to-target spatial area coverage threshold check (error & warning).
      - DS011: Unique, non-null zone identifier columns when specified.
      - DS012: DuckDB 2.0 ``LOAD spatial;`` and ``SET geometry_always_xy = true;`` SQL guard.
      - DS013: Raster pixel-center vs. pixel-corner alignment and grid compatibility.
      - DS014: Physical barrier mask & auxiliary raster mass-conservation feasibility.
    """

    def __init__(
        self,
        *,
        min_coverage_error: float = 0.50,
        min_coverage_warn: float = 0.95,
        allow_negative_extensive: bool = False,
        require_projected_crs: bool = True,
        alignment_atol: float = 1e-6,
    ) -> None:
        if not (0.0 <= min_coverage_error <= min_coverage_warn <= 1.0):
            raise ValueError(
                "Coverage thresholds must satisfy 0 <= min_coverage_error <= min_coverage_warn <= 1"
            )
        self.min_coverage_error = float(min_coverage_error)
        self.min_coverage_warn = float(min_coverage_warn)
        self.allow_negative_extensive = bool(allow_negative_extensive)
        self.require_projected_crs = bool(require_projected_crs)
        self.alignment_atol = float(alignment_atol)

    def validate_areal(
        self,
        source_gdf: gpd.GeoDataFrame,
        target_gdf: gpd.GeoDataFrame,
        *,
        extensive: Sequence[str] | None = None,
        intensive: Sequence[str] | None = None,
        requested_columns: Sequence[str] | None = None,
        source_id_col: str | None = None,
        target_id_col: str | None = None,
        raise_on_error: bool = True,
    ) -> ContractReport:
        """Validate all vector areal interpolation contract rules (DS001-DS011)."""
        violations: list[ContractViolation] = []
        warnings: list[ContractViolation] = []
        metrics: dict[str, Any] = {
            "source_rows": int(len(source_gdf)),
            "target_rows": int(len(target_gdf)),
        }

        ext_list = list(extensive or [])
        int_list = list(intensive or [])
        ext_set = set(ext_list)
        int_set = set(int_list)

        # DS001: Explicit extensive vs intensive declaration (no heuristic guessing)
        if not ext_list and not int_list:
            violations.append(
                ContractViolation(
                    rule_id="DS001",
                    severity="ERROR",
                    message=(
                        "At least one variable must be explicitly declared in 'extensive' "
                        "or 'intensive'; heuristic support inference is forbidden."
                    ),
                )
            )
        overlap = sorted(ext_set & int_set)
        if overlap:
            violations.append(
                ContractViolation(
                    rule_id="DS001",
                    severity="ERROR",
                    message=f"Columns declared as both extensive and intensive: {overlap}",
                    details={"overlap": overlap},
                )
            )
        if requested_columns is not None:
            undeclared = sorted(set(requested_columns) - (ext_set | int_set))
            if undeclared:
                violations.append(
                    ContractViolation(
                        rule_id="DS001",
                        severity="ERROR",
                        message=(
                            f"Undeclared variable(s) {undeclared} must be explicitly classified "
                            "as 'extensive' or 'intensive'."
                        ),
                        details={"undeclared": undeclared},
                    )
                )

        # DS002: Declared columns exist and are numeric
        for col in ext_list + int_list:
            if col not in source_gdf.columns:
                violations.append(
                    ContractViolation(
                        rule_id="DS002",
                        severity="ERROR",
                        message=f"Declared column {col!r} not found in source GeoDataFrame.",
                        details={"column": col},
                    )
                )
            elif not pd.api.types.is_numeric_dtype(source_gdf[col]):
                violations.append(
                    ContractViolation(
                        rule_id="DS002",
                        severity="ERROR",
                        message=f"Declared column {col!r} must be numeric, got {source_gdf[col].dtype}.",
                        details={"column": col, "dtype": str(source_gdf[col].dtype)},
                    )
                )

        # DS003: CRS presence
        src_crs = source_gdf.crs
        tgt_crs = target_gdf.crs
        if src_crs is None or tgt_crs is None:
            violations.append(
                ContractViolation(
                    rule_id="DS003",
                    severity="ERROR",
                    message="Both source_gdf and target_gdf must define a non-null CRS.",
                    details={"source_crs": str(src_crs), "target_crs": str(tgt_crs)},
                )
            )
        else:
            metrics["source_crs"] = src_crs.to_string()
            metrics["target_crs"] = tgt_crs.to_string()

            # DS004: Geographic CRS hard block for area calculations
            if self.require_projected_crs and (src_crs.is_geographic or tgt_crs.is_geographic):
                violations.append(
                    ContractViolation(
                        rule_id="DS004",
                        severity="ERROR",
                        message=(
                            "Geographic CRS (e.g., EPSG:4326) is strictly blocked for planar "
                            "area-weighted interpolation; reproject to an equal-area or local projected CRS."
                        ),
                        details={
                            "source_crs": src_crs.to_string(),
                            "source_is_geographic": bool(src_crs.is_geographic),
                            "target_crs": tgt_crs.to_string(),
                            "target_is_geographic": bool(tgt_crs.is_geographic),
                        },
                    )
                )

            # DS005: CRS mismatch check
            if src_crs != tgt_crs:
                violations.append(
                    ContractViolation(
                        rule_id="DS005",
                        severity="ERROR",
                        message=(
                            f"CRS mismatch between source ({src_crs.to_string()}) and "
                            f"target ({tgt_crs.to_string()}); silent reprojection is forbidden."
                        ),
                        details={
                            "source_crs": src_crs.to_string(),
                            "target_crs": tgt_crs.to_string(),
                        },
                    )
                )

        # DS006: Null or empty geometries
        for name, gdf in (("source", source_gdf), ("target", target_gdf)):
            if len(gdf) == 0:
                violations.append(
                    ContractViolation(
                        rule_id="DS006",
                        severity="ERROR",
                        message=f"{name}_gdf is empty (0 features).",
                        details={"layer": name},
                    )
                )
                continue
            null_count = int(gdf.geometry.isna().sum())
            empty_count = int(gdf.geometry.is_empty.sum())
            if null_count > 0 or empty_count > 0:
                violations.append(
                    ContractViolation(
                        rule_id="DS006",
                        severity="ERROR",
                        message=(
                            f"{name}_gdf contains {null_count} null and {empty_count} empty geometries."
                        ),
                        details={"layer": name, "null_count": null_count, "empty_count": empty_count},
                    )
                )

        # DS007: Topological validity
        for name, gdf in (("source", source_gdf), ("target", target_gdf)):
            if len(gdf) == 0:
                continue
            non_null = gdf.geometry[~gdf.geometry.isna()]
            if len(non_null) == 0:
                continue
            invalid_mask = ~non_null.is_valid
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                bad_indices = list(non_null.index[invalid_mask][:10])
                violations.append(
                    ContractViolation(
                        rule_id="DS007",
                        severity="ERROR",
                        message=(
                            f"{name}_gdf has {invalid_count} topologically invalid geometry(ies) "
                            f"(e.g., self-intersection) at indices {bad_indices}."
                        ),
                        details={
                            "layer": name,
                            "invalid_count": invalid_count,
                            "sample_indices": [str(i) for i in bad_indices],
                        },
                    )
                )

        # DS008: Polygonal geometry type check
        allowed_types = {"Polygon", "MultiPolygon"}
        for name, gdf in (("source", source_gdf), ("target", target_gdf)):
            if len(gdf) == 0:
                continue
            non_null = gdf.geometry[~gdf.geometry.isna()]
            geom_types = set(non_null.geom_type.unique())
            bad_types = sorted(geom_types - allowed_types)
            if bad_types:
                violations.append(
                    ContractViolation(
                        rule_id="DS008",
                        severity="ERROR",
                        message=(
                            f"{name}_gdf contains non-polygonal geometry types {bad_types}; "
                            "areal interpolation requires Polygon or MultiPolygon."
                        ),
                        details={"layer": name, "invalid_geom_types": bad_types},
                    )
                )

        # DS009: Non-negative finite extensive values
        for col in ext_list:
            if col not in source_gdf.columns or not pd.api.types.is_numeric_dtype(source_gdf[col]):
                continue
            vals = source_gdf[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(vals)):
                violations.append(
                    ContractViolation(
                        rule_id="DS009",
                        severity="ERROR",
                        message=f"Extensive column {col!r} contains NaN or infinite values.",
                        details={"column": col},
                    )
                )
            elif not self.allow_negative_extensive and np.any(vals < 0.0):
                neg_count = int(np.sum(vals < 0.0))
                violations.append(
                    ContractViolation(
                        rule_id="DS009",
                        severity="ERROR",
                        message=(
                            f"Extensive column {col!r} contains {neg_count} negative value(s); "
                            "mass/count variables must be non-negative."
                        ),
                        details={"column": col, "negative_count": neg_count, "min": float(np.min(vals))},
                    )
                )

        # DS011: Zone ID uniqueness
        for name, gdf, id_col in (
            ("source", source_gdf, source_id_col),
            ("target", target_gdf, target_id_col),
        ):
            if id_col is None:
                continue
            if id_col not in gdf.columns:
                violations.append(
                    ContractViolation(
                        rule_id="DS011",
                        severity="ERROR",
                        message=f"{name}_id_col {id_col!r} not found in {name}_gdf.",
                        details={"layer": name, "column": id_col},
                    )
                )
            else:
                series = gdf[id_col]
                if series.isna().any() or not series.is_unique:
                    violations.append(
                        ContractViolation(
                            rule_id="DS011",
                            severity="ERROR",
                            message=f"{name}_id_col {id_col!r} must contain unique, non-null identifiers.",
                            details={
                                "layer": name,
                                "column": id_col,
                                "null_count": int(series.isna().sum()),
                                "unique_count": int(series.nunique()),
                                "row_count": int(len(series)),
                            },
                        )
                    )

        # DS010: Source-target spatial area coverage check (only if geometry/CRS rules passed)
        geom_errors = {v.rule_id for v in violations} & {"DS003", "DS004", "DS005", "DS006", "DS007", "DS008"}
        if not geom_errors:
            src_total_area = float(source_gdf.geometry.area.sum())
            if src_total_area <= 0.0:
                violations.append(
                    ContractViolation(
                        rule_id="DS010",
                        severity="ERROR",
                        message="Total source polygon area is zero.",
                    )
                )
            else:
                # Use spatial index intersection to compute exact covered source area
                tgt_union = target_gdf.geometry.union_all()
                covered_area = float(source_gdf.geometry.intersection(tgt_union).area.sum())
                coverage_ratio = min(1.0, max(0.0, covered_area / src_total_area))
                metrics["source_total_area"] = src_total_area
                metrics["covered_source_area"] = covered_area
                metrics["coverage_ratio"] = coverage_ratio

                if coverage_ratio < self.min_coverage_error:
                    violations.append(
                        ContractViolation(
                            rule_id="DS010",
                            severity="ERROR",
                            message=(
                                f"Source-to-target spatial coverage ({coverage_ratio:.4f}) is below "
                                f"error threshold ({self.min_coverage_error:.4f})."
                            ),
                            details={
                                "coverage_ratio": coverage_ratio,
                                "min_coverage_error": self.min_coverage_error,
                            },
                        )
                    )
                elif coverage_ratio < self.min_coverage_warn:
                    warnings.append(
                        ContractViolation(
                            rule_id="DS010",
                            severity="WARNING",
                            message=(
                                f"Source-to-target spatial coverage ({coverage_ratio:.4f}) is below "
                                f"recommended threshold ({self.min_coverage_warn:.4f}); weight='total' "
                                "will lose uncovered source mass."
                            ),
                            details={
                                "coverage_ratio": coverage_ratio,
                                "min_coverage_warn": self.min_coverage_warn,
                            },
                        )
                    )

        report = ContractReport(
            passed=len(violations) == 0,
            violations=violations,
            warnings=warnings,
            metrics=metrics,
        )
        if raise_on_error and not report.passed:
            raise ContractViolationError(report)
        return report

    def validate_duckdb_sql(
        self,
        sql: str,
        *,
        require_geoparquet_v2: bool = False,
        raise_on_error: bool = True,
    ) -> ContractReport:
        """Validate DuckDB 2.0 Spatial SQL guardrails (DS012)."""
        violations: list[ContractViolation] = []
        warnings: list[ContractViolation] = []

        has_load_spatial = bool(re.search(r"\bLOAD\s+spatial\s*;", sql, flags=re.IGNORECASE))
        has_always_xy = bool(
            re.search(r"\bSET\s+geometry_always_xy\s*=\s*true\s*;", sql, flags=re.IGNORECASE)
        )
        has_gp_v2 = bool(
            re.search(r"GEOPARQUET_VERSION\s+'V2'", sql, flags=re.IGNORECASE)
        )

        if not has_load_spatial:
            violations.append(
                ContractViolation(
                    rule_id="DS012",
                    severity="ERROR",
                    message="DuckDB Spatial SQL must explicitly include 'LOAD spatial;'.",
                )
            )
        if not has_always_xy:
            violations.append(
                ContractViolation(
                    rule_id="DS012",
                    severity="ERROR",
                    message=(
                        "DuckDB 2.0 SQL must explicitly include 'SET geometry_always_xy = true;' "
                        "to prevent coordinate axis-order inversion."
                    ),
                )
            )
        if require_geoparquet_v2 and not has_gp_v2:
            violations.append(
                ContractViolation(
                    rule_id="DS012",
                    severity="ERROR",
                    message="DuckDB export SQL must specify GEOPARQUET_VERSION 'V2'.",
                )
            )

        report = ContractReport(
            passed=len(violations) == 0,
            violations=violations,
            warnings=warnings,
            metrics={
                "has_load_spatial": has_load_spatial,
                "has_geometry_always_xy": has_always_xy,
                "has_geoparquet_v2": has_gp_v2,
            },
        )
        if raise_on_error and not report.passed:
            raise ContractViolationError(report)
        return report

    def validate_raster_alignment(
        self,
        source_grid: RasterGridSpec,
        target_grid: RasterGridSpec,
        *,
        raise_on_error: bool = True,
    ) -> ContractReport:
        """Validate pixel-center vs. pixel-corner alignment and grid compatibility (DS013)."""
        violations: list[ContractViolation] = []
        warnings: list[ContractViolation] = []

        if source_grid.crs != target_grid.crs:
            violations.append(
                ContractViolation(
                    rule_id="DS013",
                    severity="ERROR",
                    message=(
                        f"Raster CRS mismatch: source={source_grid.crs} vs target={target_grid.crs}."
                    ),
                )
            )

        if source_grid.pixel_convention != target_grid.pixel_convention:
            violations.append(
                ContractViolation(
                    rule_id="DS013",
                    severity="ERROR",
                    message=(
                        f"Raster pixel alignment convention mismatch: source uses "
                        f"{source_grid.pixel_convention!r} while target uses "
                        f"{target_grid.pixel_convention!r} (half-pixel shift hazard)."
                    ),
                    details={
                        "source_convention": source_grid.pixel_convention,
                        "target_convention": target_grid.pixel_convention,
                    },
                )
            )

        if not (
            math.isclose(source_grid.pixel_size_x, target_grid.pixel_size_x, rel_tol=0.0, abs_tol=self.alignment_atol)
            and math.isclose(source_grid.pixel_size_y, target_grid.pixel_size_y, rel_tol=0.0, abs_tol=self.alignment_atol)
        ):
            violations.append(
                ContractViolation(
                    rule_id="DS013",
                    severity="ERROR",
                    message=(
                        f"Raster pixel resolution mismatch: ({source_grid.pixel_size_x}, "
                        f"{source_grid.pixel_size_y}) vs ({target_grid.pixel_size_x}, "
                        f"{target_grid.pixel_size_y})."
                    ),
                )
            )
        else:
            # Check sub-pixel origin phase alignment
            dx_rem = abs((target_grid.origin_x - source_grid.origin_x) / source_grid.pixel_size_x)
            dy_rem = abs((target_grid.origin_y - source_grid.origin_y) / source_grid.pixel_size_y)
            phase_x = abs(dx_rem - round(dx_rem))
            phase_y = abs(dy_rem - round(dy_rem))
            if phase_x > self.alignment_atol or phase_y > self.alignment_atol:
                violations.append(
                    ContractViolation(
                        rule_id="DS013",
                        severity="ERROR",
                        message=(
                            f"Raster origin sub-pixel misalignment detected (phase_x={phase_x:.6f}, "
                            f"phase_y={phase_y:.6f} cells)."
                        ),
                        details={"phase_x": phase_x, "phase_y": phase_y},
                    )
                )

        report = ContractReport(
            passed=len(violations) == 0,
            violations=violations,
            warnings=warnings,
            metrics={
                "source_shape": list(source_grid.shape),
                "target_shape": list(target_grid.shape),
                "pixel_convention": source_grid.pixel_convention,
            },
        )
        if raise_on_error and not report.passed:
            raise ContractViolationError(report)
        return report

    def validate_barrier_grid(
        self,
        zone_grid: np.ndarray,
        zone_values: Mapping[int, float],
        barrier_mask: np.ndarray | None = None,
        aux_weights: np.ndarray | None = None,
        *,
        raise_on_error: bool = True,
    ) -> ContractReport:
        """Validate 2D zone grid, physical barrier mask, and auxiliary weights (DS014)."""
        violations: list[ContractViolation] = []
        warnings: list[ContractViolation] = []

        if zone_grid.ndim != 2:
            violations.append(
                ContractViolation(
                    rule_id="DS014",
                    severity="ERROR",
                    message=f"zone_grid must be 2D, got {zone_grid.ndim}D.",
                )
            )

        if barrier_mask is not None and barrier_mask.shape != zone_grid.shape:
            violations.append(
                ContractViolation(
                    rule_id="DS014",
                    severity="ERROR",
                    message=(
                        f"barrier_mask shape {barrier_mask.shape} does not match "
                        f"zone_grid shape {zone_grid.shape}."
                    ),
                )
            )

        if aux_weights is not None:
            if aux_weights.shape != zone_grid.shape:
                violations.append(
                    ContractViolation(
                        rule_id="DS014",
                        severity="ERROR",
                        message=(
                            f"aux_weights shape {aux_weights.shape} does not match "
                            f"zone_grid shape {zone_grid.shape}."
                        ),
                    )
                )
            elif not np.all(np.isfinite(aux_weights)) or np.any(aux_weights < 0.0):
                violations.append(
                    ContractViolation(
                        rule_id="DS014",
                        severity="ERROR",
                        message="aux_weights must be finite and non-negative.",
                    )
                )

        if not violations:
            bmask = (
                np.zeros(zone_grid.shape, dtype=bool)
                if barrier_mask is None
                else np.asarray(barrier_mask, dtype=bool)
            )
            weights = (
                np.ones(zone_grid.shape, dtype=np.float64)
                if aux_weights is None
                else np.asarray(aux_weights, dtype=np.float64)
            )
            eff_weights = np.where(bmask, 0.0, weights)

            for zid, val in zone_values.items():
                if not np.isfinite(val) or (not self.allow_negative_extensive and val < 0.0):
                    violations.append(
                        ContractViolation(
                            rule_id="DS014",
                            severity="ERROR",
                            message=f"Zone {zid} has invalid extensive value {val}.",
                            details={"zone_id": int(zid), "value": float(val)},
                        )
                    )
                    continue
                if val > 0.0:
                    z_eff = float(eff_weights[zone_grid == zid].sum())
                    if z_eff <= 0.0:
                        violations.append(
                            ContractViolation(
                                rule_id="DS014",
                                severity="ERROR",
                                message=(
                                    f"Zone {zid} has positive mass ({val}) but zero unmasked "
                                    "positive-weight cells; mass conservation is impossible."
                                ),
                                details={"zone_id": int(zid), "value": float(val)},
                            )
                        )

        report = ContractReport(
            passed=len(violations) == 0,
            violations=violations,
            warnings=warnings,
            metrics={
                "grid_shape": list(zone_grid.shape),
                "zone_count": len(zone_values),
                "barrier_cells": int(np.sum(barrier_mask)) if barrier_mask is not None else 0,
            },
        )
        if raise_on_error and not report.passed:
            raise ContractViolationError(report)
        return report
