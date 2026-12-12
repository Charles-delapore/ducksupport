"""Dual-backend areal interpolation with DuckDB 2.0 Spatial SQL compilation.

Provides :class:`DuckArealInterpolator` supporting:
  - Production DuckDB 2.0 Spatial SQL compilation (``LOAD spatial;``,
    ``SET geometry_always_xy = true;``, ``ST_Intersection``, ``ST_Area``,
    and ``COPY ... (FORMAT PARQUET, GEOPARQUET_VERSION 'V2')``).
  - Exact GeoPandas/Shapely overlay execution engine with identical mathematical
    semantics for ``extensive`` (``weight="total"`` and ``weight="sum"``) and
    ``intensive`` variables.
  - :func:`verify_mass_conservation` mirroring R ``areal::aw_verify``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import re
from typing import Any, Literal, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from ducksupport.contract import ContractReport, SupportContract

WeightMode = Literal["total", "sum"]
BackendMode = Literal["auto", "duckdb", "geopandas"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_ident(name: str) -> str:
    """Safely quote a SQL identifier."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _duckdb_available() -> bool:
    return importlib.util.find_spec("duckdb") is not None


@dataclass(frozen=True)
class ColumnConservationResult:
    """Mass conservation check result for a single extensive column."""

    column: str
    source_total: float
    target_total: float
    abs_error: float
    rel_error: float
    passed: bool


@dataclass
class MassConservationReport:
    """Aggregate mass conservation report mirroring R ``areal::aw_verify``."""

    passed: bool
    rtol: float
    atol: float
    columns: dict[str, ColumnConservationResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rtol": self.rtol,
            "atol": self.atol,
            "columns": {k: asdict(v) for k, v in self.columns.items()},
        }


def verify_mass_conservation(
    source_gdf: gpd.GeoDataFrame,
    target_gdf: gpd.GeoDataFrame,
    extensive_cols: Sequence[str],
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> MassConservationReport:
    """Verify exact mass conservation between source and interpolated target layers.

    Mirrors R ``areal::aw_verify`` by comparing summed extensive totals in
    ``source_gdf`` and ``target_gdf`` against relative and absolute tolerances.
    """
    results: dict[str, ColumnConservationResult] = {}
    all_passed = True

    for col in extensive_cols:
        if col not in source_gdf.columns:
            raise KeyError(f"Column {col!r} not found in source_gdf")
        if col not in target_gdf.columns:
            raise KeyError(f"Column {col!r} not found in target_gdf")

        src_total = float(np.nansum(source_gdf[col].to_numpy(dtype=np.float64)))
        tgt_total = float(np.nansum(target_gdf[col].to_numpy(dtype=np.float64)))
        abs_err = abs(tgt_total - src_total)
        denom = max(abs(src_total), 1e-30)
        rel_err = abs_err / denom if abs(src_total) > 0.0 else abs_err
        passed = bool(abs_err <= atol + rtol * abs(src_total))
        if not passed:
            all_passed = False
        results[col] = ColumnConservationResult(
            column=col,
            source_total=src_total,
            target_total=tgt_total,
            abs_error=abs_err,
            rel_error=rel_err,
            passed=passed,
        )

    return MassConservationReport(
        passed=all_passed,
        rtol=rtol,
        atol=atol,
        columns=results,
    )


class DuckArealInterpolator:
    """Dual-backend area-weighted interpolator with fail-fast spatial contracts."""

    def __init__(
        self,
        *,
        backend: BackendMode = "auto",
        contract: SupportContract | None = None,
    ) -> None:
        if backend not in ("auto", "duckdb", "geopandas"):
            raise ValueError(f"backend must be 'auto', 'duckdb', or 'geopandas', got {backend!r}")
        self.backend: BackendMode = backend
        self.contract = contract or SupportContract()
        self.last_contract_report: ContractReport | None = None
        self.last_compiled_sql: str | None = None

    def resolve_backend(self) -> Literal["duckdb", "geopandas"]:
        """Resolve execution backend based on configuration and installed packages."""
        if self.backend == "geopandas":
            return "geopandas"
        if self.backend == "duckdb":
            if not _duckdb_available():
                raise RuntimeError(
                    "backend='duckdb' requested, but 'duckdb' is not installed. "
                    "Use backend='geopandas' or backend='auto', or install duckdb>=2.0.0."
                )
            return "duckdb"
        # auto: prefer DuckDB only when importable
        return "duckdb" if _duckdb_available() else "geopandas"

    def compile_duckdb_sql(
        self,
        source_table: str,
        target_table: str,
        *,
        extensive: Sequence[str] | None = None,
        intensive: Sequence[str] | None = None,
        weight: WeightMode = "total",
        source_id_col: str = "source_id",
        target_id_col: str = "target_id",
        source_geom_col: str = "geometry",
        target_geom_col: str = "geometry",
        output_parquet: str | None = None,
    ) -> str:
        """Compile production DuckDB 2.0 Spatial SQL for areal interpolation.

        Always emits ``LOAD spatial;`` and ``SET geometry_always_xy = true;``
        and validates the compiled SQL against contract rule DS012. When
        ``output_parquet`` is provided, wraps the query in
        ``COPY (...) TO '<path>' (FORMAT PARQUET, GEOPARQUET_VERSION 'V2');``.
        """
        if weight not in ("total", "sum"):
            raise ValueError(f"weight must be 'total' or 'sum', got {weight!r}")
        ext_cols = list(extensive or [])
        int_cols = list(intensive or [])
        if not ext_cols and not int_cols:
            raise ValueError("At least one extensive or intensive column must be specified.")

        src_id = _quote_ident(source_id_col)
        tgt_id = _quote_ident(target_id_col)
        src_geom = _quote_ident(source_geom_col)
        tgt_geom = _quote_ident(target_geom_col)

        # Build intersection CTE projections
        src_val_selects = ",\n        ".join(
            f"s.{_quote_ident(c)} AS {_quote_ident(c)}" for c in ext_cols + int_cols
        )

        # Extensive weight expression
        if weight == "total":
            ext_weight_expr = "inter_area / NULLIF(src_area, 0.0)"
            weights_cte = f"""    weighted AS (
        SELECT
            *,
            {ext_weight_expr} AS ext_weight
        FROM intersections
    )"""
        else:
            weights_cte = f"""    source_overlap AS (
        SELECT
            {src_id},
            SUM(inter_area) AS sum_inter_area
        FROM intersections
        GROUP BY {src_id}
    ),
    weighted AS (
        SELECT
            i.*,
            i.inter_area / NULLIF(o.sum_inter_area, 0.0) AS ext_weight
        FROM intersections AS i
        INNER JOIN source_overlap AS o
            ON i.{src_id} = o.{src_id}
    )"""

        agg_exprs: list[str] = []
        for c in ext_cols:
            qc = _quote_ident(c)
            agg_exprs.append(f"COALESCE(SUM(w.{qc} * w.ext_weight), 0.0) AS {qc}")
        for c in int_cols:
            qc = _quote_ident(c)
            agg_exprs.append(
                f"SUM(w.{qc} * w.inter_area) / NULLIF(SUM(w.inter_area), 0.0) AS {qc}"
            )
        agg_sql = ",\n        ".join(agg_exprs)

        core_query = f"""WITH
    intersections AS (
        SELECT
            s.{src_id} AS {src_id},
            t.{tgt_id} AS {tgt_id},
            ST_Area(s.{src_geom}) AS src_area,
            ST_Area(ST_Intersection(s.{src_geom}, t.{tgt_geom})) AS inter_area,
            {src_val_selects}
        FROM {source_table} AS s
        INNER JOIN {target_table} AS t
            ON ST_Intersects(s.{src_geom}, t.{tgt_geom})
        WHERE ST_Area(ST_Intersection(s.{src_geom}, t.{tgt_geom})) > 0.0
    ),
{weights_cte},
    aggregated AS (
        SELECT
            w.{tgt_id} AS {tgt_id},
            {agg_sql}
        FROM weighted AS w
        GROUP BY w.{tgt_id}
    )
SELECT
    t.{tgt_id},
    {", ".join(f"COALESCE(a.{_quote_ident(c)}, 0.0) AS {_quote_ident(c)}" for c in ext_cols) + (", " if ext_cols and int_cols else "") + ", ".join(f"a.{_quote_ident(c)} AS {_quote_ident(c)}" for c in int_cols)},
    t.{tgt_geom} AS {tgt_geom}
FROM {target_table} AS t
LEFT JOIN aggregated AS a
    ON t.{tgt_id} = a.{tgt_id}"""

        preamble = "LOAD spatial;\nSET geometry_always_xy = true;\n"
        if output_parquet is not None:
            safe_path = output_parquet.replace("'", "''")
            sql = (
                f"{preamble}"
                f"COPY (\n{core_query}\n) TO '{safe_path}' "
                "(FORMAT PARQUET, GEOPARQUET_VERSION 'V2');"
            )
        else:
            sql = f"{preamble}{core_query};"

        self.contract.validate_duckdb_sql(
            sql,
            require_geoparquet_v2=output_parquet is not None,
            raise_on_error=True,
        )
        self.last_compiled_sql = sql
        return sql

    def interpolate(
        self,
        source_gdf: gpd.GeoDataFrame,
        target_gdf: gpd.GeoDataFrame,
        *,
        extensive: Sequence[str] | None = None,
        intensive: Sequence[str] | None = None,
        weight: WeightMode = "total",
        source_id_col: str | None = None,
        target_id_col: str | None = None,
        requested_columns: Sequence[str] | None = None,
    ) -> gpd.GeoDataFrame:
        """Interpolate extensive and/or intensive variables from source to target polygons."""
        if weight not in ("total", "sum"):
            raise ValueError(f"weight must be 'total' or 'sum', got {weight!r}")

        report = self.contract.validate_areal(
            source_gdf,
            target_gdf,
            extensive=extensive,
            intensive=intensive,
            requested_columns=requested_columns,
            source_id_col=source_id_col,
            target_id_col=target_id_col,
            raise_on_error=True,
        )
        self.last_contract_report = report

        ext_cols = list(extensive or [])
        int_cols = list(intensive or [])

        # Compile SQL metadata for auditability regardless of execution backend
        self.compile_duckdb_sql(
            source_table="source_layer",
            target_table="target_layer",
            extensive=ext_cols,
            intensive=int_cols,
            weight=weight,
            source_id_col=source_id_col or "__src_idx",
            target_id_col=target_id_col or "__tgt_idx",
        )

        active_backend = self.resolve_backend()
        if active_backend == "duckdb":
            return self._execute_duckdb(
                source_gdf, target_gdf, ext_cols=ext_cols, int_cols=int_cols, weight=weight
            )
        return self._execute_geopandas(
            source_gdf, target_gdf, ext_cols=ext_cols, int_cols=int_cols, weight=weight
        )

    def _execute_geopandas(
        self,
        source_gdf: gpd.GeoDataFrame,
        target_gdf: gpd.GeoDataFrame,
        *,
        ext_cols: list[str],
        int_cols: list[str],
        weight: WeightMode,
    ) -> gpd.GeoDataFrame:
        """Exact GeoPandas/Shapely spatial-index overlay engine."""
        n_tgt = len(target_gdf)
        src_geoms = source_gdf.geometry.to_numpy()
        tgt_geoms = target_gdf.geometry.to_numpy()
        src_areas = source_gdf.geometry.area.to_numpy(dtype=np.float64)

        # Use Shapely 2 STRtree via GeoPandas sindex for fast exact candidate pairs
        src_idx, tgt_idx = target_gdf.sindex.query(
            source_gdf.geometry, predicate="intersects"
        )

        # Compute exact intersection areas for candidate pairs
        if len(src_idx) > 0:
            inter_geoms = gpd.GeoSeries(src_geoms[src_idx]).intersection(
                gpd.GeoSeries(tgt_geoms[tgt_idx]), align=False
            )
            inter_areas = inter_geoms.area.to_numpy(dtype=np.float64)
            pos_mask = inter_areas > 0.0
            src_idx = src_idx[pos_mask]
            tgt_idx = tgt_idx[pos_mask]
            inter_areas = inter_areas[pos_mask]
        else:
            inter_areas = np.empty(0, dtype=np.float64)

        result = target_gdf.copy()

        # Extensive variables
        if ext_cols:
            if len(src_idx) > 0:
                if weight == "total":
                    denom = src_areas[src_idx]
                else:
                    sum_inter = np.zeros(len(source_gdf), dtype=np.float64)
                    np.add.at(sum_inter, src_idx, inter_areas)
                    denom = sum_inter[src_idx]
                weights = np.divide(
                    inter_areas, denom, out=np.zeros_like(inter_areas), where=denom > 0.0
                )
            else:
                weights = np.empty(0, dtype=np.float64)

            for col in ext_cols:
                out_vals = np.zeros(n_tgt, dtype=np.float64)
                if len(src_idx) > 0:
                    src_vals = source_gdf[col].to_numpy(dtype=np.float64)
                    np.add.at(out_vals, tgt_idx, src_vals[src_idx] * weights)
                result[col] = out_vals

        # Intensive variables
        if int_cols:
            tgt_overlap_area = np.zeros(n_tgt, dtype=np.float64)
            if len(tgt_idx) > 0:
                np.add.at(tgt_overlap_area, tgt_idx, inter_areas)

            for col in int_cols:
                weighted_sum = np.zeros(n_tgt, dtype=np.float64)
                if len(src_idx) > 0:
                    src_vals = source_gdf[col].to_numpy(dtype=np.float64)
                    valid = np.isfinite(src_vals[src_idx])
                    if np.all(valid):
                        np.add.at(weighted_sum, tgt_idx, src_vals[src_idx] * inter_areas)
                        denom_arr = tgt_overlap_area
                    else:
                        np.add.at(
                            weighted_sum,
                            tgt_idx[valid],
                            src_vals[src_idx[valid]] * inter_areas[valid],
                        )
                        denom_arr = np.zeros(n_tgt, dtype=np.float64)
                        np.add.at(denom_arr, tgt_idx[valid], inter_areas[valid])
                else:
                    denom_arr = tgt_overlap_area

                out_vals = np.full(n_tgt, np.nan, dtype=np.float64)
                np.divide(weighted_sum, denom_arr, out=out_vals, where=denom_arr > 0.0)
                result[col] = out_vals

        return result

    def _execute_duckdb(
        self,
        source_gdf: gpd.GeoDataFrame,
        target_gdf: gpd.GeoDataFrame,
        *,
        ext_cols: list[str],
        int_cols: list[str],
        weight: WeightMode,
    ) -> gpd.GeoDataFrame:
        """Execute compiled DuckDB 2.0 Spatial SQL against in-memory WKB tables."""
        import duckdb  # type: ignore[import-not-found]

        con = duckdb.connect(":memory:")
        try:
            con.execute("LOAD spatial;")
            con.execute("SET geometry_always_xy = true;")

            src_df = pd.DataFrame({"__src_idx": np.arange(len(source_gdf), dtype=np.int64)})
            for c in ext_cols + int_cols:
                src_df[c] = source_gdf[c].to_numpy(dtype=np.float64)
            src_df["__wkb"] = source_gdf.geometry.to_wkb().to_numpy()

            tgt_df = pd.DataFrame(
                {
                    "__tgt_idx": np.arange(len(target_gdf), dtype=np.int64),
                    "__wkb": target_gdf.geometry.to_wkb().to_numpy(),
                }
            )
            con.register("_src_raw", src_df)
            con.register("_tgt_raw", tgt_df)

            val_cols = ", ".join(_quote_ident(c) for c in ext_cols + int_cols)
            con.execute(
                f"CREATE TEMP TABLE source_layer AS "
                f"SELECT __src_idx, {val_cols}, ST_GeomFromWKB(__wkb) AS geometry FROM _src_raw;"
            )
            con.execute(
                "CREATE TEMP TABLE target_layer AS "
                "SELECT __tgt_idx, ST_GeomFromWKB(__wkb) AS geometry FROM _tgt_raw;"
            )

            sql = self.compile_duckdb_sql(
                source_table="source_layer",
                target_table="target_layer",
                extensive=ext_cols,
                intensive=int_cols,
                weight=weight,
                source_id_col="__src_idx",
                target_id_col="__tgt_idx",
            )
            # Strip preamble statements before executing the final SELECT
            select_sql = sql.split("SET geometry_always_xy = true;\n", 1)[1]
            out_df = con.execute(select_sql).df().sort_values("__tgt_idx")

            result = target_gdf.copy()
            for c in ext_cols + int_cols:
                result[c] = out_df[c].to_numpy(dtype=np.float64)
            return result
        finally:
            con.close()
