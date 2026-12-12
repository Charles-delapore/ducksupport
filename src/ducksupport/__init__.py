"""ducksupport: DuckDB 2.0 spatial contract guardrails, barrier-constrained
change-of-support interpolation, and MAUP sensitivity auditing.
"""

from ducksupport.areal import (
    ColumnConservationResult,
    DuckArealInterpolator,
    MassConservationReport,
    verify_mass_conservation,
)
from ducksupport.barrier import (
    BarrierDasymetric,
    BarrierPycnophylactic,
    DasymetricResult,
    PycnophylacticResult,
)
from ducksupport.contract import (
    ContractReport,
    ContractViolation,
    ContractViolationError,
    RasterGridSpec,
    SupportContract,
)
from ducksupport.maup import MAUPAuditReport, MAUPAuditor, ScaleSummary

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BarrierDasymetric",
    "BarrierPycnophylactic",
    "ColumnConservationResult",
    "ContractReport",
    "ContractViolation",
    "ContractViolationError",
    "DasymetricResult",
    "DuckArealInterpolator",
    "MAUPAuditReport",
    "MAUPAuditor",
    "MassConservationReport",
    "PycnophylacticResult",
    "RasterGridSpec",
    "ScaleSummary",
    "SupportContract",
    "verify_mass_conservation",
]
