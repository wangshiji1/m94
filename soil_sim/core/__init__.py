"""核心计算模块"""

from soil_sim.core.soil_layer import SoilLayer, SoilProfile
from soil_sim.core.transport import TransportSolver
from soil_sim.core.enrichment import EnrichmentCalculator
from soil_sim.core.simulation import SimulationEngine
from soil_sim.core.remediation import RemediationConfig, RemediationEffectModel, REMEDIATION_TECHNOLOGIES

__all__ = [
    "SoilLayer",
    "SoilProfile",
    "TransportSolver",
    "EnrichmentCalculator",
    "SimulationEngine",
    "RemediationConfig",
    "RemediationEffectModel",
    "REMEDIATION_TECHNOLOGIES",
]
