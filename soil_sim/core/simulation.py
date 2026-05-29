"""仿真引擎 - 编排整个仿真流程"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from soil_sim.core.soil_layer import SoilProfile
from soil_sim.core.transport import BoundaryCondition, InitialCondition, TransportSolver
from soil_sim.core.enrichment import EnrichmentCalculator, EnrichmentResult
from soil_sim.core.remediation import RemediationConfig, RemediationEffectModel

if TYPE_CHECKING:
    from soil_sim.core.remediation import RemediationEffectModel

logger = logging.getLogger(__name__)


@dataclass
class SimulationConfig:
    name: str = "default"
    metals: List[str] = field(default_factory=lambda: ["Pb"])
    nz: int = 50
    ny: int = 40
    nx: int = 40
    total_time: float = 365.0
    dt: float = 0.1
    save_interval: int = 10
    precipitation_rate: float = 1000.0
    gw_gradient: Tuple[float, float, float] = (0.01, 0.005, -0.02)
    infiltration_coefficient: float = 0.3
    bc_type: str = "zero_gradient"
    bc_value: float = 0.0
    source_term: Optional[Dict] = None
    remediation: Optional[List[Dict]] = None

    @classmethod
    def from_dict(cls, d: dict) -> "SimulationConfig":
        return cls(
            name=d.get("name", "default"),
            metals=d.get("metals", ["Pb"]),
            nz=d.get("nz", 50),
            ny=d.get("ny", 40),
            nx=d.get("nx", 40),
            total_time=d.get("total_time", 365.0),
            dt=d.get("dt", 0.1),
            save_interval=d.get("save_interval", 10),
            precipitation_rate=d.get("precipitation_rate", 1000.0),
            gw_gradient=tuple(d.get("gw_gradient", [0.01, 0.005, -0.02])),
            infiltration_coefficient=d.get("infiltration_coefficient", 0.3),
            bc_type=d.get("bc_type", "zero_gradient"),
            bc_value=d.get("bc_value", 0.0),
            source_term=d.get("source_term"),
            remediation=d.get("remediation"),
        )


@dataclass
class SimulationResult:
    name: str
    metal: str
    config: SimulationConfig
    concentration_snapshots: List[np.ndarray]
    times: List[float]
    final_concentration: np.ndarray
    enrichment: Optional[EnrichmentResult]
    migration_paths: Dict
    elapsed_seconds: float
    grid_shape: Tuple[int, int, int]
    cell_sizes: Tuple[float, float, float]
    converged: bool = True
    remediation_cost: Dict = field(default_factory=dict)
    mass_reduction_pct: float = 0.0


class SimulationEngine:
    def __init__(
        self,
        soil_profile: SoilProfile,
        enrichment_calculator: Optional[EnrichmentCalculator] = None,
    ):
        self.soil_profile = soil_profile
        self.enrichment_calc = enrichment_calculator or EnrichmentCalculator()

    def _build_kd_field(
        self,
        nz: int,
        ny: int,
        nx: int,
        metal: str,
    ) -> np.ndarray:
        dz = self.soil_profile.total_depth / nz
        kd_field = np.zeros((nz, ny, nx))
        for k in range(nz):
            depth = (k + 0.5) * dz
            layer = self.soil_profile.get_layer_at_depth(depth)
            if layer.kd and metal in layer.kd:
                kd_field[k, :, :] = layer.kd[metal]
            else:
                kd_field[k, :, :] = layer._estimate_kd(metal)
        return kd_field

    def run(
        self,
        config: SimulationConfig,
        initial_conditions: Optional[Dict[str, dict]] = None,
        progress_callback: Optional[Callable] = None,
    ) -> List[SimulationResult]:
        results = []
        dz = self.soil_profile.total_depth / config.nz
        dy = self.soil_profile.domain_length / config.ny
        dx = self.soil_profile.domain_width / config.nx
        property_arrays = self.soil_profile.build_property_arrays(
            config.nz, config.ny, config.nx
        )

        solver = TransportSolver(
            nz=config.nz, ny=config.ny, nx=config.nx, dz=dz, dy=dy, dx=dx
        )

        bc = BoundaryCondition(bc_type=config.bc_type, value=config.bc_value)

        source_array = None
        if config.source_term:
            source_array = self._build_source_array(config, property_arrays)

        for metal in config.metals:
            t0 = time.time()

            ic_cfg = None
            if initial_conditions and metal in initial_conditions:
                ic_cfg = initial_conditions[metal]
            elif initial_conditions and "default" in initial_conditions:
                ic_cfg = initial_conditions["default"]

            if ic_cfg:
                ic = InitialCondition.from_config(ic_cfg, config.nz, config.ny, config.nx)
            else:
                ic = InitialCondition(concentration_field=np.zeros((config.nz, config.ny, config.nx)))

            kd_field = self._build_kd_field(config.nz, config.ny, config.nx, metal)
            kd_dict = None

            remediation_model = None
            remediation_costs = {}
            if config.remediation:
                rem_configs = [RemediationConfig.from_dict(rc) for rc in config.remediation]
                remediation_model = RemediationEffectModel(rem_configs)
                volume = config.nz * config.ny * config.nx * dz * dy * dx
                remediation_costs = remediation_model.estimate_cost(volume)

            def _cb(step, total, C, m=metal):
                if progress_callback:
                    progress_callback(config.name, m, step, total)

            transport_result = solver.solve(
                initial_C=ic.concentration_field,
                property_arrays=property_arrays,
                metal=metal,
                kd_field=kd_field,
                kd_dict=kd_dict,
                precipitation_rate=config.precipitation_rate,
                gw_gradient=config.gw_gradient,
                infiltration_coefficient=config.infiltration_coefficient,
                total_time=config.total_time,
                dt=config.dt,
                bc=bc,
                source_term=source_array,
                save_interval=config.save_interval,
                callback=_cb,
                remediation=remediation_model,
            )

            converged = transport_result.get("converged", True)

            enrichment = self.enrichment_calc.analyze(
                transport_result["final_concentration"], metal
            )

            migration_paths = self._compute_migration_paths(
                transport_result["concentration_snapshots"],
                transport_result["times"],
                dz, dy, dx,
            )

            initial_mass = np.sum(ic.concentration_field)
            final_mass = np.sum(transport_result["final_concentration"])
            mass_reduction = 0.0
            if initial_mass > 0:
                mass_reduction = (1.0 - final_mass / initial_mass) * 100.0

            elapsed = time.time() - t0

            result = SimulationResult(
                name=config.name,
                metal=metal,
                config=config,
                concentration_snapshots=transport_result["concentration_snapshots"],
                times=transport_result["times"],
                final_concentration=transport_result["final_concentration"],
                enrichment=enrichment,
                migration_paths=migration_paths,
                elapsed_seconds=elapsed,
                grid_shape=(config.nz, config.ny, config.nx),
                cell_sizes=(dz, dy, dx),
                converged=converged,
                remediation_cost=remediation_costs,
                mass_reduction_pct=mass_reduction,
            )
            results.append(result)

            if not converged:
                logger.warning(
                    f"[{config.name}/{metal}] 计算未完全收敛, 结果可能不准确"
                )

        return results

    def _build_source_array(
        self, config: SimulationConfig, property_arrays: Dict[str, np.ndarray]
    ) -> np.ndarray:
        nz, ny, nx = config.nz, config.ny, config.nx
        source = np.zeros((nz, ny, nx))
        st = config.source_term
        if not st:
            return source

        for src in st.get("point_sources", []):
            iz = int(src.get("z", nz // 2))
            iy = int(src.get("y", ny // 2))
            ix = int(src.get("x", nx // 2))
            rate = src.get("rate", 0.0)
            radius = src.get("radius", 2)
            for k in range(max(0, iz - radius), min(nz, iz + radius + 1)):
                for j in range(max(0, iy - radius), min(ny, iy + radius + 1)):
                    for i in range(max(0, ix - radius), min(nx, ix + radius + 1)):
                        dist = np.sqrt((k - iz) ** 2 + (j - iy) ** 2 + (i - ix) ** 2)
                        if dist <= radius:
                            source[k, j, i] = rate * max(0, 1 - dist / (radius + 1))

        return source

    def _compute_migration_paths(
        self,
        snapshots: List[np.ndarray],
        times: List[float],
        dz: float,
        dy: float,
        dx: float,
    ) -> Dict:
        nz, ny, nx = snapshots[0].shape
        centroid_history = []
        peak_history = []

        zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx]
        xx_center = (xx + 0.5) * dx
        yy_center = (yy + 0.5) * dy
        zz_center = (zz + 0.5) * dz

        for snap, t in zip(snapshots, times):
            total_mass = np.sum(snap) + 1e-30
            cx = float(np.sum(xx_center * snap) / total_mass)
            cy = float(np.sum(yy_center * snap) / total_mass)
            cz = float(np.sum(zz_center * snap) / total_mass)
            centroid_history.append({"time": t, "x": cx, "y": cy, "z": cz})

            peak_idx = np.unravel_index(np.argmax(snap), snap.shape)
            peak_val = float(snap[peak_idx])
            peak_history.append({
                "time": t,
                "x": (peak_idx[2] + 0.5) * dx,
                "y": (peak_idx[1] + 0.5) * dy,
                "z": (peak_idx[0] + 0.5) * dz,
                "peak_concentration": peak_val,
            })

        total_mass_history = [
            {"time": t, "total_mass": float(np.sum(s))} for s, t in zip(snapshots, times)
        ]

        return {
            "centroid_path": centroid_history,
            "peak_path": peak_history,
            "total_mass_history": total_mass_history,
        }
