"""重金属对流-弥散方程求解器

基于有限差分法求解三维对流-弥散方程(ADE):
    R * dC/dt = Dx * d2C/dx2 + Dy * d2C/dy2 + Dz * d2C/dz2
                - vx * dC/dx - vy * dC/dy - vz * dC/dz + S

其中:
    R  - 滞留因子(吸附作用)
    C  - 溶解相浓度(mg/L)
    D  - 水动力弥散系数(m2/d)
    v  - 渗流速度(m/d)
    S  - 源汇项(mg/L/d)

数值方法:
    - 弥散项: 中心差分
    - 对流项: 上风差分 (保证高Peclet数下稳定性)
    - 时间推进: 显式Euler + 自适应CFL步长控制
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from soil_sim.core.remediation import RemediationEffectModel

logger = logging.getLogger(__name__)


@dataclass
class BoundaryCondition:
    bc_type: str
    value: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> "BoundaryCondition":
        return cls(bc_type=cfg.get("type", "zero_gradient"), value=cfg.get("value", 0.0))


@dataclass
class InitialCondition:
    concentration_field: Optional[np.ndarray] = None
    point_sources: List[Dict] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict, nz: int, ny: int, nx: int) -> "InitialCondition":
        ic = cls()
        if "uniform_concentration" in cfg:
            ic.concentration_field = np.full((nz, ny, nx), cfg["uniform_concentration"])
        else:
            ic.concentration_field = np.zeros((nz, ny, nx))

        for ps in cfg.get("point_sources", []):
            ic.point_sources.append(ps)
            ix = int(ps.get("x", 0))
            iy = int(ps.get("y", 0))
            iz = int(ps.get("z", 0))
            conc = ps.get("concentration", 0.0)
            radius = ps.get("radius", 1)
            for k in range(max(0, iz - radius), min(nz, iz + radius + 1)):
                for j in range(max(0, iy - radius), min(ny, iy + radius + 1)):
                    for i in range(max(0, ix - radius), min(nx, ix + radius + 1)):
                        dist = np.sqrt((k - iz) ** 2 + (j - iy) ** 2 + (i - ix) ** 2)
                        if dist <= radius:
                            ic.concentration_field[k, j, i] = conc * max(0, 1 - dist / (radius + 1))

        if "hotspot_file" in cfg:
            try:
                data = np.load(cfg["hotspot_file"])
                if data.shape == (nz, ny, nx):
                    ic.concentration_field = data
            except Exception:
                pass

        return ic


class TransportSolver:
    def __init__(
        self,
        nz: int,
        ny: int,
        nx: int,
        dz: float,
        dy: float,
        dx: float,
    ):
        self.nz = nz
        self.ny = ny
        self.nx = nx
        self.dz = dz
        self.dy = dy
        self.dx = dx

    def _compute_velocity_field(
        self,
        hydraulic_conductivity: np.ndarray,
        porosity: np.ndarray,
        precipitation_rate: float,
        gw_gradient: Tuple[float, float, float],
        infiltration_coefficient: float = 0.3,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        vx = hydraulic_conductivity * gw_gradient[0] / porosity
        vy = hydraulic_conductivity * gw_gradient[1] / porosity
        infiltration_rate = precipitation_rate * infiltration_coefficient * 1e-3 / 365.0
        vz = (
            hydraulic_conductivity * gw_gradient[2] / porosity
            + infiltration_rate / porosity
        )
        return vx, vy, vz

    def _compute_dispersion(
        self,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        longitudinal_dispersivity: np.ndarray,
        transverse_dispersivity: np.ndarray,
        molecular_diffusion: float = 1e-9,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        v_mag = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2) + 1e-30
        Dx = longitudinal_dispersivity * vx ** 2 / v_mag + transverse_dispersivity * (vy ** 2 + vz ** 2) / v_mag + molecular_diffusion
        Dy = longitudinal_dispersivity * vy ** 2 / v_mag + transverse_dispersivity * (vx ** 2 + vz ** 2) / v_mag + molecular_diffusion
        Dz = longitudinal_dispersivity * vz ** 2 / v_mag + transverse_dispersivity * (vx ** 2 + vy ** 2) / v_mag + molecular_diffusion
        return Dx, Dy, Dz

    def _compute_cfl_timestep(
        self,
        Dx: np.ndarray,
        Dy: np.ndarray,
        Dz: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: np.ndarray,
        safety_factor: float = 0.45,
    ) -> float:
        max_Dx = np.max(Dx)
        max_Dy = np.max(Dy)
        max_Dz = np.max(Dz)
        max_vx = np.max(np.abs(vx))
        max_vy = np.max(np.abs(vy))
        max_vz = np.max(np.abs(vz))

        dt_diff_x = self.dx ** 2 / (2.0 * max_Dx) if max_Dx > 1e-30 else 1e10
        dt_diff_y = self.dy ** 2 / (2.0 * max_Dy) if max_Dy > 1e-30 else 1e10
        dt_diff_z = self.dz ** 2 / (2.0 * max_Dz) if max_Dz > 1e-30 else 1e10
        dt_diff = min(dt_diff_x, dt_diff_y, dt_diff_z)

        dt_adv_x = self.dx / max_vx if max_vx > 1e-30 else 1e10
        dt_adv_y = self.dy / max_vy if max_vy > 1e-30 else 1e10
        dt_adv_z = self.dz / max_vz if max_vz > 1e-30 else 1e10
        dt_adv = min(dt_adv_x, dt_adv_y, dt_adv_z)

        dt_combined = 1.0 / (1.0 / dt_diff + 1.0 / dt_adv)
        dt_safe = safety_factor * dt_combined

        return dt_safe

    def _compute_retardation_field(
        self,
        porosity: np.ndarray,
        bulk_density: np.ndarray,
        metal: str,
        kd_field: Optional[np.ndarray],
        kd_dict: Optional[Dict[str, float]],
    ) -> np.ndarray:
        R = np.ones_like(porosity)
        if kd_field is not None:
            R = 1.0 + bulk_density * kd_field / porosity
        elif kd_dict and metal in kd_dict:
            kd_val = kd_dict[metal]
            R = 1.0 + bulk_density * kd_val / porosity
        return R

    def _apply_boundary(
        self,
        C: np.ndarray,
        bc: BoundaryCondition,
    ) -> np.ndarray:
        if bc.bc_type == "dirichlet":
            C[0, :, :] = bc.value
            C[-1, :, :] = bc.value
            C[:, 0, :] = bc.value
            C[:, -1, :] = bc.value
            C[:, :, 0] = bc.value
            C[:, :, -1] = bc.value
        elif bc.bc_type == "zero_gradient":
            C[0, :, :] = C[1, :, :]
            C[-1, :, :] = C[-2, :, :]
            C[:, 0, :] = C[:, 1, :]
            C[:, -1, :] = C[:, -2, :]
            C[:, :, 0] = C[:, :, 1]
            C[:, :, -1] = C[:, :, -2]
        return C

    def step(
        self,
        C: np.ndarray,
        current_time: float,
        porosity: np.ndarray,
        bulk_density: np.ndarray,
        hydraulic_conductivity: np.ndarray,
        longitudinal_dispersivity: np.ndarray,
        transverse_dispersivity: np.ndarray,
        metal: str,
        kd_field: Optional[np.ndarray],
        kd_dict: Optional[Dict[str, float]],
        precipitation_rate: float,
        gw_gradient: Tuple[float, float, float],
        infiltration_coefficient: float,
        dt: float,
        bc: BoundaryCondition,
        source_term: Optional[np.ndarray] = None,
        remediation: Optional["RemediationEffectModel"] = None,
    ) -> np.ndarray:
        vx, vy, vz = self._compute_velocity_field(
            hydraulic_conductivity, porosity, precipitation_rate,
            gw_gradient, infiltration_coefficient,
        )
        Dx, Dy, Dz = self._compute_dispersion(
            vx, vy, vz, longitudinal_dispersivity, transverse_dispersivity
        )
        R = self._compute_retardation_field(
            porosity, bulk_density, metal, kd_field, kd_dict
        )

        C_new = C.copy()

        d2Cdx2 = np.zeros_like(C)
        d2Cdy2 = np.zeros_like(C)
        d2Cdz2 = np.zeros_like(C)
        dCdx_upwind = np.zeros_like(C)
        dCdy_upwind = np.zeros_like(C)
        dCdz_upwind = np.zeros_like(C)

        d2Cdx2[:, :, 1:-1] = (C[:, :, 2:] - 2 * C[:, :, 1:-1] + C[:, :, :-2]) / self.dx ** 2
        d2Cdy2[:, 1:-1, :] = (C[:, 2:, :] - 2 * C[:, 1:-1, :] + C[:, :-2, :]) / self.dy ** 2
        d2Cdz2[1:-1, :, :] = (C[2:, :, :] - 2 * C[1:-1, :, :] + C[:-2, :, :]) / self.dz ** 2

        dCdx_upwind[:, :, 1:-1] = np.where(
            vx[:, :, 1:-1] >= 0,
            (C[:, :, 1:-1] - C[:, :, :-2]) / self.dx,
            (C[:, :, 2:] - C[:, :, 1:-1]) / self.dx,
        )
        dCdy_upwind[:, 1:-1, :] = np.where(
            vy[:, 1:-1, :] >= 0,
            (C[:, 1:-1, :] - C[:, :-2, :]) / self.dy,
            (C[:, 2:, :] - C[:, 1:-1, :]) / self.dy,
        )
        dCdz_upwind[1:-1, :, :] = np.where(
            vz[1:-1, :, :] >= 0,
            (C[1:-1, :, :] - C[:-2, :, :]) / self.dz,
            (C[2:, :, :] - C[1:-1, :, :]) / self.dz,
        )

        dispersion = Dx * d2Cdx2 + Dy * d2Cdy2 + Dz * d2Cdz2
        advection = vx * dCdx_upwind + vy * dCdy_upwind + vz * dCdz_upwind

        S = source_term if source_term is not None else np.zeros_like(C)

        if remediation is not None:
            lambda_field = remediation.compute_decay_rate(
                current_time, metal, self.nz, self.ny, self.nx,
                self.dz, self.dy, self.dx
            )
            kd_mult = remediation.compute_kd_multiplier(
                current_time, self.nz, self.ny, self.nx,
                self.dz, self.dy, self.dx
            )
            R = R * kd_mult
            decay_term = lambda_field * C
        else:
            decay_term = np.zeros_like(C)

        C_new[1:-1, 1:-1, 1:-1] = C[1:-1, 1:-1, 1:-1] + dt / R[1:-1, 1:-1, 1:-1] * (
            dispersion[1:-1, 1:-1, 1:-1]
            - advection[1:-1, 1:-1, 1:-1]
            + S[1:-1, 1:-1, 1:-1]
            - decay_term[1:-1, 1:-1, 1:-1]
        )

        if remediation is not None:
            C_new = remediation.apply_prb(C_new, current_time, self.nz, self.ny, self.nx, self.dx)
            C_new = remediation.apply_soil_washing(
                C_new, current_time, dt, self.nz, self.ny, self.nx,
                self.dz, self.dy, self.dx
            )

        C_new = np.maximum(C_new, 0.0)
        C_new = self._apply_boundary(C_new, bc)
        return C_new

    def solve(
        self,
        initial_C: np.ndarray,
        property_arrays: Dict[str, np.ndarray],
        metal: str,
        kd_field: Optional[np.ndarray],
        kd_dict: Optional[Dict[str, float]],
        precipitation_rate: float,
        gw_gradient: Tuple[float, float, float],
        infiltration_coefficient: float,
        total_time: float,
        dt: float,
        bc: BoundaryCondition,
        source_term: Optional[np.ndarray] = None,
        save_interval: int = 10,
        callback=None,
        remediation: Optional["RemediationEffectModel"] = None,
    ) -> Dict:
        C = initial_C.copy()
        n_steps = int(total_time / dt)
        if n_steps < 1:
            n_steps = 1
        snapshots = [C.copy()]
        times = [0.0]

        porosity = property_arrays["porosity"]
        bulk_density = property_arrays["bulk_density"]
        hydraulic_conductivity = property_arrays["hydraulic_conductivity"]
        long_disp = property_arrays["longitudinal_dispersivity"]
        trans_disp = property_arrays["transverse_dispersivity"]

        vx, vy, vz = self._compute_velocity_field(
            hydraulic_conductivity, porosity, precipitation_rate,
            gw_gradient, infiltration_coefficient,
        )
        Dx, Dy, Dz = self._compute_dispersion(vx, vy, vz, long_disp, trans_disp)

        dt_cfl = self._compute_cfl_timestep(Dx, Dy, Dz, vx, vy, vz)
        dt = min(dt, dt_cfl)
        n_steps = max(1, int(np.ceil(total_time / dt)))
        dt = total_time / n_steps

        logger.info(
            f"[{metal}] CFL自适应步长: dt={dt:.6f}d, 总步数={n_steps}, "
            f"最大渗流速度 vz={np.max(np.abs(vz)):.6f} m/d"
        )

        current_time = 0.0
        step_idx = 0
        steps_since_save = 0
        divergence_count = 0
        max_divergence_allowed = 50
        original_dt = dt

        while current_time < total_time - 1e-12:
            dt_step = min(dt, total_time - current_time)

            C = self.step(
                C=C,
                current_time=current_time,
                porosity=porosity,
                bulk_density=bulk_density,
                hydraulic_conductivity=hydraulic_conductivity,
                longitudinal_dispersivity=long_disp,
                transverse_dispersivity=trans_disp,
                metal=metal,
                kd_field=kd_field,
                kd_dict=kd_dict,
                precipitation_rate=precipitation_rate,
                gw_gradient=gw_gradient,
                infiltration_coefficient=infiltration_coefficient,
                dt=dt_step,
                bc=bc,
                source_term=source_term,
                remediation=remediation,
            )

            if np.any(np.isnan(C)) or np.any(np.isinf(C)):
                divergence_count += 1
                logger.warning(
                    f"[{metal}] 步骤 {step_idx} 检测到发散 (NaN/Inf), "
                    f"第 {divergence_count} 次, 尝试缩小步长"
                )
                if divergence_count > max_divergence_allowed:
                    logger.error(
                        f"[{metal}] 发散次数超过上限({max_divergence_allowed}), 终止计算"
                    )
                    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
                    snapshots.append(C.copy())
                    times.append(current_time)
                    return {
                        "concentration_snapshots": snapshots,
                        "times": times,
                        "final_concentration": C,
                        "dt_used": dt_step,
                        "n_steps": step_idx,
                        "converged": False,
                    }

                C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
                dt = dt * 0.5
                n_steps = int(np.ceil((total_time - current_time) / dt))
                logger.info(f"[{metal}] 步长缩减至 dt={dt:.8f}d")
                continue

            if np.max(C) > 1e10:
                dt = dt * 0.5
                C = np.clip(C, 0, 1e10)
                logger.warning(
                    f"[{metal}] 步骤 {step_idx} 浓度异常升高, 缩减步长至 dt={dt:.8f}d"
                )
                continue

            if divergence_count > 0 and step_idx % 100 == 0:
                dt = min(dt * 1.1, original_dt)

            current_time += dt_step
            step_idx += 1
            steps_since_save += 1

            if steps_since_save >= save_interval:
                snapshots.append(C.copy())
                times.append(current_time)
                steps_since_save = 0

            if callback and step_idx % max(1, n_steps // 100) == 0:
                callback(step_idx, n_steps, C)

        if steps_since_save > 0:
            snapshots.append(C.copy())
            times.append(current_time)

        return {
            "concentration_snapshots": snapshots,
            "times": times,
            "final_concentration": C,
            "dt_used": dt,
            "n_steps": step_idx,
            "converged": True,
        }
