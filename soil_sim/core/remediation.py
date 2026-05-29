"""治理方案参数定义与衰减效果建模

支持的修复技术:
- natural_attenuation: 自然衰减
- bioremediation: 生物修复 (添加微生物/营养物)
- chemical_immobilization: 化学固定 (添加固化剂)
- electrokinetic: 电动修复
- phytoremediation: 植物提取
- permeable_reactive_barrier: 可渗透反应墙 (PRB)
- soil_washing: 土壤淋洗

衰减动力学:
- 一级动力学: dC/dt = -λ·C
- 零级动力学: dC/dt = -k
- 二级动力学: dC/dt = -k·C²
- Michaelis-Menten: dC/dt = -Vmax·C/(Km + C)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


REMEDIATION_TECHNOLOGIES = {
    "natural_attenuation": {
        "name": "自然衰减",
        "description": "利用自然过程进行污染物降解",
        "default_half_life_days": {
            "Pb": 3650.0,
            "Cd": 1825.0,
            "Cr": 730.0,
            "Cu": 1095.0,
            "Zn": 1460.0,
            "Hg": 2920.0,
            "As": 1095.0,
            "Ni": 1095.0,
        },
        "cost_per_m3": 10.0,
        "duration_days": 3650,
    },
    "bioremediation": {
        "name": "生物修复",
        "description": "添加微生物和营养物促进生物降解",
        "default_half_life_days": {
            "Pb": 730.0,
            "Cd": 365.0,
            "Cr": 180.0,
            "Cu": 365.0,
            "Zn": 365.0,
            "Hg": 730.0,
            "As": 365.0,
            "Ni": 365.0,
        },
        "cost_per_m3": 50.0,
        "duration_days": 730,
    },
    "chemical_immobilization": {
        "name": "化学固定",
        "description": "添加固化剂降低污染物生物有效性",
        "kd_multiplier": 5.0,
        "immobilization_efficiency": 0.8,
        "cost_per_m3": 80.0,
        "duration_days": 90,
    },
    "electrokinetic": {
        "name": "电动修复",
        "description": "利用电场迁移重金属离子",
        "migration_enhancement_factor": 10.0,
        "cost_per_m3": 150.0,
        "duration_days": 180,
    },
    "phytoremediation": {
        "name": "植物提取",
        "description": "利用超富集植物提取土壤重金属",
        "extraction_rate_mg_per_plant_per_day": {
            "Pb": 0.1,
            "Cd": 0.05,
            "Cr": 0.02,
            "Cu": 0.08,
            "Zn": 0.15,
            "Hg": 0.01,
            "As": 0.03,
            "Ni": 0.06,
        },
        "plant_density_per_m2": 4,
        "root_depth_m": 2.0,
        "cost_per_m3": 30.0,
        "duration_days": 1095,
    },
    "permeable_reactive_barrier": {
        "name": "可渗透反应墙",
        "description": "安装PRB拦截并处理污染羽",
        "barrier_position_x": None,
        "removal_efficiency": 0.95,
        "cost_per_m2_barrier": 500.0,
        "duration_days": 3650,
    },
    "soil_washing": {
        "name": "土壤淋洗",
        "description": "使用化学药剂清洗土壤",
        "extraction_efficiency": 0.85,
        "cost_per_m3": 200.0,
        "duration_days": 60,
    },
}


@dataclass
class RemediationConfig:
    technology: str
    name: str
    start_day: float = 0.0
    end_day: float = float("inf")
    zone: Optional[Dict] = None
    parameters: Dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "RemediationConfig":
        tech = d.get("technology", "natural_attenuation")
        return cls(
            technology=tech,
            name=d.get("name", tech),
            start_day=d.get("start_day", 0.0),
            end_day=d.get("end_day", float("inf")),
            zone=d.get("zone"),
            parameters=d.get("parameters", {}),
        )

    def is_active(self, t: float) -> bool:
        return self.start_day <= t < self.end_day


class RemediationEffectModel:
    def __init__(self, remediation_configs: List[RemediationConfig]):
        self.configs = remediation_configs

    def compute_decay_rate(
        self,
        t: float,
        metal: str,
        nz: int,
        ny: int,
        nx: int,
        dz: float,
        dy: float,
        dx: float,
    ) -> np.ndarray:
        """计算空间分布的衰减速率 λ (1/day)"""
        lambda_field = np.zeros((nz, ny, nx))

        for cfg in self.configs:
            if not cfg.is_active(t):
                continue

            tech_defaults = REMEDIATION_TECHNOLOGIES.get(cfg.technology, {})
            zone_mask = self._compute_zone_mask(
                cfg.zone, nz, ny, nx, dz, dy, dx
            )

            if cfg.technology in ("natural_attenuation", "bioremediation"):
                half_lives = tech_defaults.get("default_half_life_days", {})
                hl = half_lives.get(metal, 365.0)
                hl = cfg.parameters.get("half_life_days", hl)
                lambda_val = np.log(2) / hl
                lambda_field[zone_mask] += lambda_val

            elif cfg.technology == "phytoremediation":
                lambda_field[zone_mask] += self._compute_phytoremediation_lambda(
                    cfg, metal, zone_mask, dz, dy, dx
                )

        return lambda_field

    def compute_kd_multiplier(
        self,
        t: float,
        nz: int,
        ny: int,
        nx: int,
        dz: float,
        dy: float,
        dx: float,
    ) -> np.ndarray:
        """计算化学固定导致的Kd倍数"""
        multiplier = np.ones((nz, ny, nx))

        for cfg in self.configs:
            if not cfg.is_active(t):
                continue
            if cfg.technology == "chemical_immobilization":
                tech = REMEDIATION_TECHNOLOGIES["chemical_immobilization"]
                kd_mult = cfg.parameters.get("kd_multiplier", tech.get("kd_multiplier", 5.0))
                zone_mask = self._compute_zone_mask(
                    cfg.zone, nz, ny, nx, dz, dy, dx
                )
                multiplier[zone_mask] *= kd_mult

        return multiplier

    def compute_velocity_modifier(
        self,
        t: float,
        nz: int,
        ny: int,
        nx: int,
        dz: float,
        dy: float,
        dx: float,
    ) -> np.ndarray:
        """计算电动修复等导致的速度增强因子"""
        modifier = np.ones((nz, ny, nx))

        for cfg in self.configs:
            if not cfg.is_active(t):
                continue
            if cfg.technology == "electrokinetic":
                tech = REMEDIATION_TECHNOLOGIES["electrokinetic"]
                factor = cfg.parameters.get(
                    "migration_enhancement_factor",
                    tech.get("migration_enhancement_factor", 10.0),
                )
                zone_mask = self._compute_zone_mask(
                    cfg.zone, nz, ny, nx, dz, dy, dx
                )
                modifier[zone_mask] *= factor

        return modifier

    def apply_prb(
        self,
        C: np.ndarray,
        t: float,
        nz: int,
        ny: int,
        nx: int,
        dx: float,
    ) -> np.ndarray:
        """应用可渗透反应墙效果"""
        C_new = C.copy()

        for cfg in self.configs:
            if not cfg.is_active(t):
                continue
            if cfg.technology == "permeable_reactive_barrier":
                tech = REMEDIATION_TECHNOLOGIES["permeable_reactive_barrier"]
                efficiency = cfg.parameters.get(
                    "removal_efficiency", tech.get("removal_efficiency", 0.95)
                )
                barrier_x = cfg.parameters.get("barrier_position_x", nx // 2)
                barrier_x_idx = int(barrier_x / dx) if dx > 0 else nx // 2
                barrier_x_idx = max(0, min(nx - 1, barrier_x_idx))
                C_new[:, :, barrier_x_idx] *= (1.0 - efficiency)

        return C_new

    def apply_soil_washing(
        self,
        C: np.ndarray,
        t: float,
        dt: float,
        nz: int,
        ny: int,
        nx: int,
        dz: float,
        dy: float,
        dx: float,
    ) -> np.ndarray:
        """应用土壤淋洗效果（瞬时大去除率）"""
        C_new = C.copy()

        for cfg in self.configs:
            if not cfg.is_active(t):
                continue
            if cfg.technology == "soil_washing":
                tech = REMEDIATION_TECHNOLOGIES["soil_washing"]
                efficiency = cfg.parameters.get(
                    "extraction_efficiency", tech.get("extraction_efficiency", 0.85)
                )
                zone_mask = self._compute_zone_mask(
                    cfg.zone, nz, ny, nx, dz, dy, dx
                )
                daily_rate = efficiency / tech.get("duration_days", 60)
                C_new[zone_mask] *= (1.0 - daily_rate * dt)

        return np.maximum(C_new, 0.0)

    def _compute_zone_mask(
        self,
        zone: Optional[Dict],
        nz: int,
        ny: int,
        nx: int,
        dz: float,
        dy: float,
        dx: float,
    ) -> np.ndarray:
        mask = np.ones((nz, ny, nx), dtype=bool)
        if not zone:
            return mask

        z_min = int(zone.get("z_min", 0) / dz) if dz > 0 else 0
        z_max = int(zone.get("z_max", nz * dz) / dz) if dz > 0 else nz
        y_min = int(zone.get("y_min", 0) / dy) if dy > 0 else 0
        y_max = int(zone.get("y_max", ny * dy) / dy) if dy > 0 else ny
        x_min = int(zone.get("x_min", 0) / dx) if dx > 0 else 0
        x_max = int(zone.get("x_max", nx * dx) / dx) if dx > 0 else nx

        z_min = max(0, min(nz, z_min))
        z_max = max(0, min(nz, z_max))
        y_min = max(0, min(ny, y_min))
        y_max = max(0, min(ny, y_max))
        x_min = max(0, min(nx, x_min))
        x_max = max(0, min(nx, x_max))

        mask[:, :, :] = False
        mask[z_min:z_max, y_min:y_max, x_min:x_max] = True
        return mask

    def _compute_phytoremediation_lambda(
        self,
        cfg: RemediationConfig,
        metal: str,
        zone_mask: np.ndarray,
        dz: float,
        dy: float,
        dx: float,
    ) -> float:
        tech = REMEDIATION_TECHNOLOGIES["phytoremediation"]
        default_rates = tech.get("extraction_rate_mg_per_plant_per_day", {})
        rate_per_plant = cfg.parameters.get(
            "extraction_rate", default_rates.get(metal, 0.05)
        )
        density = cfg.parameters.get(
            "plant_density", tech.get("plant_density_per_m2", 4)
        )
        root_depth = cfg.parameters.get(
            "root_depth_m", tech.get("root_depth_m", 2.0)
        )
        soil_volume_per_m2 = root_depth * 1.0 * 1.0
        total_extraction_per_day = rate_per_plant * density
        lambda_val = total_extraction_per_day / (soil_volume_per_m2 * 1000)
        return max(0.0, lambda_val)

    def estimate_cost(
        self,
        volume_m3: float,
    ) -> Dict[str, float]:
        total_cost = 0.0
        breakdown = {}

        for cfg in self.configs:
            tech = REMEDIATION_TECHNOLOGIES.get(cfg.technology, {})
            cost_per_m3 = tech.get("cost_per_m3", 0)

            zone_volume = volume_m3
            if cfg.zone:
                volume_factor = 0.3
                zone_volume = volume_m3 * volume_factor

            if cfg.technology == "permeable_reactive_barrier":
                cost_per_m2 = tech.get("cost_per_m2_barrier", 500)
                cost = cost_per_m2 * 10.0
            else:
                cost = cost_per_m3 * zone_volume

            total_cost += cost
            breakdown[cfg.name] = cost

        breakdown["total"] = total_cost
        return breakdown
