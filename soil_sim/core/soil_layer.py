"""土层结构与参数建模模块"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class SoilLayer:
    name: str
    top_depth: float
    bottom_depth: float
    porosity: float
    bulk_density: float
    hydraulic_conductivity: float
    longitudinal_dispersivity: float
    transverse_dispersivity: float
    organic_matter_content: float
    ph: float
    kd: Optional[Dict[str, float]] = None

    def __post_init__(self):
        if self.kd is None:
            self.kd = {}
        if self.bottom_depth <= self.top_depth:
            raise ValueError(
                f"土层 '{self.name}' 底部深度({self.bottom_depth})必须大于顶部深度({self.top_depth})"
            )
        if not 0 < self.porosity <= 1:
            raise ValueError(f"孔隙率必须在(0,1]范围内，当前值: {self.porosity}")

    @property
    def thickness(self) -> float:
        return self.bottom_depth - self.top_depth

    def retardation_factor(self, metal: str) -> float:
        if metal in self.kd and self.kd[metal] > 0:
            return 1.0 + self.bulk_density * self.kd[metal] / self.porosity
        kd_default = self._estimate_kd(metal)
        return 1.0 + self.bulk_density * kd_default / self.porosity

    def _estimate_kd(self, metal: str) -> float:
        base_kd = {
            "Pb": 0.10,
            "Cd": 0.05,
            "Cr": 0.08,
            "Cu": 0.06,
            "Zn": 0.04,
            "Hg": 0.12,
            "As": 0.09,
            "Ni": 0.05,
        }
        kd = base_kd.get(metal, 0.05)
        om_factor = 1.0 + 2.0 * self.organic_matter_content
        ph_factor = 1.0 + 0.1 * max(0, self.ph - 7.0)
        return kd * om_factor * ph_factor


@dataclass
class SoilProfile:
    layers: List[SoilLayer] = field(default_factory=list)
    domain_width: float = 100.0
    domain_length: float = 100.0

    def add_layer(self, layer: SoilLayer):
        if self.layers and layer.top_depth != self.layers[-1].bottom_depth:
            raise ValueError(
                f"新土层顶部深度({layer.top_depth})应等于上一土层底部深度({self.layers[-1].bottom_depth})"
            )
        self.layers.append(layer)

    @property
    def total_depth(self) -> float:
        if not self.layers:
            return 0.0
        return self.layers[-1].bottom_depth

    def get_layer_at_depth(self, depth: float) -> SoilLayer:
        for layer in self.layers:
            if layer.top_depth <= depth < layer.bottom_depth:
                return layer
        if depth == self.layers[-1].bottom_depth:
            return self.layers[-1]
        raise ValueError(f"深度 {depth}m 不在任何土层范围内")

    def build_property_arrays(
        self, nz: int, ny: int, nx: int
    ) -> Dict[str, np.ndarray]:
        dz = self.total_depth / nz
        porosity = np.zeros((nz, ny, nx))
        bulk_density = np.zeros((nz, ny, nx))
        hyd_cond = np.zeros((nz, ny, nx))
        long_disp = np.zeros((nz, ny, nx))
        trans_disp = np.zeros((nz, ny, nx))
        om_content = np.zeros((nz, ny, nx))
        ph = np.zeros((nz, ny, nx))

        for k in range(nz):
            depth = (k + 0.5) * dz
            layer = self.get_layer_at_depth(depth)
            porosity[k, :, :] = layer.porosity
            bulk_density[k, :, :] = layer.bulk_density
            hyd_cond[k, :, :] = layer.hydraulic_conductivity
            long_disp[k, :, :] = layer.longitudinal_dispersivity
            trans_disp[k, :, :] = layer.transverse_dispersivity
            om_content[k, :, :] = layer.organic_matter_content
            ph[k, :, :] = layer.ph

        return {
            "porosity": porosity,
            "bulk_density": bulk_density,
            "hydraulic_conductivity": hyd_cond,
            "longitudinal_dispersivity": long_disp,
            "transverse_dispersivity": trans_disp,
            "organic_matter_content": om_content,
            "ph": ph,
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "SoilProfile":
        profile = cls(
            domain_width=cfg.get("domain_width", 100.0),
            domain_length=cfg.get("domain_length", 100.0),
        )
        for lc in cfg.get("layers", []):
            layer = SoilLayer(
                name=lc["name"],
                top_depth=lc["top_depth"],
                bottom_depth=lc["bottom_depth"],
                porosity=lc["porosity"],
                bulk_density=lc["bulk_density"],
                hydraulic_conductivity=lc["hydraulic_conductivity"],
                longitudinal_dispersivity=lc.get("longitudinal_dispersivity", 0.5),
                transverse_dispersivity=lc.get("transverse_dispersivity", 0.05),
                organic_matter_content=lc.get("organic_matter_content", 0.01),
                ph=lc.get("ph", 7.0),
                kd=lc.get("kd"),
            )
            profile.add_layer(layer)
        return profile
