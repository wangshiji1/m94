"""重金属富集计算模块

计算内容:
- 富集因子(EF): EF = (C_sample / C_background) / (Fe_sample / Fe_background)
- 地质累积指数(Igeo): Igeo = log2(C_sample / (1.5 * C_background))
- 潜在生态危害指数(RI)
- 污染程度(CD)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


HEAVY_METAL_BACKGROUNDS = {
    "Pb": 26.0,
    "Cd": 0.097,
    "Cr": 61.0,
    "Cu": 22.6,
    "Zn": 74.2,
    "Hg": 0.04,
    "As": 11.2,
    "Ni": 26.9,
}

TOXIC_RESPONSE_FACTORS = {
    "Pb": 5,
    "Cd": 30,
    "Cr": 2,
    "Cu": 5,
    "Zn": 1,
    "Hg": 40,
    "As": 10,
    "Ni": 5,
}

EF_CLASSIFICATION = [
    (1, "无富集"),
    (2, "轻微富集"),
    (5, "中度富集"),
    (20, "显著富集"),
    (40, "强烈富集"),
    (float("inf"), "极强富集"),
]

IGEO_CLASSIFICATION = [
    (0, "无污染"),
    (1, "轻度污染"),
    (2, "偏中度污染"),
    (3, "中度污染"),
    (4, "偏重污染"),
    (5, "重污染"),
    (float("inf"), "严重污染"),
]


@dataclass
class EnrichmentResult:
    metal: str
    enrichment_factor: np.ndarray
    geoaccumulation_index: np.ndarray
    contamination_degree: float
    ecological_risk: float
    ef_class: str
    igeo_class: str
    mean_concentration: float
    max_concentration: float
    background_value: float


class EnrichmentCalculator:
    def __init__(
        self,
        background_values: Optional[Dict[str, float]] = None,
        toxic_response_factors: Optional[Dict[str, float]] = None,
    ):
        self.backgrounds = background_values or HEAVY_METAL_BACKGROUNDS
        self.toxic_factors = toxic_response_factors or TOXIC_RESPONSE_FACTORS

    def compute_enrichment_factor(
        self,
        concentration: np.ndarray,
        metal: str,
        fe_concentration: Optional[np.ndarray] = None,
        fe_background: float = 33400.0,
    ) -> np.ndarray:
        bg = self.backgrounds.get(metal, 1.0)
        if bg <= 0:
            bg = 1.0
        if fe_concentration is not None:
            ef = (concentration / bg) / (fe_concentration / fe_background + 1e-30)
        else:
            ef = concentration / bg
        return ef

    def compute_geoaccumulation_index(
        self,
        concentration: np.ndarray,
        metal: str,
    ) -> np.ndarray:
        bg = self.backgrounds.get(metal, 1.0)
        if bg <= 0:
            bg = 1.0
        igeo = np.log2(concentration / (1.5 * bg) + 1e-30)
        return igeo

    def compute_contamination_degree(
        self,
        concentration: np.ndarray,
        metal: str,
    ) -> float:
        bg = self.backgrounds.get(metal, 1.0)
        if bg <= 0:
            bg = 1.0
        mean_c = np.mean(concentration)
        cf = mean_c / bg
        return float(cf)

    def compute_ecological_risk(
        self,
        concentration: np.ndarray,
        metal: str,
    ) -> float:
        bg = self.backgrounds.get(metal, 1.0)
        if bg <= 0:
            bg = 1.0
        mean_c = np.mean(concentration)
        cf = mean_c / bg
        tr = self.toxic_factors.get(metal, 5)
        er = tr * cf
        return float(er)

    @staticmethod
    def classify_ef(ef_value: float) -> str:
        for threshold, label in EF_CLASSIFICATION:
            if ef_value < threshold:
                return label
        return "极强富集"

    @staticmethod
    def classify_igeo(igeo_value: float) -> str:
        for threshold, label in IGEO_CLASSIFICATION:
            if igeo_value < threshold:
                return label
        return "严重污染"

    def analyze(
        self,
        concentration: np.ndarray,
        metal: str,
        fe_concentration: Optional[np.ndarray] = None,
    ) -> EnrichmentResult:
        ef = self.compute_enrichment_factor(concentration, metal, fe_concentration)
        igeo = self.compute_geoaccumulation_index(concentration, metal)
        cd = self.compute_contamination_degree(concentration, metal)
        ri = self.compute_ecological_risk(concentration, metal)

        mean_ef = float(np.mean(ef))
        mean_igeo = float(np.mean(igeo))

        return EnrichmentResult(
            metal=metal,
            enrichment_factor=ef,
            geoaccumulation_index=igeo,
            contamination_degree=cd,
            ecological_risk=ri,
            ef_class=self.classify_ef(mean_ef),
            igeo_class=self.classify_igeo(mean_igeo),
            mean_concentration=float(np.mean(concentration)),
            max_concentration=float(np.max(concentration)),
            background_value=self.backgrounds.get(metal, 0),
        )

    def multi_metal_analysis(
        self,
        concentrations: Dict[str, np.ndarray],
        fe_concentration: Optional[np.ndarray] = None,
    ) -> Tuple[List[EnrichmentResult], float]:
        results = []
        total_ri = 0.0
        total_cd = 0.0

        for metal, conc in concentrations.items():
            result = self.analyze(conc, metal, fe_concentration)
            results.append(result)
            total_ri += result.ecological_risk
            total_cd += result.contamination_degree

        return results, total_ri
