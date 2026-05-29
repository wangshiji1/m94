"""配置模板管理模块

功能:
- 保存常用试验参数为模板
- 加载已保存的模板
- 管理模板列表
- 模板导入/导出
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


TEMPLATE_CATEGORIES = {
    "site_type": [
        "industrial_site",
        "agricultural_land",
        "mining_area",
        "residential_area",
        "gas_station",
        "landfill",
    ],
    "metal_type": [
        "lead_contamination",
        "cadmium_contamination",
        "chromium_contamination",
        "mixed_heavy_metals",
    ],
    "remediation": [
        "natural_attenuation",
        "bioremediation",
        "chemical_immobilization",
        "phytoremediation",
        "permeable_reactive_barrier",
    ],
}


@dataclass
class ConfigTemplate:
    name: str
    category: str
    description: str
    author: str = ""
    created_at: str = ""
    version: str = "1.0"
    soil_profile: Dict = field(default_factory=dict)
    simulation: Dict = field(default_factory=dict)
    initial_conditions: Dict = field(default_factory=dict)
    remediation: List[Dict] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "author": self.author,
            "created_at": self.created_at,
            "version": self.version,
            "tags": self.tags,
            "soil_profile": self.soil_profile,
            "simulation": self.simulation,
            "initial_conditions": self.initial_conditions,
            "remediation": self.remediation,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "ConfigTemplate":
        return cls(
            name=d["name"],
            category=d["category"],
            description=d["description"],
            author=d.get("author", ""),
            created_at=d.get("created_at", ""),
            version=d.get("version", "1.0"),
            tags=d.get("tags", []),
            soil_profile=d.get("soil_profile", {}),
            simulation=d.get("simulation", {}),
            initial_conditions=d.get("initial_conditions", {}),
            remediation=d.get("remediation", []),
        )


class TemplateManager:
    def __init__(self, template_dir: str = "./templates"):
        self.template_dir = Path(template_dir)
        self.template_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, ConfigTemplate] = {}
        self._load_all()

    def _load_all(self):
        for f in self.template_dir.glob("*.json"):
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                    template = ConfigTemplate.from_dict(data)
                    self._cache[template.name] = template
            except Exception:
                continue

    def list_templates(self, category: Optional[str] = None) -> List[str]:
        names = sorted(self._cache.keys())
        if category:
            return [n for n in names if self._cache[n].category == category]
        return names

    def get_template(self, name: str) -> Optional[ConfigTemplate]:
        return self._cache.get(name)

    def save_template(
        self,
        name: str,
        category: str,
        description: str,
        config: Dict,
        author: str = "",
        tags: Optional[List[str]] = None,
        overwrite: bool = False,
    ) -> bool:
        if not overwrite and name in self._cache:
            return False

        template = ConfigTemplate(
            name=name,
            category=category,
            description=description,
            author=author,
            tags=tags or [],
            soil_profile=config.get("soil_profile", {}),
            simulation=config.get("simulation", {}),
            initial_conditions=config.get("initial_conditions", {}),
            remediation=config.get("remediation", []),
        )

        filepath = self.template_dir / f"{name}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(template.to_dict(), f, ensure_ascii=False, indent=2)

        self._cache[name] = template
        return True

    def delete_template(self, name: str) -> bool:
        if name not in self._cache:
            return False
        filepath = self.template_dir / f"{name}.json"
        if filepath.exists():
            filepath.unlink()
        del self._cache[name]
        return True

    def apply_template(self, name: str, base_config: Optional[Dict] = None) -> Dict:
        template = self.get_template(name)
        if not template:
            return base_config or {}

        config = base_config.copy() if base_config else {}

        if template.soil_profile:
            if "soil_profile" not in config:
                config["soil_profile"] = {}
            config["soil_profile"].update(template.soil_profile)

        if template.simulation:
            if "simulation" not in config:
                config["simulation"] = {}
            config["simulation"].update(template.simulation)

        if template.initial_conditions:
            if "initial_conditions" not in config:
                config["initial_conditions"] = {}
            config["initial_conditions"].update(template.initial_conditions)

        if template.remediation:
            config["remediation"] = list(template.remediation)

        return config

    def export_template(self, name: str, output_path: str) -> bool:
        template = self.get_template(name)
        if not template:
            return False
        src = self.template_dir / f"{name}.json"
        dst = Path(output_path)
        if not dst.parent.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True

    def import_template(self, file_path: str, overwrite: bool = False) -> bool:
        src = Path(file_path)
        if not src.exists():
            return False
        try:
            with open(src, "r", encoding="utf-8") as f:
                data = json.load(f)
            template = ConfigTemplate.from_dict(data)
            return self.save_template(
                name=template.name,
                category=template.category,
                description=template.description,
                config={},
                author=template.author,
                tags=template.tags,
                overwrite=overwrite,
            )
        except Exception:
            return False


BUILTIN_TEMPLATES = [
    {
        "name": "industrial_site_pb",
        "category": "industrial_site",
        "description": "工业场地铅污染标准仿真模板",
        "author": "Builtin",
        "tags": ["industrial", "Pb", "contamination"],
        "soil_profile": {
            "domain_width": 50.0,
            "domain_length": 50.0,
            "layers": [
                {
                    "name": "Fill", "top_depth": 0.0, "bottom_depth": 2.0,
                    "porosity": 0.40, "bulk_density": 1400.0,
                    "hydraulic_conductivity": 0.3,
                    "longitudinal_dispersivity": 0.5,
                    "transverse_dispersivity": 0.05,
                    "organic_matter_content": 0.02,
                    "ph": 7.0,
                    "kd": {"Pb": 0.10},
                },
                {
                    "name": "Native Soil", "top_depth": 2.0, "bottom_depth": 6.0,
                    "porosity": 0.35, "bulk_density": 1550.0,
                    "hydraulic_conductivity": 0.15,
                    "longitudinal_dispersivity": 0.3,
                    "transverse_dispersivity": 0.03,
                    "organic_matter_content": 0.01,
                    "ph": 7.2,
                    "kd": {"Pb": 0.08},
                },
            ],
        },
        "simulation": {
            "metals": ["Pb"],
            "nz": 30, "ny": 25, "nx": 25,
            "total_time": 365.0,
            "dt": 0.1,
            "precipitation_rate": 1000.0,
            "infiltration_coefficient": 0.3,
            "gw_gradient": [0.01, 0.005, -0.02],
        },
        "initial_conditions": {
            "default": {
                "uniform_concentration": 0.0,
                "point_sources": [
                    {"x": 12, "y": 12, "z": 2, "concentration": 500.0, "radius": 3},
                ],
            },
        },
    },
    {
        "name": "agricultural_cd",
        "category": "agricultural_land",
        "description": "农田镉污染标准仿真模板",
        "author": "Builtin",
        "tags": ["agriculture", "Cd", "contamination"],
        "soil_profile": {
            "domain_width": 100.0,
            "domain_length": 100.0,
            "layers": [
                {
                    "name": "Plow Layer", "top_depth": 0.0, "bottom_depth": 0.3,
                    "porosity": 0.45, "bulk_density": 1300.0,
                    "hydraulic_conductivity": 0.8,
                    "longitudinal_dispersivity": 0.6,
                    "transverse_dispersivity": 0.06,
                    "organic_matter_content": 0.03,
                    "ph": 6.5,
                    "kd": {"Cd": 0.05},
                },
                {
                    "name": "Subsoil", "top_depth": 0.3, "bottom_depth": 3.0,
                    "porosity": 0.42, "bulk_density": 1350.0,
                    "hydraulic_conductivity": 0.5,
                    "longitudinal_dispersivity": 0.4,
                    "transverse_dispersivity": 0.04,
                    "organic_matter_content": 0.02,
                    "ph": 6.8,
                    "kd": {"Cd": 0.04},
                },
            ],
        },
        "simulation": {
            "metals": ["Cd"],
            "nz": 20, "ny": 30, "nx": 30,
            "total_time": 730.0,
            "dt": 0.2,
            "precipitation_rate": 1200.0,
            "infiltration_coefficient": 0.5,
            "gw_gradient": [0.005, 0.003, -0.01],
        },
        "initial_conditions": {
            "default": {
                "uniform_concentration": 10.0,
            },
        },
    },
    {
        "name": "bioremediation_scheme",
        "category": "remediation",
        "description": "生物修复治理方案模板",
        "author": "Builtin",
        "tags": ["remediation", "bioremediation", "treatment"],
        "remediation": [
            {
                "technology": "bioremediation",
                "name": "微生物修复",
                "start_day": 0.0,
                "end_day": 365.0,
                "parameters": {
                    "half_life_days": 180.0,
                },
            },
        ],
    },
    {
        "name": "chemical_fixation_scheme",
        "category": "remediation",
        "description": "化学固定治理方案模板",
        "author": "Builtin",
        "tags": ["remediation", "chemical_immobilization", "treatment"],
        "remediation": [
            {
                "technology": "chemical_immobilization",
                "name": "化学固定",
                "start_day": 0.0,
                "end_day": 90.0,
                "zone": {"z_min": 0.0, "z_max": 3.0},
                "parameters": {
                    "kd_multiplier": 5.0,
                },
            },
        ],
    },
    {
        "name": "phytoremediation_scheme",
        "category": "remediation",
        "description": "植物提取治理方案模板",
        "author": "Builtin",
        "tags": ["remediation", "phytoremediation", "treatment"],
        "remediation": [
            {
                "technology": "phytoremediation",
                "name": "植物修复",
                "start_day": 0.0,
                "end_day": 1095.0,
                "zone": {"z_min": 0.0, "z_max": 2.0},
                "parameters": {
                    "extraction_rate": 0.1,
                    "plant_density": 4,
                    "root_depth_m": 2.0,
                },
            },
        ],
    },
]


def initialize_builtin_templates(template_dir: str = "./templates"):
    manager = TemplateManager(template_dir)
    for tpl in BUILTIN_TEMPLATES:
        config = {
            "soil_profile": tpl.get("soil_profile", {}),
            "simulation": tpl.get("simulation", {}),
            "initial_conditions": tpl.get("initial_conditions", {}),
            "remediation": tpl.get("remediation", []),
        }
        manager.save_template(
            name=tpl["name"],
            category=tpl["category"],
            description=tpl["description"],
            config=config,
            author=tpl["author"],
            tags=tpl["tags"],
            overwrite=False,
        )
    return manager
