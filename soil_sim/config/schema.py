"""配置文件解析与验证

支持 YAML/JSON 格式配置文件，包含:
- 土层结构参数
- 重金属初始浓度
- 降水参数
- 地下水渗流参数
- 仿真控制参数
- 对比试验参数
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


REQUIRED_TOP_KEYS = ["soil_profile", "simulation"]

REQUIRED_LAYER_KEYS = [
    "name", "top_depth", "bottom_depth", "porosity",
    "bulk_density", "hydraulic_conductivity",
]

REQUIRED_SIM_KEYS = ["metals", "total_time"]

DEFAULT_SIM = {
    "nz": 50,
    "ny": 40,
    "nx": 40,
    "dt": 0.1,
    "save_interval": 10,
    "precipitation_rate": 1000.0,
    "gw_gradient": [0.01, 0.005, -0.02],
    "infiltration_coefficient": 0.3,
    "bc_type": "zero_gradient",
    "bc_value": 0.0,
}


def load_config(filepath: str) -> Dict:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {filepath}")

    suffix = path.suffix.lower()
    with open(path, "r", encoding="utf-8") as f:
        if suffix in (".yaml", ".yml"):
            if not HAS_YAML:
                raise ImportError("需安装 PyYAML 以解析 YAML 配置: pip install pyyaml")
            config = yaml.safe_load(f)
        elif suffix == ".json":
            config = json.load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {suffix}，请使用 .yaml/.yml/.json")

    validate_config(config)
    config = _apply_defaults(config)
    return config


def validate_config(config: Dict) -> List[str]:
    errors = []

    for key in REQUIRED_TOP_KEYS:
        if key not in config:
            errors.append(f"缺少顶层配置项: '{key}'")

    if "soil_profile" in config:
        sp = config["soil_profile"]
        if "layers" not in sp or not sp["layers"]:
            errors.append("soil_profile 中必须包含至少一个 layers 定义")
        else:
            for i, layer in enumerate(sp["layers"]):
                for lk in REQUIRED_LAYER_KEYS:
                    if lk not in layer:
                        errors.append(f"土层 {i} 缺少必填参数: '{lk}'")
                if "porosity" in layer and not 0 < layer["porosity"] <= 1:
                    errors.append(f"土层 {i} 孔隙率须在(0,1]范围内")
                if "top_depth" in layer and "bottom_depth" in layer:
                    if layer["bottom_depth"] <= layer["top_depth"]:
                        errors.append(f"土层 {i} 底部深度须大于顶部深度")

    if "simulation" in config:
        sim = config["simulation"]
        for sk in REQUIRED_SIM_KEYS:
            if sk not in sim:
                errors.append(f"simulation 中缺少必填参数: '{sk}'")
        if "total_time" in sim and sim["total_time"] <= 0:
            errors.append("仿真总时长必须大于0")
        if "dt" in sim and sim["dt"] <= 0:
            errors.append("时间步长必须大于0")

    if errors:
        raise ValueError("配置验证失败:\n" + "\n".join(f"  - {e}" for e in errors))

    return errors


def _apply_defaults(config: Dict) -> Dict:
    sim = config.get("simulation", {})
    for k, v in DEFAULT_SIM.items():
        sim.setdefault(k, v)
    config["simulation"] = sim

    sp = config.get("soil_profile", {})
    sp.setdefault("domain_width", 100.0)
    sp.setdefault("domain_length", 100.0)

    for layer in sp.get("layers", []):
        layer.setdefault("longitudinal_dispersivity", 0.5)
        layer.setdefault("transverse_dispersivity", 0.05)
        layer.setdefault("organic_matter_content", 0.01)
        layer.setdefault("ph", 7.0)

    if "comparisons" in config:
        for comp in config["comparisons"]:
            comp_sim = comp.get("simulation", {})
            for k, v in DEFAULT_SIM.items():
                comp_sim.setdefault(k, v)
            comp["simulation"] = comp_sim

    return config
