"""迁移路径数据导出模块

输出:
- 质心迁移轨迹 (CSV/JSON)
- 峰值浓度路径 (CSV/JSON)
- 总质量变化曲线
- 迁移距离/速率统计
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


class MigrationPathExporter:
    def __init__(self, output_dir: str = "./output/migration"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_centroid_path_csv(
        self, centroid_path: List[Dict], metal: str, task_name: str = ""
    ) -> str:
        filepath = self.output_dir / f"centroid_path_{task_name}_{metal}.csv"
        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["时间(d)", "X(m)", "Y(m)", "Z(m)"])
            for p in centroid_path:
                writer.writerow([f"{p['time']:.2f}", f"{p['x']:.4f}", f"{p['y']:.4f}", f"{p['z']:.4f}"])
        return str(filepath)

    def export_peak_path_csv(
        self, peak_path: List[Dict], metal: str, task_name: str = ""
    ) -> str:
        filepath = self.output_dir / f"peak_path_{task_name}_{metal}.csv"
        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["时间(d)", "X(m)", "Y(m)", "Z(m)", "峰值浓度(mg/kg)"])
            for p in peak_path:
                writer.writerow([
                    f"{p['time']:.2f}",
                    f"{p['x']:.4f}",
                    f"{p['y']:.4f}",
                    f"{p['z']:.4f}",
                    f"{p['peak_concentration']:.6f}",
                ])
        return str(filepath)

    def export_mass_history_csv(
        self, mass_history: List[Dict], metal: str, task_name: str = ""
    ) -> str:
        filepath = self.output_dir / f"mass_history_{task_name}_{metal}.csv"
        with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["时间(d)", "总质量"])
            for m in mass_history:
                writer.writerow([f"{m['time']:.2f}", f"{m['total_mass']:.6f}"])
        return str(filepath)

    def compute_migration_statistics(
        self, centroid_path: List[Dict], total_time: float
    ) -> Dict:
        if len(centroid_path) < 2:
            return {
                "total_migration_distance": 0.0,
                "avg_migration_rate": 0.0,
                "max_depth": 0.0,
                "horizontal_displacement": 0.0,
                "vertical_displacement": 0.0,
            }

        start = centroid_path[0]
        end = centroid_path[-1]

        total_dist = 0.0
        for i in range(1, len(centroid_path)):
            p0 = centroid_path[i - 1]
            p1 = centroid_path[i]
            dist = np.sqrt(
                (p1["x"] - p0["x"]) ** 2
                + (p1["y"] - p0["y"]) ** 2
                + (p1["z"] - p0["z"]) ** 2
            )
            total_dist += dist

        h_disp = np.sqrt((end["x"] - start["x"]) ** 2 + (end["y"] - start["y"]) ** 2)
        v_disp = end["z"] - start["z"]
        max_depth = max(p["z"] for p in centroid_path)

        return {
            "total_migration_distance": float(total_dist),
            "avg_migration_rate": float(total_dist / total_time) if total_time > 0 else 0.0,
            "max_depth": float(max_depth),
            "horizontal_displacement": float(h_disp),
            "vertical_displacement": float(v_disp),
        }

    def export_migration_json(
        self,
        migration_paths: Dict,
        metal: str,
        task_name: str = "",
        total_time: float = 0.0,
    ) -> str:
        stats = self.compute_migration_statistics(
            migration_paths.get("centroid_path", []), total_time
        )
        data = {
            "metal": metal,
            "task_name": task_name,
            "statistics": stats,
            "centroid_path": migration_paths.get("centroid_path", []),
            "peak_path": migration_paths.get("peak_path", []),
            "total_mass_history": migration_paths.get("total_mass_history", []),
        }

        filepath = self.output_dir / f"migration_data_{task_name}_{metal}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        return str(filepath)

    def export_all(
        self,
        migration_paths: Dict,
        metal: str,
        task_name: str = "",
        total_time: float = 0.0,
    ) -> Dict[str, str]:
        results = {}

        centroid = migration_paths.get("centroid_path", [])
        peak = migration_paths.get("peak_path", [])
        mass = migration_paths.get("total_mass_history", [])

        if centroid:
            results["centroid_csv"] = self.export_centroid_path_csv(centroid, metal, task_name)
        if peak:
            results["peak_csv"] = self.export_peak_path_csv(peak, metal, task_name)
        if mass:
            results["mass_csv"] = self.export_mass_history_csv(mass, metal, task_name)

        results["migration_json"] = self.export_migration_json(
            migration_paths, metal, task_name, total_time
        )

        return results
