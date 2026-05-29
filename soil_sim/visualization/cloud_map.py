"""浓度分布云图生成器

生成:
- 二维截面浓度云图(水平/垂直)
- 三维等值面图
- 时序动画帧
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib import cm

    _cn_fonts = [
        "SimHei", "Microsoft YaHei", "STSong", "WenQuanYi Micro Hei",
        "Noto Sans CJK SC", "Arial Unicode MS",
    ]
    _available = set(matplotlib.font_manager.findSystemFonts())
    for _fn in matplotlib.font_manager.fontManager.ttflist:
        if _fn.name in _cn_fonts:
            plt.rcParams["font.sans-serif"] = [_fn.name] + plt.rcParams.get("font.sans-serif", [])
            plt.rcParams["axes.unicode_minus"] = False
            break

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class CloudMapGenerator:
    def __init__(self, output_dir: str = "./output/cloud_maps", dpi: int = 150):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    def plot_horizontal_slice(
        self,
        concentration: np.ndarray,
        layer_index: int,
        dx: float,
        dy: float,
        title: str = "",
        metal: str = "",
        cmap: str = "jet",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        filename: Optional[str] = None,
    ) -> str:
        if not HAS_MPL:
            return ""

        nz, ny, nx = concentration.shape
        data = concentration[layer_index, :, :]

        fig, ax = plt.subplots(figsize=(10, 8))
        x_extent = nx * dx
        y_extent = ny * dy

        if vmin is None:
            vmin = 0
        if vmax is None:
            vmax = float(np.max(data)) if np.max(data) > 0 else 1.0

        im = ax.imshow(
            data,
            extent=[0, x_extent, 0, y_extent],
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )

        depth = layer_index * (nz and concentration.shape[0] > 0 and dx > 0 and 1 or 1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(f"{metal} 浓度 (mg/kg)", fontsize=11)

        ax.set_xlabel("X 方向 (m)", fontsize=11)
        ax.set_ylabel("Y 方向 (m)", fontsize=11)
        ax.set_title(title or f"{metal} 浓度分布 - 水平截面 (层 {layer_index})", fontsize=13)

        fname = filename or f"horizontal_layer{layer_index}_{metal}.png"
        filepath = self.output_dir / fname
        fig.savefig(str(filepath), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return str(filepath)

    def plot_vertical_slice(
        self,
        concentration: np.ndarray,
        slice_index: int,
        dz: float,
        dx: float,
        slice_direction: str = "y",
        title: str = "",
        metal: str = "",
        cmap: str = "jet",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        filename: Optional[str] = None,
    ) -> str:
        if not HAS_MPL:
            return ""

        nz, ny, nx = concentration.shape

        if slice_direction == "y":
            data = concentration[:, slice_index, :].T
            x_extent = nx * dx
            z_extent = nz * dz
            xlabel = "X 方向 (m)"
        else:
            data = concentration[:, :, slice_index].T
            x_extent = ny * dx
            z_extent = nz * dz
            xlabel = "Y 方向 (m)"

        fig, ax = plt.subplots(figsize=(10, 8))

        if vmin is None:
            vmin = 0
        if vmax is None:
            vmax = float(np.max(data)) if np.max(data) > 0 else 1.0

        im = ax.imshow(
            data,
            extent=[0, x_extent, 0, z_extent],
            origin="lower",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
        )

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(f"{metal} 浓度 (mg/kg)", fontsize=11)

        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("深度 Z (m)", fontsize=11)
        dir_label = "Y" if slice_direction == "y" else "X"
        ax.set_title(
            title or f"{metal} 浓度分布 - 垂直截面 ({dir_label}={slice_index})",
            fontsize=13,
        )

        fname = filename or f"vertical_{slice_direction}{slice_index}_{metal}.png"
        filepath = self.output_dir / fname
        fig.savefig(str(filepath), dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return str(filepath)

    def plot_cross_sections(
        self,
        concentration: np.ndarray,
        cell_sizes: Tuple[float, float, float],
        metal: str = "Pb",
        title_prefix: str = "",
    ) -> Dict[str, str]:
        dz, dy, dx = cell_sizes
        nz, ny, nx = concentration.shape
        output_files = {}

        mid_z = nz // 2
        mid_y = ny // 2
        mid_x = nx // 2

        f1 = self.plot_horizontal_slice(
            concentration, mid_z, dx, dy,
            metal=metal,
            title=f"{title_prefix}{metal} 浓度分布 - 水平截面 (深度层 {mid_z})",
        )
        if f1:
            output_files["horizontal"] = f1

        f2 = self.plot_vertical_slice(
            concentration, mid_y, dz, dx,
            slice_direction="y",
            metal=metal,
            title=f"{title_prefix}{metal} 浓度分布 - Y方向垂直截面",
        )
        if f2:
            output_files["vertical_y"] = f2

        f3 = self.plot_vertical_slice(
            concentration, mid_x, dz, dy,
            slice_direction="x",
            metal=metal,
            title=f"{title_prefix}{metal} 浓度分布 - X方向垂直截面",
        )
        if f3:
            output_files["vertical_x"] = f3

        return output_files

    def plot_time_series(
        self,
        snapshots: List[np.ndarray],
        times: List[float],
        cell_sizes: Tuple[float, float, float],
        metal: str = "Pb",
        layer_index: int = 0,
        max_frames: int = 20,
    ) -> List[str]:
        if not HAS_MPL:
            return []

        dz, dy, dx = cell_sizes
        nz, ny, nx = snapshots[0].shape
        step = max(1, len(snapshots) // max_frames)

        all_max = max(np.max(s) for s in snapshots)
        if all_max <= 0:
            all_max = 1.0

        files = []
        for idx in range(0, len(snapshots), step):
            f = self.plot_horizontal_slice(
                snapshots[idx],
                layer_index,
                dx,
                dy,
                metal=metal,
                title=f"{metal} 浓度分布 t={times[idx]:.1f}d",
                vmin=0,
                vmax=all_max,
                filename=f"timestep_{idx:04d}_{metal}.png",
            )
            if f:
                files.append(f)

        return files

    def generate_all_cloud_maps(
        self,
        concentration: np.ndarray,
        snapshots: List[np.ndarray],
        times: List[float],
        cell_sizes: Tuple[float, float, float],
        metal: str = "Pb",
        task_name: str = "",
    ) -> Dict[str, str]:
        prefix = f"[{task_name}] " if task_name else ""
        results = {}

        section_maps = self.plot_cross_sections(
            concentration, cell_sizes, metal=metal, title_prefix=prefix
        )
        results.update(section_maps)

        ts_files = self.plot_time_series(
            snapshots, times, cell_sizes, metal=metal, max_frames=12
        )
        if ts_files:
            results["time_series_frames"] = str(self.output_dir)

        return results
