"""分布式任务调度器

支持:
- 单工况串行演算
- 本地多进程并行(多组对比试验)
- 分布式任务调度(可扩展至多节点)
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
import traceback
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from soil_sim.core.simulation import SimulationConfig, SimulationEngine, SimulationResult
from soil_sim.core.soil_layer import SoilProfile

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    task_id: str
    status: str
    results: List[SimulationResult] = field(default_factory=list)
    error: Optional[str] = None
    elapsed_seconds: float = 0.0

    @property
    def result(self) -> Optional[SimulationResult]:
        if len(self.results) == 1:
            return self.results[0]
        if len(self.results) > 1:
            return self.results[0]
        return None


@dataclass
class Task:
    task_id: str
    config: SimulationConfig
    initial_conditions: Optional[Dict] = None
    priority: int = 0
    group: str = "default"
    max_retries: int = 2


def _run_task_impl(
    task_id: str,
    soil_profile_cfg: dict,
    config: SimulationConfig,
    initial_conditions: Optional[Dict],
) -> TaskResult:
    try:
        soil_profile = SoilProfile.from_config(soil_profile_cfg)
        engine = SimulationEngine(soil_profile=soil_profile)
        results = engine.run(config=config, initial_conditions=initial_conditions)
        elapsed = sum(r.elapsed_seconds for r in results) if results else 0
        return TaskResult(
            task_id=task_id,
            status="completed",
            results=results,
            elapsed_seconds=elapsed,
        )
    except Exception as e:
        return TaskResult(
            task_id=task_id,
            status="failed",
            error=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
        )


def _run_task_with_retry(
    task_id: str,
    soil_profile_cfg: dict,
    config: SimulationConfig,
    initial_conditions: Optional[Dict],
    max_retries: int = 2,
) -> TaskResult:
    last_result = None
    for attempt in range(max_retries + 1):
        result = _run_task_impl(
            task_id, soil_profile_cfg, config, initial_conditions
        )
        if result.status == "completed":
            has_converged = all(r.converged for r in result.results)
            if has_converged or attempt == max_retries:
                return result
            logger.warning(
                f"任务 {task_id} 第 {attempt + 1} 次执行完成但未收敛, "
                f"将重试 (剩余 {max_retries - attempt} 次)"
            )
        last_result = result
        if attempt < max_retries and result.status == "failed":
            logger.warning(
                f"任务 {task_id} 第 {attempt + 1} 次执行失败, "
                f"将重试 (剩余 {max_retries - attempt} 次): {result.error[:200] if result.error else ''}"
            )
            time.sleep(0.5 * (attempt + 1))
    return last_result


class TaskScheduler(ABC):
    @abstractmethod
    def submit(self, task: Task) -> str:
        ...

    @abstractmethod
    def submit_batch(self, tasks: List[Task]) -> List[str]:
        ...

    @abstractmethod
    def wait_all(self, timeout: Optional[float] = None) -> List[TaskResult]:
        ...

    @abstractmethod
    def get_status(self, task_id: str) -> str:
        ...

    @abstractmethod
    def shutdown(self):
        ...


class LocalParallelScheduler(TaskScheduler):
    def __init__(
        self,
        soil_profile: SoilProfile,
        max_workers: Optional[int] = None,
        progress_callback: Optional[Callable] = None,
    ):
        self.soil_profile = soil_profile
        self._soil_cfg = self._profile_to_config(soil_profile)
        self.max_workers = max_workers or os.cpu_count() or 4
        self.progress_callback = progress_callback
        self._tasks: Dict[str, Task] = {}
        self._results: Dict[str, TaskResult] = {}
        self._futures = {}

    @staticmethod
    def _profile_to_config(profile: SoilProfile) -> dict:
        layers = []
        for l in profile.layers:
            ld = {
                "name": l.name,
                "top_depth": l.top_depth,
                "bottom_depth": l.bottom_depth,
                "porosity": l.porosity,
                "bulk_density": l.bulk_density,
                "hydraulic_conductivity": l.hydraulic_conductivity,
                "longitudinal_dispersivity": l.longitudinal_dispersivity,
                "transverse_dispersivity": l.transverse_dispersivity,
                "organic_matter_content": l.organic_matter_content,
                "ph": l.ph,
            }
            if l.kd:
                ld["kd"] = dict(l.kd)
            layers.append(ld)
        return {
            "domain_width": profile.domain_width,
            "domain_length": profile.domain_length,
            "layers": layers,
        }

    def submit(self, task: Task) -> str:
        self._tasks[task.task_id] = task
        return task.task_id

    def submit_batch(self, tasks: List[Task]) -> List[str]:
        ids = []
        for t in tasks:
            ids.append(self.submit(t))
        return ids

    def wait_all(self, timeout: Optional[float] = None) -> List[TaskResult]:
        tasks = sorted(self._tasks.values(), key=lambda t: t.priority, reverse=True)
        results: List[TaskResult] = []

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {}
            for task in tasks:
                future = executor.submit(
                    _run_task_with_retry,
                    task.task_id,
                    self._soil_cfg,
                    task.config,
                    task.initial_conditions,
                    task.max_retries,
                )
                future_map[future] = task.task_id

            for future in as_completed(future_map, timeout=timeout):
                task_id = future_map[future]
                try:
                    result = future.result()
                    self._results[task_id] = result
                    results.append(result)
                    if self.progress_callback:
                        self.progress_callback(task_id, result.status)
                except Exception as e:
                    tr = TaskResult(
                        task_id=task_id,
                        status="failed",
                        error=f"Future exception: {str(e)}",
                    )
                    self._results[task_id] = tr
                    results.append(tr)
                    logger.error(f"任务 {task_id} 执行异常: {e}")

        return results

    def get_status(self, task_id: str) -> str:
        if task_id in self._results:
            return self._results[task_id].status
        if task_id in self._tasks:
            return "pending"
        return "unknown"

    def shutdown(self):
        self._tasks.clear()
        self._results.clear()

    def run_comparison(
        self,
        base_config: SimulationConfig,
        param_variations: List[Dict[str, Any]],
        group: str = "comparison",
    ) -> List[TaskResult]:
        tasks = []
        for idx, variation in enumerate(param_variations):
            cfg_dict = self._config_to_dict(base_config)
            cfg_dict.update(variation)
            cfg_dict["name"] = variation.get("name", f"{group}_{idx}")
            varied_config = SimulationConfig.from_dict(cfg_dict)
            task = Task(
                task_id=f"{group}_{idx}",
                config=varied_config,
                priority=0,
                group=group,
            )
            tasks.append(task)

        self.submit_batch(tasks)
        return self.wait_all()

    @staticmethod
    def _config_to_dict(config: SimulationConfig) -> dict:
        return {
            "name": config.name,
            "metals": list(config.metals),
            "nz": config.nz,
            "ny": config.ny,
            "nx": config.nx,
            "total_time": config.total_time,
            "dt": config.dt,
            "save_interval": config.save_interval,
            "precipitation_rate": config.precipitation_rate,
            "gw_gradient": list(config.gw_gradient),
            "infiltration_coefficient": config.infiltration_coefficient,
            "bc_type": config.bc_type,
            "bc_value": config.bc_value,
            "source_term": config.source_term,
        }


class DistributedScheduler(TaskScheduler):
    def __init__(
        self,
        soil_profile: SoilProfile,
        work_dir: str = "./dist_work",
        max_workers_per_node: int = 4,
        node_list: Optional[List[str]] = None,
    ):
        self.soil_profile = soil_profile
        self._soil_cfg = LocalParallelScheduler._profile_to_config(soil_profile)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers_per_node = max_workers_per_node
        self.node_list = node_list or ["localhost"]
        self._tasks: Dict[str, Task] = {}
        self._results: Dict[str, TaskResult] = {}

    def submit(self, task: Task) -> str:
        self._tasks[task.task_id] = task
        task_file = self.work_dir / f"task_{task.task_id}.json"
        task_data = {
            "task_id": task.task_id,
            "config": LocalParallelScheduler._config_to_dict(task.config),
            "group": task.group,
            "priority": task.priority,
        }
        with open(task_file, "w", encoding="utf-8") as f:
            json.dump(task_data, f, ensure_ascii=False, indent=2)
        return task.task_id

    def submit_batch(self, tasks: List[Task]) -> List[str]:
        ids = []
        for t in tasks:
            ids.append(self.submit(t))
        return ids

    def wait_all(self, timeout: Optional[float] = None) -> List[TaskResult]:
        tasks = sorted(self._tasks.values(), key=lambda t: t.priority, reverse=True)
        n_nodes = len(self.node_list)
        node_task_chunks: Dict[int, List[Task]] = {i: [] for i in range(n_nodes)}

        for idx, task in enumerate(tasks):
            node_idx = idx % n_nodes
            node_task_chunks[node_idx].append(task)

        all_results: List[TaskResult] = []

        if n_nodes == 1 and self.node_list[0] == "localhost":
            for chunk_tasks in node_task_chunks.values():
                if not chunk_tasks:
                    continue
                with ProcessPoolExecutor(max_workers=self.max_workers_per_node) as executor:
                    future_map = {}
                    for task in chunk_tasks:
                        future = executor.submit(
                            _run_task_with_retry,
                            task.task_id,
                            self._soil_cfg,
                            task.config,
                            task.initial_conditions,
                            task.max_retries,
                        )
                        future_map[future] = task.task_id

                    for future in as_completed(future_map, timeout=timeout):
                        task_id = future_map[future]
                        try:
                            result = future.result()
                            self._results[task_id] = result
                            all_results.append(result)
                            self._save_result(result)
                        except Exception as e:
                            tr = TaskResult(
                                task_id=task_id, status="failed",
                                error=f"Future exception: {str(e)}",
                            )
                            self._results[task_id] = tr
                            all_results.append(tr)
        else:
            logger.info(
                f"分布式模式: {n_nodes} 个节点, 每节点 {self.max_workers_per_node} 个工作进程"
            )
            for node_idx, chunk_tasks in node_task_chunks.items():
                for task in chunk_tasks:
                    result = _run_task_with_retry(
                        task.task_id,
                        self._soil_cfg,
                        task.config,
                        task.initial_conditions,
                        task.max_retries,
                    )
                    self._results[task.task_id] = result
                    all_results.append(result)
                    self._save_result(result)

        return all_results

    def _save_result(self, result: TaskResult):
        result_file = self.work_dir / f"result_{result.task_id}.pkl"
        try:
            with open(result_file, "wb") as f:
                pickle.dump(
                    {
                        "task_id": result.task_id,
                        "status": result.status,
                        "error": result.error,
                        "elapsed_seconds": result.elapsed_seconds,
                        "n_results": len(result.results),
                    },
                    f,
                )
        except Exception as e:
            logger.warning(f"保存任务结果失败: {e}")

    def get_status(self, task_id: str) -> str:
        if task_id in self._results:
            return self._results[task_id].status
        result_file = self.work_dir / f"result_{task_id}.pkl"
        if result_file.exists():
            return "completed"
        task_file = self.work_dir / f"task_{task_id}.json"
        if task_file.exists():
            return "pending"
        return "unknown"

    def shutdown(self):
        self._tasks.clear()
        self._results.clear()
