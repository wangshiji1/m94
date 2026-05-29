"""土壤重金属污染仿真工具 - 主入口

用法:
    python -m soil_sim.main --config config.yaml
    python -m soil_sim.main --config config.yaml --mode comparison
    python -m soil_sim.main --config config.yaml --mode single --output-dir ./output
    python -m soil_sim.main --mode remediation --config config.yaml
    python -m soil_sim.main --list-templates
    python -m soil_sim.main --save-template my_template --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from soil_sim.config import load_config, initialize_builtin_templates, TemplateManager
from soil_sim.core.simulation import SimulationConfig, SimulationEngine, SimulationResult
from soil_sim.core.soil_layer import SoilProfile
from soil_sim.parallel.scheduler import LocalParallelScheduler, DistributedScheduler, TaskResult
from soil_sim.visualization.cloud_map import CloudMapGenerator
from soil_sim.visualization.migration_path import MigrationPathExporter
from soil_sim.visualization.report import ReportGenerator, ScoringConfig

logger = logging.getLogger("soil_sim")


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _generate_failure_report(
    task_id: str,
    error: Optional[str],
    output_dir: str,
):
    reports_dir = Path(output_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    filepath = reports_dir / f"error_report_{task_id}.txt"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"任务 {task_id} 执行失败\n")
        f.write(f"错误信息:\n{error or '未知错误'}\n")
    logger.info(f"失败诊断报告: {filepath}")
    return str(filepath)


def run_single(config: Dict, output_dir: str) -> List[str]:
    sp_cfg = config["soil_profile"]
    soil_profile = SoilProfile.from_config(sp_cfg)

    sim_cfg = config["simulation"]
    sim_config = SimulationConfig.from_dict(sim_cfg)

    initial_conditions = config.get("initial_conditions", None)

    engine = SimulationEngine(soil_profile=soil_profile)

    def progress(task_name, metal, step, total):
        pct = step / total * 100
        if step % max(1, total // 10) == 0:
            logger.info(f"[{task_name}] {metal} 计算进度: {pct:.1f}% ({step}/{total})")

    logger.info(f"开始单工况仿真: {sim_config.name}, 金属: {sim_config.metals}")
    results = engine.run(
        config=sim_config,
        initial_conditions=initial_conditions,
        progress_callback=progress,
    )

    report_files = _process_results(results, output_dir)
    return report_files


def run_comparison(config: Dict, output_dir: str) -> List[str]:
    sp_cfg = config["soil_profile"]
    soil_profile = SoilProfile.from_config(sp_cfg)

    base_sim_cfg = config["simulation"]
    base_config = SimulationConfig.from_dict(base_sim_cfg)

    comparisons = config.get("comparisons", [])
    if not comparisons:
        logger.warning("未定义对比试验参数，将执行单工况仿真")
        return run_single(config, output_dir)

    initial_conditions = config.get("initial_conditions", None)

    scheduler_mode = config.get("scheduler", {}).get("mode", "local")
    max_workers = config.get("scheduler", {}).get("max_workers", None)

    if scheduler_mode == "distributed":
        work_dir = config.get("scheduler", {}).get("work_dir", "./dist_work")
        node_list = config.get("scheduler", {}).get("node_list", None)
        scheduler = DistributedScheduler(
            soil_profile=soil_profile,
            work_dir=work_dir,
            node_list=node_list,
        )
    else:
        scheduler = LocalParallelScheduler(
            soil_profile=soil_profile,
            max_workers=max_workers,
        )

    from soil_sim.parallel.scheduler import Task

    tasks = []
    tasks.append(Task(
        task_id="baseline",
        config=base_config,
        initial_conditions=initial_conditions,
        priority=10,
        group="comparison",
    ))

    for idx, comp in enumerate(comparisons):
        comp_sim_dict = dict(base_sim_cfg)
        if "simulation" in comp:
            comp_sim_dict.update(comp["simulation"])
        comp_sim_dict["name"] = comp.get("name", f"variant_{idx}")
        comp_config = SimulationConfig.from_dict(comp_sim_dict)
        comp_ic = comp.get("initial_conditions", initial_conditions)
        tasks.append(Task(
            task_id=f"variant_{idx}",
            config=comp_config,
            initial_conditions=comp_ic,
            priority=5,
            group="comparison",
        ))

    logger.info(f"提交 {len(tasks)} 个仿真任务至调度器 ({scheduler_mode} 模式)")
    scheduler.submit_batch(tasks)
    task_results = scheduler.wait_all()

    all_results: List[SimulationResult] = []
    for tr in task_results:
        if tr.status == "completed" and tr.results:
            for r in tr.results:
                all_results.append(r)
            logger.info(
                f"任务 {tr.task_id} 完成, "
                f"包含 {len(tr.results)} 个金属结果, "
                f"耗时 {tr.elapsed_seconds:.2f}s"
            )
        else:
            logger.error(f"任务 {tr.task_id} 失败: {tr.error}")
            _generate_failure_report(tr.task_id, tr.error, output_dir)

    report_files = _process_results(all_results, output_dir)

    if len(all_results) > 1:
        report_gen = ReportGenerator(output_dir=str(Path(output_dir) / "reports"))
        comp_report = report_gen.generate_comparison_report(
            all_results, comparison_name=config.get("name", "comparison")
        )
        report_files.append(comp_report)
        logger.info(f"对比报告已生成: {comp_report}")

    scheduler.shutdown()
    return report_files


def run_remediation_comparison(config: Dict, output_dir: str) -> List[str]:
    """治理方案对比模式：对比不同修复技术的效果并给出推荐"""
    sp_cfg = config["soil_profile"]
    soil_profile = SoilProfile.from_config(sp_cfg)

    base_sim_cfg = config["simulation"]
    base_config = SimulationConfig.from_dict(base_sim_cfg)

    remediation_schemes = config.get("remediation_schemes", [])
    if not remediation_schemes:
        logger.warning("未定义治理方案，将执行单工况仿真")
        return run_single(config, output_dir)

    initial_conditions = config.get("initial_conditions", None)
    scheduler_mode = config.get("scheduler", {}).get("mode", "local")
    max_workers = config.get("scheduler", {}).get("max_workers", None)

    if scheduler_mode == "distributed":
        work_dir = config.get("scheduler", {}).get("work_dir", "./dist_work")
        node_list = config.get("scheduler", {}).get("node_list", None)
        scheduler = DistributedScheduler(
            soil_profile=soil_profile,
            work_dir=work_dir,
            node_list=node_list,
        )
    else:
        scheduler = LocalParallelScheduler(
            soil_profile=soil_profile,
            max_workers=max_workers,
        )

    from soil_sim.parallel.scheduler import Task

    tasks = []

    baseline_config = SimulationConfig.from_dict(dict(base_sim_cfg))
    baseline_config.name = "无治理_基线"
    baseline_config.remediation = None
    tasks.append(Task(
        task_id="baseline_no_remediation",
        config=baseline_config,
        initial_conditions=initial_conditions,
        priority=10,
        group="remediation",
    ))

    for idx, scheme in enumerate(remediation_schemes):
        scheme_name = scheme.get("name", f"方案{idx + 1}")
        scheme_sim = dict(base_sim_cfg)
        scheme_sim["name"] = scheme_name
        scheme_sim["remediation"] = scheme.get("remediation", [])
        if "simulation" in scheme:
            scheme_sim.update(scheme["simulation"])

        scheme_config = SimulationConfig.from_dict(scheme_sim)
        tasks.append(Task(
            task_id=f"remediation_{idx}",
            config=scheme_config,
            initial_conditions=initial_conditions,
            priority=5,
            group="remediation",
        ))

    logger.info(f"提交 {len(tasks)} 个治理方案对比任务至调度器 ({scheduler_mode} 模式)")
    scheduler.submit_batch(tasks)
    task_results = scheduler.wait_all()

    all_results: List[SimulationResult] = []
    for tr in task_results:
        if tr.status == "completed" and tr.results:
            for r in tr.results:
                all_results.append(r)
            logger.info(
                f"任务 {tr.task_id} 完成, "
                f"包含 {len(tr.results)} 个金属结果, "
                f"耗时 {tr.elapsed_seconds:.2f}s"
            )
        else:
            logger.error(f"任务 {tr.task_id} 失败: {tr.error}")
            _generate_failure_report(tr.task_id, tr.error, output_dir)

    report_files = _process_results(all_results, output_dir)

    if len(all_results) >= 2:
        report_gen = ReportGenerator(output_dir=str(Path(output_dir) / "reports"))
        scoring_cfg = None
        if config.get("scoring"):
            s = config["scoring"]
            scoring_cfg = ScoringConfig(
                weight_effectiveness=s.get("weight_effectiveness", 0.40),
                weight_speed=s.get("weight_speed", 0.20),
                weight_cost=s.get("weight_cost", 0.25),
                weight_risk=s.get("weight_risk", 0.15),
                target_ri=s.get("target_ri", 150.0),
                target_reduction_pct=s.get("target_reduction_pct", 80.0),
            )

        comp_report = report_gen.generate_remediation_comparison_report(
            all_results,
            comparison_name=config.get("name", "remediation"),
            scoring_config=scoring_cfg,
        )
        report_files.append(comp_report)
        logger.info(f"治理方案对比报告已生成: {comp_report}")

    scheduler.shutdown()
    return report_files


def list_templates(template_dir: str = "./templates"):
    """列出所有可用的配置模板"""
    initialize_builtin_templates(template_dir)
    manager = TemplateManager(template_dir)
    templates = manager.list_templates()

    print("=" * 70)
    print("可用配置模板列表")
    print("=" * 70)
    print()

    categories: Dict[str, List] = {}
    for name in templates:
        tpl = manager.get_template(name)
        if tpl:
            cat = tpl.category
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(tpl)

    for cat, tpls in categories.items():
        print(f"【{cat}】")
        for tpl in tpls:
            print(f"  • {tpl.name}")
            print(f"    {tpl.description}")
            if tpl.tags:
                print(f"    标签: {', '.join(tpl.tags)}")
        print()

    print("=" * 70)
    print(f"共 {len(templates)} 个模板")


def save_template(name: str, config: Dict, category: str, description: str, template_dir: str = "./templates"):
    """将当前配置保存为模板"""
    initialize_builtin_templates(template_dir)
    manager = TemplateManager(template_dir)
    success = manager.save_template(
        name=name,
        category=category,
        description=description,
        config=config,
        author="User",
        overwrite=True,
    )
    if success:
        print(f"模板已保存: {name}")
        return True
    else:
        print(f"模板保存失败 (可能已存在): {name}")
        return False


def _process_results(results: List[SimulationResult], output_dir: str) -> List[str]:
    output_path = Path(output_dir)
    data_dir = output_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    cloud_gen = CloudMapGenerator(output_dir=str(output_path / "cloud_maps"))
    migration_exp = MigrationPathExporter(output_dir=str(output_path / "migration"))
    report_gen = ReportGenerator(output_dir=str(output_path / "reports"))

    all_files = []

    for result in results:
        conv_flag = " [未收敛]" if not result.converged else ""
        logger.info(
            f"处理结果: 工况={result.name}, 金属={result.metal}{conv_flag}"
        )

        cloud_files = cloud_gen.generate_all_cloud_maps(
            concentration=result.final_concentration,
            snapshots=result.concentration_snapshots,
            times=result.times,
            cell_sizes=result.cell_sizes,
            metal=result.metal,
            task_name=result.name,
        )

        migration_files = migration_exp.export_all(
            migration_paths=result.migration_paths,
            metal=result.metal,
            task_name=result.name,
            total_time=result.config.total_time,
        )

        report_file = report_gen.generate_single_report(
            result=result,
            cloud_map_files=cloud_files,
            migration_files=migration_files,
        )

        all_files.extend(cloud_files.values())
        all_files.extend(migration_files.values())
        all_files.append(report_file)

        np.save(
            str(data_dir / f"concentration_{result.name}_{result.metal}.npy"),
            result.final_concentration,
        )
        logger.info(f"浓度数据已保存: concentration_{result.name}_{result.metal}.npy")

    return all_files


def main():
    parser = argparse.ArgumentParser(
        description="土壤重金属污染仿真工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  单工况仿真:
    python -m soil_sim.main --config config.yaml

  多工况对比:
    python -m soil_sim.main --config config.yaml --mode comparison

  治理方案对比:
    python -m soil_sim.main --config config_remediation.yaml --mode remediation

  模板管理:
    python -m soil_sim.main --list-templates
    python -m soil_sim.main --save-template my_template --config config.yaml
    python -m soil_sim.main --apply-template industrial_site_pb --config user.yaml

  其他:
    python -m soil_sim.main --config config.yaml --output-dir ./results --log-level DEBUG
        """,
    )
    parser.add_argument("--config", "-c", help="配置文件路径 (YAML/JSON)")
    parser.add_argument(
        "--mode", "-m",
        choices=["single", "comparison", "remediation"],
        default="single",
        help="运行模式: single=单工况, comparison=多组对比, remediation=治理方案对比",
    )
    parser.add_argument("--output-dir", "-o", default="./output", help="输出目录")
    parser.add_argument("--log-level", default="INFO", help="日志级别 (DEBUG/INFO/WARNING/ERROR)")

    template_group = parser.add_argument_group("模板管理")
    template_group.add_argument("--list-templates", action="store_true", help="列出所有可用配置模板")
    template_group.add_argument("--save-template", type=str, help="将配置保存为模板，指定模板名称")
    template_group.add_argument("--template-category", type=str, default="custom", help="模板分类")
    template_group.add_argument("--template-description", type=str, default="用户自定义模板", help="模板描述")
    template_group.add_argument("--template-dir", type=str, default="./templates", help="模板目录")

    args = parser.parse_args()

    setup_logging(args.log_level)

    if args.list_templates:
        list_templates(args.template_dir)
        return

    if args.save_template:
        if not args.config:
            logger.error("保存模板需要指定 --config 参数")
            sys.exit(1)
        try:
            config = load_config(args.config)
            save_template(
                name=args.save_template,
                config=config,
                category=args.template_category,
                description=args.template_description,
                template_dir=args.template_dir,
            )
        except Exception as e:
            logger.error(f"保存模板失败: {e}")
            sys.exit(1)
        return

    if not args.config:
        logger.error("请指定配置文件路径 (--config)")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("土壤重金属污染仿真工具 v1.0.0")
    logger.info("=" * 60)

    try:
        config = load_config(args.config)
        logger.info(f"配置文件加载成功: {args.config}")
    except Exception as e:
        logger.error(f"配置文件加载失败: {e}")
        sys.exit(1)

    output_dir = str(Path(args.output_dir).resolve())
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    try:
        if args.mode == "remediation" or "remediation_schemes" in config:
            report_files = run_remediation_comparison(config, output_dir)
        elif args.mode == "comparison" or "comparisons" in config:
            report_files = run_comparison(config, output_dir)
        else:
            report_files = run_single(config, output_dir)
    except Exception as e:
        logger.error(f"仿真执行失败: {e}", exc_info=True)
        sys.exit(1)

    elapsed = time.time() - t_start
    logger.info(f"仿真总耗时: {elapsed:.2f}s")
    logger.info(f"输出文件列表:")
    for f in report_files:
        logger.info(f"  -> {f}")
    logger.info("仿真完成！")


if __name__ == "__main__":
    main()
