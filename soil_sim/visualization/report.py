"""专业分析报告生成器

输出内容:
- 仿真概况
- 参数汇总
- 浓度统计
- 富集分析结果
- 迁移路径统计
- 治理方案效果评估
- 多方案评分与推荐
- 污染评估结论与建议
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from soil_sim.core.enrichment import EnrichmentResult
from soil_sim.core.simulation import SimulationResult
from soil_sim.core.remediation import REMEDIATION_TECHNOLOGIES


class ScoringConfig:
    """多方案评分配置权重"""

    def __init__(
        self,
        weight_effectiveness: float = 0.40,
        weight_speed: float = 0.20,
        weight_cost: float = 0.25,
        weight_risk: float = 0.15,
        target_ri: float = 150.0,
        target_reduction_pct: float = 80.0,
    ):
        self.weight_effectiveness = weight_effectiveness
        self.weight_speed = weight_speed
        self.weight_cost = weight_cost
        self.weight_risk = weight_risk
        self.target_ri = target_ri
        self.target_reduction_pct = target_reduction_pct


class ScoredResult:
    def __init__(
        self,
        result: SimulationResult,
        score: float,
        scores_detail: Dict[str, float],
    ):
        self.result = result
        self.score = score
        self.scores_detail = scores_detail
        self.rank = 0


class ReportGenerator:
    def __init__(self, output_dir: str = "./output/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_single_report(
        self,
        result: SimulationResult,
        cloud_map_files: Optional[Dict[str, str]] = None,
        migration_files: Optional[Dict[str, str]] = None,
    ) -> str:
        lines = []
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cfg = result.config

        lines.append("=" * 70)
        lines.append("土壤重金属污染仿真分析报告")
        lines.append("=" * 70)
        lines.append(f"报告生成时间: {now}")
        lines.append(f"工况名称: {result.name}")
        lines.append(f"目标重金属: {result.metal}")
        lines.append("")

        lines.append("-" * 70)
        lines.append("一、仿真参数")
        lines.append("-" * 70)
        lines.append(f"  计算域网格: {cfg.nz}(Z) × {cfg.ny}(Y) × {cfg.nx}(X)")
        lines.append(f"  网格尺寸: {result.cell_sizes[0]:.3f}m × {result.cell_sizes[1]:.3f}m × {result.cell_sizes[2]:.3f}m")
        lines.append(f"  仿真时长: {cfg.total_time:.1f} 天")
        lines.append(f"  时间步长: {cfg.dt} 天")
        lines.append(f"  降水速率: {cfg.precipitation_rate:.1f} mm/yr")
        lines.append(f"  地下水水力梯度: ({cfg.gw_gradient[0]}, {cfg.gw_gradient[1]}, {cfg.gw_gradient[2]})")
        lines.append(f"  边界条件: {cfg.bc_type}" + (f" = {cfg.bc_value}" if cfg.bc_type == "dirichlet" else ""))
        lines.append(f"  入渗系数: {cfg.infiltration_coefficient}")
        lines.append(f"  计算耗时: {result.elapsed_seconds:.2f} 秒")
        if not result.converged:
            lines.append("  *** 注意: 计算未完全收敛, 结果可能不准确 ***")
        lines.append("")

        if cfg.remediation:
            lines.append("-" * 70)
            lines.append("二、治理方案配置")
            lines.append("-" * 70)
            for i, rem in enumerate(cfg.remediation):
                tech_info = REMEDIATION_TECHNOLOGIES.get(rem.get("technology", "unknown"), {})
                tech_name = tech_info.get("name", rem.get("technology", "未知"))
                lines.append(f"  方案 {i + 1}: {tech_name} ({rem.get('name', '')})")
                lines.append(f"    技术类型: {rem.get('technology', 'unknown')}")
                lines.append(f"    实施时间: {rem.get('start_day', 0)}d - {rem.get('end_day', '∞')}d")
                if rem.get("zone"):
                    lines.append(f"    实施区域: {rem['zone']}")
                if result.remediation_cost:
                    cost = result.remediation_cost.get("total", 0)
                    lines.append(f"    估算成本: ￥{cost:,.2f}")
            lines.append("")

        lines.append("-" * 70)
        lines.append("三、浓度统计")
        lines.append("-" * 70)
        C = result.final_concentration
        lines.append(f"  最小浓度: {float(np.min(C)):.6f} mg/kg")
        lines.append(f"  最大浓度: {float(np.max(C)):.6f} mg/kg")
        lines.append(f"  平均浓度: {float(np.mean(C)):.6f} mg/kg")
        lines.append(f"  标准差:   {float(np.std(C)):.6f} mg/kg")
        lines.append(f"  中位数:   {float(np.median(C)):.6f} mg/kg")
        pctiles = [90, 95, 99]
        for p in pctiles:
            lines.append(f"  P{p}:      {float(np.percentile(C, p)):.6f} mg/kg")
        lines.append(f"  质量削减率: {result.mass_reduction_pct:.2f}%")
        lines.append("")

        if result.enrichment:
            e = result.enrichment
            lines.append("-" * 70)
            lines.append("四、富集分析")
            lines.append("-" * 70)
            lines.append(f"  重金属: {e.metal}")
            lines.append(f"  背景值: {e.background_value:.4f} mg/kg")
            lines.append(f"  平均浓度: {e.mean_concentration:.6f} mg/kg")
            lines.append(f"  最大浓度: {e.max_concentration:.6f} mg/kg")
            lines.append(f"  富集因子(EF): {float(np.mean(e.enrichment_factor)):.4f}")
            lines.append(f"    → EF分类: {e.ef_class}")
            lines.append(f"  地质累积指数(Igeo): {float(np.mean(e.geoaccumulation_index)):.4f}")
            lines.append(f"    → Igeo分类: {e.igeo_class}")
            lines.append(f"  污染程度(CD): {e.contamination_degree:.4f}")
            lines.append(f"  潜在生态危害指数(RI): {e.ecological_risk:.2f}")
            ri_class = self._classify_ri(e.ecological_risk)
            lines.append(f"    → RI分类: {ri_class}")
            lines.append("")

        mp = result.migration_paths
        if mp and mp.get("centroid_path"):
            lines.append("-" * 70)
            lines.append("五、迁移路径统计")
            lines.append("-" * 70)
            centroid = mp["centroid_path"]
            if len(centroid) >= 2:
                start = centroid[0]
                end = centroid[-1]
                total_dist = 0.0
                for i in range(1, len(centroid)):
                    p0, p1 = centroid[i - 1], centroid[i]
                    total_dist += np.sqrt(
                        (p1["x"] - p0["x"]) ** 2
                        + (p1["y"] - p0["y"]) ** 2
                        + (p1["z"] - p0["z"]) ** 2
                    )
                h_disp = np.sqrt((end["x"] - start["x"]) ** 2 + (end["y"] - start["y"]) ** 2)
                v_disp = end["z"] - start["z"]
                avg_rate = total_dist / cfg.total_time if cfg.total_time > 0 else 0

                lines.append(f"  迁移总距离: {total_dist:.4f} m")
                lines.append(f"  平均迁移速率: {avg_rate:.6f} m/d")
                lines.append(f"  水平位移: {h_disp:.4f} m")
                lines.append(f"  垂直位移: {v_disp:.4f} m")
                lines.append(f"  最大深度: {max(p['z'] for p in centroid):.4f} m")
            lines.append("")

        if cloud_map_files:
            lines.append("-" * 70)
            lines.append("六、浓度分布云图")
            lines.append("-" * 70)
            for name, path in cloud_map_files.items():
                lines.append(f"  {name}: {path}")
            lines.append("")

        if migration_files:
            lines.append("-" * 70)
            lines.append("七、迁移数据文件")
            lines.append("-" * 70)
            for name, path in migration_files.items():
                lines.append(f"  {name}: {path}")
            lines.append("")

        lines.append("-" * 70)
        lines.append("八、结论与建议")
        lines.append("-" * 70)
        conclusions = self._generate_conclusions(result)
        for c in conclusions:
            lines.append(f"  • {c}")
        lines.append("")

        lines.append("=" * 70)
        lines.append("报告结束")
        lines.append("=" * 70)

        report_text = "\n".join(lines)
        filepath = self.output_dir / f"report_{result.name}_{result.metal}.txt"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_text)

        json_filepath = self.output_dir / f"report_{result.name}_{result.metal}.json"
        self._save_json_report(result, cloud_map_files, migration_files, json_filepath)

        return str(filepath)

    def score_remediation_schemes(
        self,
        results: List[SimulationResult],
        scoring_config: Optional[ScoringConfig] = None,
    ) -> List[ScoredResult]:
        """对多个治理方案进行综合评分排序"""
        if scoring_config is None:
            scoring_config = ScoringConfig()

        if not results:
            return []

        baseline_results = [r for r in results if "baseline" in r.name.lower() or "无治理" in r.name]
        baseline = baseline_results[0] if baseline_results else results[0]

        scored = []
        for result in results:
            scores = self._compute_single_score(result, baseline, scoring_config)
            total_score = sum(scores.values())
            scored.append(ScoredResult(result, total_score, scores))

        scored.sort(key=lambda x: x.score, reverse=True)
        for i, sr in enumerate(scored):
            sr.rank = i + 1

        return scored

    def _compute_single_score(
        self,
        result: SimulationResult,
        baseline: SimulationResult,
        cfg: ScoringConfig,
    ) -> Dict[str, float]:
        scores = {}

        reduction_effective = max(0, result.mass_reduction_pct)
        score_effect = min(100, reduction_effective / cfg.target_reduction_pct * 100)
        scores["effectiveness"] = score_effect * cfg.weight_effectiveness

        if result.mass_reduction_pct >= cfg.target_reduction_pct:
            total_days = result.config.total_time
            score_speed = max(0, 100 - total_days / 3650 * 100)
        else:
            score_speed = 0
        scores["speed"] = score_speed * cfg.weight_speed

        total_cost = result.remediation_cost.get("total", 0) if result.remediation_cost else 0
        if total_cost > 0:
            cost_efficiency = result.mass_reduction_pct / (total_cost / 10000 + 1)
            score_cost = min(100, cost_efficiency * 10)
        else:
            score_cost = 50 if result.config.remediation else 100
        scores["cost"] = score_cost * cfg.weight_cost

        ri = result.enrichment.ecological_risk if result.enrichment else 1000
        if ri < cfg.target_ri:
            score_risk = 100
        else:
            score_risk = max(0, 100 - (ri - cfg.target_ri) / 500 * 100)
        scores["risk"] = score_risk * cfg.weight_risk

        return scores

    def generate_remediation_comparison_report(
        self,
        results: List[SimulationResult],
        comparison_name: str = "remediation_comparison",
        scoring_config: Optional[ScoringConfig] = None,
    ) -> str:
        lines = []
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        scored_results = self.score_remediation_schemes(results, scoring_config)

        lines.append("=" * 78)
        lines.append("土壤重金属污染治理方案对比分析报告")
        lines.append("=" * 78)
        lines.append(f"报告生成时间: {now}")
        lines.append(f"对比组名称: {comparison_name}")
        lines.append(f"方案数量: {len(results)}")
        lines.append("")

        lines.append("-" * 78)
        lines.append("一、方案参数一览")
        lines.append("-" * 78)
        header = f"  {'排名':<4s} {'方案':<25s} {'技术':<12s} {'时长(d)':>8s} {'成本(元)':>10s}"
        lines.append(header)
        lines.append("  " + "-" * 65)

        for sr in scored_results:
            r = sr.result
            techs = ", ".join([rem.get("technology", "") for rem in (r.config.remediation or [])])
            if not techs:
                techs = "自然衰减"
            cost = r.remediation_cost.get("total", 0) if r.remediation_cost else 0
            lines.append(
                f"  {sr.rank:<4d} {r.name:<25s} {techs:<12s} "
                f"{r.config.total_time:>8.0f} {cost:>10,.0f}"
            )
        lines.append("")

        lines.append("-" * 78)
        lines.append("二、治理效果对比")
        lines.append("-" * 78)
        header = f"  {'排名':<4s} {'方案':<25s} {'质量削减%':>10s} {'最终RI':>8s} {'RI分类':<12s} {'综合得分':>10s}"
        lines.append(header)
        lines.append("  " + "-" * 72)

        for sr in scored_results:
            r = sr.result
            ri = r.enrichment.ecological_risk if r.enrichment else 0
            ri_class = self._classify_ri(ri)
            lines.append(
                f"  {sr.rank:<4d} {r.name:<25s} {r.mass_reduction_pct:>9.2f}% "
                f"{ri:>8.2f} {ri_class:<12s} {sr.score:>10.2f}"
            )
        lines.append("")

        lines.append("-" * 78)
        lines.append("三、评分明细")
        lines.append("-" * 78)
        header = f"  {'排名':<4s} {'方案':<25s} {'效果':>8s} {'速度':>8s} {'成本':>8s} {'风险':>8s} {'总分':>10s}"
        lines.append(header)
        lines.append("  " + "-" * 72)

        for sr in scored_results:
            s = sr.scores_detail
            lines.append(
                f"  {sr.rank:<4d} {sr.result.name:<25s} "
                f"{s.get('effectiveness', 0):>7.2f} {s.get('speed', 0):>7.2f} "
                f"{s.get('cost', 0):>7.2f} {s.get('risk', 0):>7.2f} {sr.score:>10.2f}"
            )
        lines.append("")

        lines.append("-" * 78)
        lines.append("四、浓度分布对比")
        lines.append("-" * 78)
        header = f"  {'方案':<25s} {'最小值':>12s} {'最大值':>12s} {'平均值':>12s} {'标准差':>12s}"
        lines.append(header)
        lines.append("  " + "-" * 72)

        for sr in scored_results:
            r = sr.result
            C = r.final_concentration
            lines.append(
                f"  {r.name:<25s} "
                f"{float(np.min(C)):>11.4f} {float(np.max(C)):>11.4f} "
                f"{float(np.mean(C)):>11.4f} {float(np.std(C)):>11.4f}"
            )
        lines.append("")

        lines.append("-" * 78)
        lines.append("五、推荐结论")
        lines.append("-" * 78)

        if scored_results:
            best = scored_results[0]
            lines.append(f"  【推荐方案】{best.result.name} (综合排名第 {best.rank} 位, 得分 {best.score:.2f})")
            lines.append("")

            if best.result.mass_reduction_pct >= 80:
                lines.append("  ✓ 推荐理由 1: 治理效果优良，质量削减率达 {:.2f}%。".format(best.result.mass_reduction_pct))
            elif best.result.mass_reduction_pct >= 50:
                lines.append("  ✓ 推荐理由 1: 治理效果较好，质量削减率达 {:.2f}%。".format(best.result.mass_reduction_pct))
            else:
                lines.append("  ⚠ 注意: 治理效果一般，建议延长治理时间或调整方案。")

            ri = best.result.enrichment.ecological_risk if best.result.enrichment else 1000
            if ri < 150:
                lines.append("  ✓ 推荐理由 2: 治理后生态风险降至轻微水平 (RI={:.2f})。".format(ri))
            elif ri < 300:
                lines.append("  ⚠ 注意: 治理后仍有中等生态风险 (RI={:.2f})。".format(ri))
            else:
                lines.append("  ⚠ 警告: 治理后生态风险仍较高 (RI={:.2f})。".format(ri))

            cost = best.result.remediation_cost.get("total", 0) if best.result.remediation_cost else 0
            if cost > 0:
                lines.append("  ✓ 推荐理由 3: 成本效益合理，预估治理成本约 ￥{:,.2f}。".format(cost))

            lines.append("")
            lines.append("  【次优方案】")
            for i, sr in enumerate(scored_results[1:min(3, len(scored_results))]):
                lines.append(f"    {i + 1}. {sr.result.name} (得分 {sr.score:.2f})")

            lines.append("")
            lines.append("  【实施建议】")
            lines.append("    • 建议优先开展小范围现场试验，验证治理效果后再推广")
            lines.append("    • 治理过程中应定期监测土壤重金属浓度变化")
            lines.append("    • 根据实际监测结果动态调整治理方案参数")
            lines.append("    • 治理完成后需开展长期环境监测与风险评估")

        lines.append("")
        lines.append("=" * 78)
        lines.append("对比分析报告结束")
        lines.append("=" * 78)

        report_text = "\n".join(lines)
        filepath = self.output_dir / f"remediation_comparison_{comparison_name}.txt"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_text)

        self._save_comparison_json(scored_results, comparison_name)

        return str(filepath)

    def _save_comparison_json(self, scored_results: List[ScoredResult], comparison_name: str):
        data = {
            "comparison_name": comparison_name,
            "generated_at": datetime.now().isoformat(),
            "scored_results": [],
        }

        for sr in scored_results:
            r = sr.result
            data["scored_results"].append({
                "rank": sr.rank,
                "name": r.name,
                "metal": r.metal,
                "total_score": sr.score,
                "scores_detail": sr.scores_detail,
                "mass_reduction_pct": r.mass_reduction_pct,
                "remediation_cost": r.remediation_cost,
                "final_ri": r.enrichment.ecological_risk if r.enrichment else None,
                "remediation": r.config.remediation,
            })

        filepath = self.output_dir / f"remediation_comparison_{comparison_name}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    @staticmethod
    def _classify_ri(ri: float) -> str:
        if ri < 150:
            return "轻微生态危害"
        elif ri < 300:
            return "中等生态危害"
        elif ri < 600:
            return "强生态危害"
        else:
            return "极强生态危害"

    @staticmethod
    def _generate_conclusions(result: SimulationResult) -> List[str]:
        conclusions = []
        C = result.final_concentration
        e = result.enrichment

        max_c = float(np.max(C))
        mean_c = float(np.mean(C))

        if result.config.remediation:
            if result.mass_reduction_pct >= 80:
                conclusions.append(f"治理效果优良，质量削减率达 {result.mass_reduction_pct:.1f}%。")
            elif result.mass_reduction_pct >= 50:
                conclusions.append(f"治理效果较好，质量削减率达 {result.mass_reduction_pct:.1f}%。")
            elif result.mass_reduction_pct > 0:
                conclusions.append(f"已取得一定治理效果，质量削减率 {result.mass_reduction_pct:.1f}%，建议延长治理时间。")
            else:
                conclusions.append("当前治理方案效果不明显，建议调整方案。")

        if max_c <= 0:
            conclusions.append("仿真区域内未检测到显著重金属浓度分布。")
            return conclusions

        if e:
            if e.ef_class in ("显著富集", "强烈富集", "极强富集"):
                conclusions.append(f"重金属 {e.metal} 存在明显富集现象（{e.ef_class}），需重点关注。")
            else:
                conclusions.append(f"重金属 {e.metal} 富集程度为{e.ef_class}，总体风险可控。")

            if e.igeo_class in ("中度污染", "偏重污染", "重污染", "严重污染"):
                conclusions.append(f"地质累积指数表明 {e.metal} 为{e.igeo_class}，建议采取修复措施。")

            if e.ecological_risk >= 300:
                conclusions.append(f"潜在生态危害指数(RI={e.ecological_risk:.1f})达到强生态危害级别，建议立即启动风险评估。")
            elif e.ecological_risk >= 150:
                conclusions.append(f"潜在生态危害指数(RI={e.ecological_risk:.1f})为中等生态危害，建议持续监测。")

        mp = result.migration_paths
        centroid = mp.get("centroid_path", [])
        if len(centroid) >= 2:
            end = centroid[-1]
            start = centroid[0]
            v_disp = end["z"] - start["z"]
            if v_disp > 0:
                conclusions.append("重金属呈现向下迁移趋势，需关注对深层土壤及地下水的潜在影响。")
            else:
                conclusions.append("重金属迁移主要集中在浅层，深层污染风险相对较低。")

        return conclusions

    def _save_json_report(
        self,
        result: SimulationResult,
        cloud_map_files: Optional[Dict[str, str]],
        migration_files: Optional[Dict[str, str]],
        filepath: Path,
    ):
        C = result.final_concentration
        report_data = {
            "report_time": datetime.now().isoformat(),
            "task_name": result.name,
            "metal": result.metal,
            "config": {
                "nz": result.config.nz,
                "ny": result.config.ny,
                "nx": result.config.nx,
                "total_time": result.config.total_time,
                "dt": result.config.dt,
                "precipitation_rate": result.config.precipitation_rate,
                "gw_gradient": list(result.config.gw_gradient),
                "remediation": result.config.remediation,
            },
            "concentration_stats": {
                "min": float(np.min(C)),
                "max": float(np.max(C)),
                "mean": float(np.mean(C)),
                "std": float(np.std(C)),
                "median": float(np.median(C)),
                "p90": float(np.percentile(C, 90)),
                "p95": float(np.percentile(C, 95)),
                "p99": float(np.percentile(C, 99)),
                "mass_reduction_pct": result.mass_reduction_pct,
            },
            "enrichment": None,
            "remediation_cost": result.remediation_cost,
            "cloud_map_files": cloud_map_files or {},
            "migration_files": migration_files or {},
            "elapsed_seconds": result.elapsed_seconds,
        }

        if result.enrichment:
            e = result.enrichment
            report_data["enrichment"] = {
                "metal": e.metal,
                "background_value": e.background_value,
                "mean_concentration": e.mean_concentration,
                "max_concentration": e.max_concentration,
                "mean_ef": float(np.mean(e.enrichment_factor)),
                "ef_class": e.ef_class,
                "mean_igeo": float(np.mean(e.geoaccumulation_index)),
                "igeo_class": e.igeo_class,
                "contamination_degree": e.contamination_degree,
                "ecological_risk": e.ecological_risk,
            }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)
