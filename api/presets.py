"""
api/presets.py — Built-in mathematical modeling presets & sample data generators.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.data_loader import build_data_context, get_session_inputs_dir

_SAMPLE_DEMAND_CSV = """station_id,region,longitude,latitude,daily_demand_ton,storage_cost_per_ton
S01,华东北区,118.78,32.04,42.5,120
S02,华东东区,120.15,30.28,58.0,135
S03,华东南区,121.47,31.23,76.4,155
S04,华东西区,117.28,31.86,31.2,110
S05,华东中区,119.97,31.81,49.8,128
S06,苏北节点,119.42,32.39,27.6,105
S07,浙东节点,121.55,29.87,39.0,130
S08,赣东北区,117.97,28.45,24.5,100
"""

_SAMPLE_CANDIDATE_CSV = """hub_id,city,longitude,latitude,fixed_cost_wan,capacity_ton_per_day
H1,南京枢纽,118.80,32.06,180,160
H2,杭州枢纽,120.19,30.26,210,180
H3,上海枢纽,121.48,31.22,260,220
H4,合肥枢纽,117.27,31.85,150,140
"""

PRESETS: list[dict[str, Any]] = [
    {
        "id": "lp_production",
        "title": "经典生产规划优化",
        "category": "运筹优化",
        "difficulty": "入门",
        "has_attachments": False,
        "summary": "多产品利润最大化线性规划 + 灵敏度可视化，适合快速验证链路。",
        "problem_text": (
            "某工厂计划每天生产 A、B 两种精密组件。生产每件产品 A 需要消耗钢材 2 单位、工时 3 小时，可获利润 40 元；"
            "生产每件产品 B 需要消耗钢材 4 单位、工时 2 小时，可获利润 30 元。"
            "工厂每天最多供应钢材 120 单位、工时 100 小时，且市场对产品 A 的日需求上限为 30 件。\n"
            "问题 1：建立数学规划模型，确定每天产品 A 与 B 的最优产量，使总利润最大，并给出各约束资源的利用率；\n"
            "问题 2：分析产品 A 单位利润在 [25, 60] 元区间变化时最优解与总利润的灵敏度趋势，并绘制可视化图表。"
        ),
    },
    {
        "id": "cumcm_2023a_heliostat",
        "title": "定日镜场光学效率优化（简化版）",
        "category": "CUMCM 真题",
        "difficulty": "竞赛",
        "has_attachments": False,
        "summary": "参考 2023 高教社杯 A 题：建立聚光集热塔定日镜场几何光学效率与半径分布优化模型。",
        "problem_text": (
            "拟建设一座圆形定日镜场，吸收塔位于镜场中心 (0, 0)，集热器高度 H=80 m。镜面尺寸为 6 m × 6 m，安装高度 4 m，"
            "禁区半径为 100 m，镜场外半径为 350 m。假设春分日正午太阳高度角 alpha=60°，简化余弦效率随径向距离 r 满足 "
            "eta_cos(r) = cos(0.5 * arctan(H / r))，大气透射率 eta_at(r) = 0.99321 - 0.0001176*d + 1.97e-8*d^2（其中 d=sqrt(r^2+H^2)）。\n"
            "问题 1：构建单面定日镜综合光学效率函数 eta(r) = eta_cos(r) * eta_at(r) * eta_sb(r)，"
            "其中遮挡系数随径向间距比近似为 eta_sb(r) = 1 - 0.12 * exp(-(r - 100)/80)，计算 r∈[100, 350] 内的效率分布与峰值位置；\n"
            "问题 2：若各同心环间距 delta_r = 12 m、环内相邻镜面中心弧距不少于 11 m，在额定总热功率约束下给出镜场分环布置方案并可视化。"
        ),
    },
    {
        "id": "csv_supply_chain",
        "title": "区域冷链配送中心选址（含 CSV 数据）",
        "category": "数据建模",
        "difficulty": "实战",
        "has_attachments": True,
        "summary": "自动挂载 station_demand.csv 与 candidate_hubs.csv，演示附件数据解析、MILP 选址优化与地图分布绘图。",
        "problem_text": (
            "某生鲜物流企业拟在华东地区从附件 candidate_hubs.csv 给出的 4 个候选枢纽中选择若干个建设冷链配送中心，"
            "为 station_demand.csv 中的 8 个城市站点提供日配服务。运输费用按每吨公里 1.8 元计算，两点间球面距离可按经纬度哈弗辛公式计算。\n"
            "问题 1：结合附件中的站点需求量、候选枢纽固定建设成本（按 10 年每日摊销）与日处理能力上限，"
            "建立混合整数线性规划（MILP）选址与分配模型，确定开放哪些枢纽及服务分配关系使每日总成本最小；\n"
            "问题 2：对比开启 2 个枢纽与 3 个枢纽的总成本构成，并绘制枢纽-站点空间分配连线图与成本分解柱状图。"
        ),
    },
]

_PRESET_MAP = {p["id"]: p for p in PRESETS}


def list_presets() -> list[dict[str, Any]]:
    return [
        {k: v for k, v in p.items() if k != "problem_text"} | {"problem_text": p["problem_text"]}
        for p in PRESETS
    ]


def get_preset(preset_id: str) -> dict[str, Any] | None:
    return _PRESET_MAP.get(preset_id)


def materialize_preset_files(preset_id: str, session_id: str) -> dict[str, Any]:
    """Generate attachment files (if any) into session_id/inputs and return data_context payload."""
    if preset_id != "csv_supply_chain":
        return {"staged_files": [], "filenames": [], "summary": ""}

    inputs_dir: Path = get_session_inputs_dir(session_id)
    demand_path = inputs_dir / "station_demand.csv"
    hubs_path = inputs_dir / "candidate_hubs.csv"
    demand_path.write_text(_SAMPLE_DEMAND_CSV, encoding="utf-8")
    hubs_path.write_text(_SAMPLE_CANDIDATE_CSV, encoding="utf-8")
    return build_data_context([str(demand_path), str(hubs_path)], session_id=session_id)
