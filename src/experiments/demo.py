from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .showcase import build_showcase_scenarios


def build_demo_bundle(output_dir: str = "outputs/demo_bundle") -> Dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = {scenario.scenario_id: scenario for scenario in build_showcase_scenarios()}
    featured_ids = ["A2", "B2", "C2", "D2"]
    featured = [scenarios[scenario_id] for scenario_id in featured_ids]

    bundle_payload = {
        "featured_scenarios": [
            {
                "scenario_id": scenario.scenario_id,
                "title": scenario.title,
                "description": scenario.description,
                "experiment_name": scenario.config.experiment_name,
                "random_seed": scenario.config.random_seed,
                "output_path": scenario.config.output_path,
            }
            for scenario in featured
        ],
        "mock_mode_command": (
            "env LLM_API_KEY= GLM_API_KEY= ZHIPU_API_KEY= BIGMODEL_API_KEY= "
            "OPENAI_API_KEY= MINIMAX_API_KEY= DEEPSEEK_API_KEY= DASHSCOPE_API_KEY= "
            "OPENROUTER_API_KEY= ./.venv/bin/python -c "
            "\"from src.experiments.showcase import run_showcase_suite; "
            "run_showcase_suite(output_dir='outputs/experiments/demo_mock')\""
        ),
        "demo_goal": "在 5 到 8 分钟内依次展示新闻冲击、风控拦截、LLM/mock 决策 trace、多 Agent 辩论与实验报告。",
    }

    bundle_json_path = out_dir / "demo_bundle.json"
    demo_script_path = out_dir / "demo_script.md"
    qa_path = out_dir / "qa_checklist.md"
    backup_recording_path = out_dir / "backup_recording_plan.md"

    bundle_json_path.write_text(
        json.dumps(bundle_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    demo_script_path.write_text(_build_demo_script(bundle_payload), encoding="utf-8")
    qa_path.write_text(_build_qa_checklist(bundle_payload), encoding="utf-8")
    backup_recording_path.write_text(
        _build_backup_recording_plan(bundle_payload),
        encoding="utf-8",
    )

    return {
        "bundle_json": str(bundle_json_path),
        "demo_script": str(demo_script_path),
        "qa_checklist": str(qa_path),
        "backup_recording_plan": str(backup_recording_path),
    }


def _build_demo_script(bundle_payload: Dict[str, object]) -> str:
    featured = bundle_payload.get("featured_scenarios", [])
    lines = [
        "# 比赛演示脚本",
        "",
        "## 固定路线",
        "1. 打开 dashboard，运行 A2，先展示价格、成交和新闻事件进入 trace。",
        "2. 切到 Agent 面板，展示策略/Advisor 如何引用新闻变化。",
        "3. 切换到 B2，重点展示风控拒单和风险审计记录。",
        "4. 切换到 C2，展示 StrategyAgent 或 mock strategy 的观察 -> 决策 -> 结果。",
        "5. 切换到 D2，展示 Bull/Bear/Advisor/Evaluator 的辩论—综合—评估链路。",
        "6. 打开实验报告，展示收益、回撤、命中率和关键事件回放。",
        "7. 收束到系统价值：投资教育、策略研究、风险演练、智能投研辅助。",
        "",
        "## 固定实验",
    ]
    for item in featured:
        lines.append(
            f"- `{item['scenario_id']}` {item['title']} | seed={item['random_seed']} | {item['description']}"
        )
    lines.extend(
        [
            "",
            "## 备用模式",
            f"- mock 兜底命令：`{bundle_payload.get('mock_mode_command')}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_qa_checklist(bundle_payload: Dict[str, object]) -> str:
    lines = [
        "# 演示预检与答辩问答",
        "",
        "## 预检清单",
        "- dashboard 可以稳定刷新。",
        "- Agent trace 可以看到观察、动作和结果。",
        "- Advisor 建议卡片和建议历史可见。",
        "- 风控拒单记录可见。",
        "- 实验报告和图表数据可打开。",
        "- mock 兜底命令可运行。",
        "",
        "## 可能被问到的问题",
        "- 这个系统是否直接用于实盘？",
        "  回答：不是。它是模拟研究与智能投研辅助系统，不构成实盘投资建议。",
        "- LLM 失效时怎么办？",
        "  回答：可以切到 mock 兜底模式，核心演示仍可完成。",
        "- 为什么不仅看收益？",
        "  回答：我们同时展示回撤、风控拒单、解释性和建议命中率，避免只看单一指标。",
        "- 多 Agent 协作的价值是什么？",
        "  回答：可以把看多、看空、风控和事后评估拆开，减少单一 Agent 独白式判断。",
        "",
        "## mock 模式命令",
        f"- `{bundle_payload.get('mock_mode_command')}`",
    ]
    return "\n".join(lines) + "\n"


def _build_backup_recording_plan(bundle_payload: Dict[str, object]) -> str:
    return "\n".join(
        [
            "# 备用录屏方案",
            "",
            "1. 先录制 A2：新闻进入市场与 Advisor 建议变化。",
            "2. 再录制 B2：风险订单被拦截与审计记录。",
            "3. 再录制 C2：LLM/mock 策略 trace。",
            "4. 最后录制 D2：Bull/Bear/Advisor/Evaluator 联动与报告页面。",
            "",
            "若现场网络不稳定，直接运行下列 mock 命令后录屏：",
            f"`{bundle_payload.get('mock_mode_command')}`",
        ]
    ) + "\n"
