# 最终验收清单

## 正确性
- [x] 订单字段命名统一。
- [x] 订单方向和类型全部使用 Enum。
- [x] marketTools 不再访问不存在字段。
- [x] ReActAgent 能执行真实工具调用。
- [x] 非法 LLM 输出不会导致系统崩溃。
- [x] 风控拒绝的订单不会进入交易所。

## 演示性
- [x] Web dashboard 能启用 LLM Agent。
- [x] 前端能展示 Agent 观察。
- [x] 前端能展示 Agent 思考摘要。
- [x] 前端能展示 Agent 行动。
- [x] 前端能展示工具调用结果。
- [x] 前端能展示风控拒单。
- [x] LLM API 失败时有备用方案。

## 买卖建议
- [x] AdvisorAgent 能输出建议卡片。
- [x] 建议包含动作、仓位、止损、止盈。
- [x] 建议包含理由、风险、反方观点。
- [x] 建议包含置信度。
- [x] 建议包含免责声明。
- [x] 数据不足时能保守输出。

## 实验评估
- [x] 支持实验配置。
- [x] 支持固定随机种子。
- [x] 支持无新闻 vs 有新闻。
- [x] 支持无风控 vs 有风控。
- [x] 支持规则 Agent vs LLM Agent。
- [x] 支持多 Agent 辩论 vs 单 Agent。
- [x] 输出收益率、最大回撤、夏普、交易次数、风控拒单数。
- [x] 自动生成实验报告。

## 比赛交付
- [x] 有稳定演示脚本。
- [x] 有备用 mock LLM 模式。
- [x] 有实验报告。
- [x] 有答辩材料。
- [x] 能说明现实应用价值。
- [x] 能说明系统边界：模拟研究，不构成实盘投资建议。

## 产物路径
- Showcase 套件摘要：`outputs/competition_package_smoke/showcase/showcase_suite_summary.json`
- Showcase 覆盖 case：`A1, A2, B1, B2, C1, C2, C3, D1, D2`
- Demo script：`outputs/competition_package_smoke/demo/demo_script.md`
- QA checklist：`outputs/competition_package_smoke/demo/qa_checklist.md`
- Backup recording plan：`outputs/competition_package_smoke/demo/backup_recording_plan.md`

## 现实应用价值
- 投资教育：让评委直观看到价格、订单、风控和建议的联动过程。
- 策略研究：可复现地比较规则 Agent、LLM/mocked strategy 与多 Agent 协作。
- 风险演练：可量化地展示拒单、回撤、流动性变化和建议命中率。
- 智能投研辅助：Advisor 输出结构化建议与反方观点，而不是黑箱式结论。

## 系统边界
- 本系统用于模拟研究、演示和教学，不构成实盘投资建议。
- 若启用 mock/heuristic 代理，结果用于离线展示，不代表真实在线模型能力。
