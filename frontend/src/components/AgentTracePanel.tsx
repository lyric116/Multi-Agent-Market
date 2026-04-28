import { useEffect, useMemo, useState } from 'react'
import type { AdvisorCard, AgentTrace, LLMStatus } from '../App'
import './AgentTracePanel.css'

interface Props {
  traces: AgentTrace[]
  llmStatus: LLMStatus
  agentValues: Record<string, number>
  advisorCards: AdvisorCard[]
  advisorHistory: AdvisorCard[]
}

interface AgentSummary {
  agentId: string
  agentType: string
  latestTrace: AgentTrace
  counts: Record<string, number>
  value?: number
}

function traceKey(trace: AgentTrace) {
  return `${trace.agent_id}:${trace.trace_step ?? trace.tick}:${trace.final_action ?? 'none'}`
}

function advisorTone(action: string) {
  if (action === '买入' || action === '加仓') return 'bullish'
  if (action === '卖出' || action === '减仓') return 'defensive'
  return 'neutral'
}

function translateAgentType(agentType: string) {
  const labels: Record<string, string> = {
    StrategyAgent: '策略智能体',
    MockStrategyAgent: '模拟策略智能体',
    NewsAgent: '新闻智能体',
    RiskAgent: '风控智能体',
    EvaluatorAgent: '评估智能体',
    AdvisorAgent: '投研智能体',
    MarketMakerAgent: '做市智能体',
    MomentumAgent: '动量智能体',
    RandomAgent: '随机智能体',
    BullAgent: '看多分析智能体',
    BearAgent: '看空分析智能体',
    MockEvaluatorAgent: '模拟评估智能体',
    NoopAgent: '占位智能体',
  }
  return labels[agentType] ?? agentType
}

function translateTraceAction(action: string | null | undefined) {
  const labels: Record<string, string> = {
    submit_order: '下单',
    hold: '观望',
    risk_reject: '风控拒绝',
    risk_pass: '风控通过',
    respond: '回复',
    news_sentiment: '新闻情绪',
    news_error: '新闻异常',
    decision_error: '决策异常',
    advice_only: '仅提供建议',
    evaluation: '评估',
    tool_call_limit_reached: '工具调用超限',
    tool_call_followup_failed: '工具处理失败',
  }
  if (!action) return '暂无'
  return labels[action] ?? action
}

function advisorKey(card: AdvisorCard) {
  return `${card.symbol}:${card.updated_step}:${card.action}:${card.current_price ?? 'na'}`
}

function formatAdvicePerformance(card: AdvisorCard, latestPrice: number | null | undefined) {
  if (card.current_price == null || latestPrice == null || card.current_price === 0) return '暂无'
  const changePct = ((latestPrice - card.current_price) / card.current_price) * 100
  const sign = changePct > 0 ? '+' : ''
  return `${sign}${changePct.toFixed(2)}%`
}

function formatPositionPct(value: number) {
  return `${(value * 100).toFixed(0)}%`
}

export default function AgentTracePanel({ traces, llmStatus, agentValues, advisorCards, advisorHistory }: Props) {
  const agentSummaries = useMemo(() => {
    const grouped = new Map<string, AgentSummary>()
    for (const trace of traces) {
      const existing = grouped.get(trace.agent_id)
      if (!existing) {
        grouped.set(trace.agent_id, {
          agentId: trace.agent_id,
          agentType: trace.agent_type,
          latestTrace: trace,
          counts: { [trace.final_action ?? 'unknown']: 1 },
          value: agentValues[trace.agent_id],
        })
        continue
      }
      existing.latestTrace = trace
      existing.counts[trace.final_action ?? 'unknown'] = (existing.counts[trace.final_action ?? 'unknown'] ?? 0) + 1
      existing.value = agentValues[trace.agent_id]
    }
    return Array.from(grouped.values()).sort((left, right) => {
      const leftTick = left.latestTrace.tick
      const rightTick = right.latestTrace.tick
      return rightTick - leftTick
    })
  }, [traces, agentValues])

  const riskTraces = useMemo(
    () => traces.filter((trace) => trace.agent_type === 'RiskAgent').slice(-6).reverse(),
    [traces],
  )

  const advisorHistoryItems = useMemo(
    () =>
      [...advisorHistory].sort((left, right) => {
        if (right.updated_step !== left.updated_step) return right.updated_step - left.updated_step
        return left.symbol.localeCompare(right.symbol)
      }),
    [advisorHistory],
  )

  const latestAdvisorPriceBySymbol = useMemo(() => {
    const next = new Map<string, number | null>()
    for (const card of advisorCards) next.set(card.symbol, card.current_price ?? null)
    return next
  }, [advisorCards])

  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null)
  const [selectedTraceKey, setSelectedTraceKey] = useState<string | null>(null)
  const [selectedAdvisorKey, setSelectedAdvisorKey] = useState<string | null>(null)

  useEffect(() => {
    if (agentSummaries.length === 0) {
      setSelectedAgentId(null)
      return
    }
    const preferred = agentSummaries.find((summary) => summary.agentType !== 'RiskAgent') ?? agentSummaries[0]
    if (!selectedAgentId || !agentSummaries.some((summary) => summary.agentId === selectedAgentId)) {
      setSelectedAgentId(preferred.agentId)
    }
  }, [agentSummaries, selectedAgentId])

  const selectedAgentTraces = useMemo(
    () => traces.filter((trace) => trace.agent_id === selectedAgentId).slice(-8).reverse(),
    [selectedAgentId, traces],
  )

  useEffect(() => {
    if (selectedAgentTraces.length === 0) {
      setSelectedTraceKey(null)
      return
    }
    if (!selectedTraceKey || !selectedAgentTraces.some((trace) => traceKey(trace) === selectedTraceKey)) {
      setSelectedTraceKey(traceKey(selectedAgentTraces[0]))
    }
  }, [selectedAgentTraces, selectedTraceKey])

  const selectedTrace =
    selectedAgentTraces.find((trace) => traceKey(trace) === selectedTraceKey) ??
    selectedAgentTraces[0] ??
    null
  const selectedSummary = agentSummaries.find((summary) => summary.agentId === selectedAgentId) ?? null
  const selectedRejectCount =
    (selectedSummary?.counts.risk_reject ?? 0) + (selectedSummary?.counts.decision_error ?? 0)
  const selectedAdvisor =
    advisorHistoryItems.find((card) => advisorKey(card) === selectedAdvisorKey) ??
    advisorHistoryItems[0] ??
    null

  useEffect(() => {
    if (advisorHistoryItems.length === 0) {
      setSelectedAdvisorKey(null)
      return
    }
    if (!selectedAdvisorKey || !advisorHistoryItems.some((card) => advisorKey(card) === selectedAdvisorKey)) {
      setSelectedAdvisorKey(advisorKey(advisorHistoryItems[0]))
    }
  }, [advisorHistoryItems, selectedAdvisorKey])

  return (
    <div className="trace-shell">
      <div className="trace-meta-bar">
        <span className={`trace-llm-pill ${llmStatus.enabled ? 'enabled' : llmStatus.requested ? 'pending' : 'disabled'}`}>
          {llmStatus.enabled ? 'LLM 在线' : llmStatus.requested ? 'LLM 请求中' : '规则模式'}
        </span>
      </div>

      <div className="trace-topology">
        <div className="agent-roster">
          <div className="trace-subtitle">智能体列表</div>
          {agentSummaries.length === 0 && <div className="trace-empty compact">等待智能体开始活动。</div>}
          {agentSummaries.map((summary) => (
            <button
              key={summary.agentId}
              className={`agent-card ${summary.agentId === selectedAgentId ? 'active' : ''}`}
              onClick={() => setSelectedAgentId(summary.agentId)}
              type="button"
            >
              <div className="agent-card-top">
                <strong>{summary.agentId}</strong>
                <span>{translateAgentType(summary.agentType)}</span>
              </div>
              <div className="agent-card-grid">
                <span>最近动作：{translateTraceAction(summary.latestTrace.final_action)}</span>
                <span>当前步数：{summary.latestTrace.tick}</span>
                <span>当前权益：{summary.value?.toFixed(2) ?? '暂无'}</span>
                <span>类型：{translateAgentType(summary.agentType)}</span>
              </div>
            </button>
          ))}
        </div>

        <div className="trace-main">
          <div className="trace-decision-grid">
            <div className="trace-timeline">
              <div className="trace-subtitle">决策时间线</div>
              <div className="timeline-list">
                {selectedAgentTraces.length === 0 && <div className="trace-empty compact">选择智能体后查看最近决策。</div>}
                {selectedAgentTraces.map((trace) => (
                  <button
                    key={traceKey(trace)}
                    className={`timeline-item ${traceKey(trace) === selectedTraceKey ? 'active' : ''}`}
                    onClick={() => setSelectedTraceKey(traceKey(trace))}
                    type="button"
                  >
                    <span className="timeline-item-top">
                      <strong>第 {trace.tick} 步</strong>
                      <span>{translateTraceAction(trace.final_action)}</span>
                    </span>
                    <span className="timeline-item-bottom">
                      {trace.final_response || '无返回'}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div className="trace-detail">
              {!selectedTrace && <div className="trace-empty">尚无可展示的 trace。</div>}
              {selectedTrace && (
                <>
                  <div className="trace-summary">
                    <div>
                      <span className="trace-label">智能体</span>
                      <strong>{selectedTrace.agent_id}</strong>
                    </div>
                    <div>
                      <span className="trace-label">类型</span>
                      <strong>{translateAgentType(selectedTrace.agent_type)}</strong>
                    </div>
                    <div>
                      <span className="trace-label">动作</span>
                      <strong>{translateTraceAction(selectedTrace.final_action)}</strong>
                    </div>
                    <div>
                      <span className="trace-label">决策步数</span>
                      <strong>{selectedTrace.trace_step ?? selectedTrace.tick}</strong>
                    </div>
                  </div>

                  {selectedSummary && (
                    <div className="trace-summary trace-summary-secondary trace-summary-secondary-wide">
                      <div>
                        <span className="trace-label">当前权益</span>
                        <strong>{selectedSummary.value?.toFixed(2) ?? '暂无'}</strong>
                      </div>
                      <div>
                        <span className="trace-label">下单次数</span>
                        <strong>{selectedSummary.counts.submit_order ?? 0}</strong>
                      </div>
                      <div>
                        <span className="trace-label">观望次数</span>
                        <strong>{selectedSummary.counts.hold ?? 0}</strong>
                      </div>
                      <div>
                        <span className="trace-label">拒绝次数</span>
                        <strong>{selectedRejectCount}</strong>
                      </div>
                    </div>
                  )}

                  <div className="trace-section trace-result-card">
                    <h3>当前决策</h3>
                    <pre>{selectedTrace.final_response || '暂无'}</pre>
                  </div>
                </>
              )}
            </div>
          </div>

          <div className="trace-audit">
            <div className="trace-subtitle">风控记录</div>
            <div className="risk-list">
              {riskTraces.length === 0 && <div className="trace-empty compact">当前没有风控审计事件。</div>}
              {riskTraces.map((trace) => (
                <div key={traceKey(trace)} className={`risk-item ${trace.final_action === 'risk_reject' ? 'reject' : 'pass'}`}>
                  <strong>{translateTraceAction(trace.final_action)}</strong>
                  <span>{trace.final_response}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="advisor-placeholder">
        <div className="advisor-shell-header">
          <span className="trace-subtitle">投研建议</span>
        </div>
        {advisorHistoryItems.length === 0 && <span>当前没有模拟投研建议。</span>}
        {advisorHistoryItems.length > 0 && (
          <div className="advisor-shell">
            <div className="advisor-history">
              <div className="trace-subtitle">建议历史</div>
              <div className="advisor-history-list">
                {advisorHistoryItems.map((card) => (
                  <button
                    key={advisorKey(card)}
                    className={`advisor-history-item ${advisorTone(card.action)} ${advisorKey(card) === selectedAdvisorKey ? 'active' : ''}`}
                    onClick={() => setSelectedAdvisorKey(advisorKey(card))}
                    type="button"
                  >
                    <span className="advisor-history-top">
                      <strong>{card.symbol}</strong>
                      <span>{card.action}</span>
                    </span>
                    <span className="advisor-history-bottom">
                      {card.time_horizon} · 置信度 {card.confidence}% · 当前表现 {formatAdvicePerformance(card, latestAdvisorPriceBySymbol.get(card.symbol))}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div className="advisor-detail">
              {!selectedAdvisor && <div className="trace-empty compact">选择一条建议查看详情。</div>}
              {selectedAdvisor && (
                <>
                  <div className={`advisor-card advisor-card-${advisorTone(selectedAdvisor.action)}`}>
                    <div className="advisor-card-header">
                      <div>
                        <strong>{selectedAdvisor.symbol}</strong>
                        <span>{selectedAdvisor.time_horizon}</span>
                      </div>
                      <div className="advisor-card-header-right">
                        <span className="advisor-badge">{selectedAdvisor.action}</span>
                        <span>{selectedAdvisor.confidence}%</span>
                      </div>
                    </div>
                    <div className="advisor-card-grid">
                      <span><strong>参考价格</strong>{selectedAdvisor.current_price ?? '暂无'}</span>
                      <span><strong>建议仓位</strong>{formatPositionPct(selectedAdvisor.recommended_position_pct)}</span>
                      <span><strong>止损位</strong>{selectedAdvisor.stop_loss ?? '暂无'}</span>
                      <span><strong>止盈位</strong>{selectedAdvisor.take_profit ?? '暂无'}</span>
                    </div>
                    <div className="advisor-performance-strip">
                      <span>当前表现 {formatAdvicePerformance(selectedAdvisor, latestAdvisorPriceBySymbol.get(selectedAdvisor.symbol))}</span>
                      <span>第 {selectedAdvisor.updated_step} 步生成</span>
                    </div>
                    <div className="advisor-note-stack">
                      <div className="advisor-note-card">
                        <span className="trace-label">核心理由</span>
                        <p>{selectedAdvisor.reason}</p>
                      </div>
                      <div className="advisor-note-grid">
                        <div className="advisor-note-card">
                          <span className="trace-label">主要风险</span>
                          <p>{selectedAdvisor.risk}</p>
                        </div>
                        <div className="advisor-note-card">
                          <span className="trace-label">反方观点</span>
                          <p>{selectedAdvisor.counter_view}</p>
                        </div>
                        <div className="advisor-note-card advisor-note-card-wide">
                          <span className="trace-label">触发条件</span>
                          <p>{selectedAdvisor.trigger}</p>
                        </div>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
