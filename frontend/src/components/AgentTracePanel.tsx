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
  traceCount: number
  counts: Record<string, number>
  value?: number
}

function traceKey(trace: AgentTrace) {
  return `${trace.agent_id}:${trace.trace_step ?? trace.tick}:${trace.final_action ?? 'none'}`
}

function formatData(value: unknown) {
  if (value == null) return 'n/a'
  try {
    return JSON.stringify(value, null, 2)
  } catch {
    return String(value)
  }
}

function advisorTone(action: string) {
  if (action === '买入' || action === '加仓') return 'bullish'
  if (action === '卖出' || action === '减仓') return 'defensive'
  return 'neutral'
}

function advisorKey(card: AdvisorCard) {
  return `${card.symbol}:${card.updated_step}:${card.action}:${card.current_price ?? 'na'}`
}

function formatAdvicePerformance(card: AdvisorCard, latestPrice: number | null | undefined) {
  if (card.current_price == null || latestPrice == null || card.current_price === 0) return 'n/a'
  const changePct = ((latestPrice - card.current_price) / card.current_price) * 100
  const sign = changePct > 0 ? '+' : ''
  return `${sign}${changePct.toFixed(2)}%`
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
          traceCount: 1,
          counts: { [trace.final_action ?? 'unknown']: 1 },
          value: agentValues[trace.agent_id],
        })
        continue
      }
      existing.traceCount += 1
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
        {llmStatus.reason && <span className="trace-runtime-note">{llmStatus.reason}</span>}
      </div>

      <div className="trace-topology">
        <div className="agent-roster">
          <div className="trace-subtitle">Agent List</div>
          {agentSummaries.length === 0 && <div className="trace-empty compact">等待 Agent 产生活动。</div>}
          {agentSummaries.map((summary) => (
            <button
              key={summary.agentId}
              className={`agent-card ${summary.agentId === selectedAgentId ? 'active' : ''}`}
              onClick={() => setSelectedAgentId(summary.agentId)}
              type="button"
            >
              <div className="agent-card-top">
                <strong>{summary.agentId}</strong>
                <span>{summary.agentType}</span>
              </div>
              <div className="agent-card-grid">
                <span>Latest: {summary.latestTrace.final_action ?? 'n/a'}</span>
                <span>Traces: {summary.traceCount}</span>
                <span>Value: {summary.value?.toFixed(2) ?? 'n/a'}</span>
                <span>Errors: {summary.latestTrace.errors.length}</span>
              </div>
            </button>
          ))}
        </div>

        <div className="trace-timeline">
          <div className="trace-subtitle">Timeline</div>
          {selectedSummary && (
            <div className="trace-summary trace-summary-secondary">
              <div>
                <span className="trace-label">Submit</span>
                <strong>{selectedSummary.counts.submit_order ?? 0}</strong>
              </div>
              <div>
                <span className="trace-label">Hold</span>
                <strong>{selectedSummary.counts.hold ?? 0}</strong>
              </div>
              <div>
                <span className="trace-label">Errors</span>
                <strong>{selectedSummary.counts.decision_error ?? 0}</strong>
              </div>
            </div>
          )}
          <div className="timeline-list">
            {selectedAgentTraces.length === 0 && <div className="trace-empty compact">选择 Agent 后查看最近决策。</div>}
            {selectedAgentTraces.map((trace) => (
              <button
                key={traceKey(trace)}
                className={`timeline-item ${traceKey(trace) === selectedTraceKey ? 'active' : ''}`}
                onClick={() => setSelectedTraceKey(traceKey(trace))}
                type="button"
              >
                <span className="timeline-item-top">
                  <strong>Tick {trace.tick}</strong>
                  <span>{trace.final_action ?? 'n/a'}</span>
                </span>
                <span className="timeline-item-bottom">
                  {trace.final_response || '无返回'}
                </span>
              </button>
            ))}
          </div>

          <div className="trace-subtitle">Risk Audit</div>
          <div className="risk-list">
            {riskTraces.length === 0 && <div className="trace-empty compact">当前没有风控审计事件。</div>}
            {riskTraces.map((trace) => (
              <div key={traceKey(trace)} className={`risk-item ${trace.final_action === 'risk_reject' ? 'reject' : 'pass'}`}>
                <strong>{trace.final_action}</strong>
                <span>{trace.final_response}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="trace-detail">
          {!selectedTrace && <div className="trace-empty">尚无可展示的 trace。</div>}
          {selectedTrace && (
            <>
              <div className="trace-summary">
                <div>
                  <span className="trace-label">Agent</span>
                  <strong>{selectedTrace.agent_id}</strong>
                </div>
                <div>
                  <span className="trace-label">Type</span>
                  <strong>{selectedTrace.agent_type}</strong>
                </div>
                <div>
                  <span className="trace-label">Action</span>
                  <strong>{selectedTrace.final_action ?? 'n/a'}</strong>
                </div>
                <div>
                  <span className="trace-label">Trace Step</span>
                  <strong>{selectedTrace.trace_step ?? selectedTrace.tick}</strong>
                </div>
              </div>

              <div className="trace-section">
                <h3>Observation</h3>
                <pre>{formatData(selectedTrace.observation)}</pre>
              </div>

              <div className="trace-section">
                <h3>Thought</h3>
                <pre>{selectedTrace.initial_thought || 'n/a'}</pre>
              </div>

              <div className="trace-section">
                <h3>Tool Calls</h3>
                <pre>{formatData(selectedTrace.tool_calls)}</pre>
              </div>

              <div className="trace-section">
                <h3>Tool Results</h3>
                <pre>{formatData(selectedTrace.tool_results)}</pre>
              </div>

              <div className="trace-section">
                <h3>Result</h3>
                <pre>{selectedTrace.final_response || 'n/a'}</pre>
              </div>

              {(selectedTrace.parsed_action || selectedTrace.order_id || selectedTrace.num_trades) && (
                <div className="trace-summary trace-summary-secondary">
                  {selectedTrace.parsed_action && (
                    <div>
                      <span className="trace-label">Parsed Action</span>
                      <strong>{formatData(selectedTrace.parsed_action)}</strong>
                    </div>
                  )}
                  {selectedTrace.order_id && (
                    <div>
                      <span className="trace-label">Order ID</span>
                      <strong>{selectedTrace.order_id}</strong>
                    </div>
                  )}
                  {selectedTrace.num_trades != null && (
                    <div>
                      <span className="trace-label">Trades</span>
                      <strong>{selectedTrace.num_trades}</strong>
                    </div>
                  )}
                </div>
              )}

              {selectedTrace.errors.length > 0 && (
                <div className="trace-section trace-errors">
                  <h3>Errors</h3>
                  <pre>{formatData(selectedTrace.errors)}</pre>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      <div className="advisor-placeholder">
        <div className="advisor-shell-header">
          <span className="trace-subtitle">Advisor Cards</span>
          <span>Current {advisorCards.length} / History {advisorHistoryItems.length}</span>
        </div>
        {advisorHistoryItems.length === 0 && <span>当前没有模拟投研建议。</span>}
        {advisorHistoryItems.length > 0 && (
          <div className="advisor-shell">
            <div className="advisor-history">
              <div className="trace-subtitle">Advice History</div>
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
                      Step {card.updated_step} · {card.confidence}% · 后验 {formatAdvicePerformance(card, latestAdvisorPriceBySymbol.get(card.symbol))}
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
                        <span>{selectedAdvisor.time_horizon} · Step {selectedAdvisor.updated_step}</span>
                      </div>
                      <div className="advisor-card-header-right">
                        <span className="advisor-badge">{selectedAdvisor.action}</span>
                        <span>{selectedAdvisor.confidence}%</span>
                      </div>
                    </div>
                    <div className="advisor-card-grid">
                      <span>建议现价 {selectedAdvisor.current_price ?? 'n/a'}</span>
                      <span>建议仓位 {(selectedAdvisor.recommended_position_pct * 100).toFixed(0)}%</span>
                      <span>止损 {selectedAdvisor.stop_loss ?? 'n/a'}</span>
                      <span>止盈 {selectedAdvisor.take_profit ?? 'n/a'}</span>
                    </div>
                    <div className="advisor-performance-strip">
                      <span>当前对比 {formatAdvicePerformance(selectedAdvisor, latestAdvisorPriceBySymbol.get(selectedAdvisor.symbol))}</span>
                      <span>状态 {selectedAdvisor.status}</span>
                    </div>
                    <p><strong>理由：</strong>{selectedAdvisor.reason}</p>
                    <p><strong>风险：</strong>{selectedAdvisor.risk}</p>
                    <p><strong>反方观点：</strong>{selectedAdvisor.counter_view}</p>
                    <p><strong>触发条件：</strong>{selectedAdvisor.trigger}</p>
                    <p className="advisor-data-summary">{selectedAdvisor.data_summary}</p>
                  </div>

                  {selectedAdvisor.indicators && (
                    <div className="advisor-indicator-grid">
                      <div className="trace-section">
                        <h3>Market Indicators</h3>
                        <pre>{formatData((selectedAdvisor.indicators as Record<string, unknown>).market)}</pre>
                      </div>
                      <div className="trace-section">
                        <h3>Technical Indicators</h3>
                        <pre>{formatData((selectedAdvisor.indicators as Record<string, unknown>).technical)}</pre>
                      </div>
                      <div className="trace-section">
                        <h3>Behavior Indicators</h3>
                        <pre>{formatData((selectedAdvisor.indicators as Record<string, unknown>).agent_behavior)}</pre>
                      </div>
                      <div className="trace-section">
                        <h3>Risk / News</h3>
                        <pre>{formatData({
                          risk: (selectedAdvisor.indicators as Record<string, unknown>).risk,
                          news: (selectedAdvisor.indicators as Record<string, unknown>).news,
                        })}</pre>
                      </div>
                    </div>
                  )}

                  <div className="advisor-disclaimer-bar">{selectedAdvisor.disclaimer}</div>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
