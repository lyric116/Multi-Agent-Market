import { useEffect, useMemo, useState } from 'react'
import type { AgentTrace, LLMStatus } from '../App'
import './AgentTracePanel.css'

interface Props {
  traces: AgentTrace[]
  llmStatus: LLMStatus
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

export default function AgentTracePanel({ traces, llmStatus }: Props) {
  const recentTraces = useMemo(() => [...traces].slice(-10).reverse(), [traces])
  const [selectedTraceKey, setSelectedTraceKey] = useState<string | null>(null)

  useEffect(() => {
    if (recentTraces.length === 0) {
      setSelectedTraceKey(null)
      return
    }
    if (!selectedTraceKey || !recentTraces.some((trace) => traceKey(trace) === selectedTraceKey)) {
      setSelectedTraceKey(traceKey(recentTraces[0]))
    }
  }, [recentTraces, selectedTraceKey])

  const selectedTrace = recentTraces.find((trace) => traceKey(trace) === selectedTraceKey) ?? recentTraces[0] ?? null

  return (
    <div className="trace-shell">
      <div className="trace-meta-bar">
        <span className={`trace-llm-pill ${llmStatus.enabled ? 'enabled' : llmStatus.requested ? 'pending' : 'disabled'}`}>
          {llmStatus.enabled ? 'LLM 在线' : llmStatus.requested ? 'LLM 请求中' : '规则模式'}
        </span>
        {llmStatus.reason && <span className="trace-runtime-note">{llmStatus.reason}</span>}
      </div>

      <div className="trace-layout">
        <div className="trace-history">
          {recentTraces.length === 0 && (
            <div className="trace-empty">等待 Agent 产生新的决策 trace。</div>
          )}
          {recentTraces.map((trace) => (
            <button
              key={traceKey(trace)}
              className={`trace-history-item ${traceKey(trace) === selectedTraceKey ? 'active' : ''}`}
              onClick={() => setSelectedTraceKey(traceKey(trace))}
              type="button"
            >
              <span className="trace-history-top">
                <strong>{trace.agent_id}</strong>
                <span>Tick {trace.tick}</span>
              </span>
              <span className="trace-history-bottom">
                <span>{trace.final_action ?? 'unknown'}</span>
                {trace.errors.length > 0 && <span className="trace-error-count">{trace.errors.length} err</span>}
              </span>
            </button>
          ))}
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
    </div>
  )
}
