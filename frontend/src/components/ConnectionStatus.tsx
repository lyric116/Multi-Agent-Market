import './ConnectionStatus.css'
import type { RuntimeStatus } from '../App'

interface Props {
  connected: boolean
  step: number
  runtimeStatus: RuntimeStatus
}

function translateLlmPhase(phase: string | null): string | null {
  if (!phase) return null
  const labels: Record<string, string> = {
    news_think: '新闻分析',
    strategy_think: '策略决策',
    evaluation_think: '结果评估',
    initial_think: '初始推理',
    tool_followup: '工具处理',
  }
  return labels[phase] ?? phase
}

function buildRuntimeLabel(runtimeStatus: RuntimeStatus): string | null {
  if (runtimeStatus.stage === 'llm' && runtimeStatus.agent_id && runtimeStatus.llm_phase) {
    return `${runtimeStatus.agent_id} · ${translateLlmPhase(runtimeStatus.llm_phase)}`
  }
  if (runtimeStatus.stage === 'agent' && runtimeStatus.agent_id) {
    return runtimeStatus.agent_id
  }
  if (runtimeStatus.stage === 'paused') {
    return `已暂停 · 第 ${runtimeStatus.completed_step} 步`
  }
  if (runtimeStatus.stage === 'bootstrapping') {
    return '初始化中'
  }
  return null
}

export default function ConnectionStatus({ connected, step, runtimeStatus }: Props) {
  const runtimeLabel = buildRuntimeLabel(runtimeStatus)

  return (
    <div className={`connection-status ${connected ? 'connected' : 'disconnected'}`}>
      <span className="status-dot" />
      <span className="status-text">
        {connected ? '在线' : '离线'}
      </span>
      {step > 0 && <span className="status-step">第 {step} 步</span>}
      {runtimeLabel && <span className="status-runtime">{runtimeLabel}</span>}
    </div>
  )
}
