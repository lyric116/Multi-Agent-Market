import './ConnectionStatus.css'
import type { RuntimeStatus } from '../App'

interface Props {
  connected: boolean
  step: number
  runtimeStatus: RuntimeStatus
}

function buildRuntimeLabel(runtimeStatus: RuntimeStatus): string | null {
  if (runtimeStatus.stage === 'llm' && runtimeStatus.agent_id && runtimeStatus.llm_phase) {
    return `${runtimeStatus.agent_id} · ${runtimeStatus.llm_phase} · ${Math.round(runtimeStatus.phase_elapsed_s)}s`
  }
  if (runtimeStatus.stage === 'agent' && runtimeStatus.agent_id) {
    return `${runtimeStatus.agent_id} · ${Math.round(runtimeStatus.phase_elapsed_s)}s`
  }
  if (runtimeStatus.stage === 'paused') {
    return `paused · step ${runtimeStatus.completed_step}`
  }
  if (runtimeStatus.stage === 'bootstrapping') {
    return 'bootstrapping'
  }
  return null
}

export default function ConnectionStatus({ connected, step, runtimeStatus }: Props) {
  const runtimeLabel = buildRuntimeLabel(runtimeStatus)

  return (
    <div className={`connection-status ${connected ? 'connected' : 'disconnected'}`}>
      <span className="status-dot" />
      <span className="status-text">
        {connected ? 'LIVE' : '离线'}
      </span>
      {step > 0 && <span className="status-step">Step {step}</span>}
      {runtimeLabel && <span className="status-runtime">{runtimeLabel}</span>}
    </div>
  )
}
