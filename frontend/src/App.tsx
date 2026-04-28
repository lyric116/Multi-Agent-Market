import { useCallback, useEffect, useRef, useState } from 'react'
import ConnectionStatus from './components/ConnectionStatus'
import ControlButtons from './components/ControlButtons'
import PriceChart from './components/PriceChart'
import TradeHistoryPanel from './components/TradeHistoryPanel'
import AgentPnLPanel from './components/AgentPnLPanel'
import AgentTracePanel from './components/AgentTracePanel'
import './App.css'

export interface LLMStatus {
  requested: boolean
  configured: boolean
  enabled: boolean
  provider: string
  model_name: string | null
  reason: string | null
}

export interface RuntimeStatus {
  state: string
  stage: string
  total_steps: number | null
  current_step: number
  completed_step: number
  agent_id: string | null
  agent_type: string | null
  llm_phase: string | null
  provider: string | null
  model_name: string | null
  message: string | null
  last_event: string | null
  details: Record<string, unknown>
  phase_started_at: number
  updated_at: number
  heartbeat_at: number
  phase_elapsed_s: number
  update_age_s: number
  heartbeat_age_s: number
}

export interface AgentTrace {
  tick: number
  trace_step?: number
  agent_id: string
  agent_type: string
  provider?: string | null
  model_name?: string | null
  initial_thought?: string | null
  final_action?: string | null
  final_response?: string | null
  errors: string[]
  tool_calls: Array<Record<string, unknown>>
  tool_results: Array<Record<string, unknown>>
  observation: Record<string, unknown>
  parsed_action?: Record<string, unknown> | null
  order_id?: string | null
  num_trades?: number | null
  trace: Record<string, unknown>
}

export interface AdvisorCard {
  symbol: string
  current_price: number | null
  action: string
  time_horizon: string
  confidence: number
  recommended_position_pct: number
  stop_loss: number | null
  take_profit: number | null
  reason: string
  risk: string
  counter_view: string
  trigger: string
  data_summary: string
  disclaimer: string
  status: string
  analysis_mode: string
  updated_step: number
  indicators?: Record<string, unknown>
}

export interface TickData {
  type: string
  step: number
  prices: Record<string, number>
  spreads: Record<string, number>
  trades: Array<{
    symbol: string
    side: string
    price: number
    quantity: number
    step: number
  }>
  agent_values: Record<string, number>
  news: Array<{
    symbol: string
    news: string
    step: number
    change_pct: number
  }>
  agent_traces: AgentTrace[]
  advisor_cards: AdvisorCard[]
  advisor_history: AdvisorCard[]
  llm_status: LLMStatus
  runtime_status: RuntimeStatus
}

interface StatusPayload extends TickData {
  active: boolean
  paused: boolean
}

interface StartConfig {
  symbols: string[]
  steps: number
  initial_cash: number
  enable_llm_agents: boolean
  enable_news_agent: boolean
  enable_risk_agent: boolean
  enable_evaluator_agent: boolean
  enable_advisor_agent: boolean
  llm_allow_live_trading: boolean
  llm_max_tool_calls: number
}

const PAGE_HOST = window.location.hostname
const HTTP_SCHEME = window.location.protocol === 'https:' ? 'https' : 'http'
const WS_SCHEME = window.location.protocol === 'https:' ? 'wss' : 'ws'
const API_BASE = import.meta.env.VITE_API_BASE ?? `${HTTP_SCHEME}://${PAGE_HOST}:8000`
const WS_BASE_URL = import.meta.env.VITE_WS_URL ?? `${WS_SCHEME}://${PAGE_HOST}:8000/ws/sim`
const SIM_API_TOKEN = import.meta.env.VITE_SIM_API_TOKEN ?? window.localStorage.getItem('sim_api_token') ?? ''
const DEFAULT_LLM_STATUS: LLMStatus = {
  requested: false,
  configured: false,
  enabled: false,
  provider: '',
  model_name: null,
  reason: null,
}
const DEFAULT_RUNTIME_STATUS: RuntimeStatus = {
  state: 'idle',
  stage: 'idle',
  total_steps: null,
  current_step: 0,
  completed_step: 0,
  agent_id: null,
  agent_type: null,
  llm_phase: null,
  provider: null,
  model_name: null,
  message: null,
  last_event: null,
  details: {},
  phase_started_at: 0,
  updated_at: 0,
  heartbeat_at: 0,
  phase_elapsed_s: 0,
  update_age_s: 0,
  heartbeat_age_s: 0,
}
const RECONNECT_DELAY_MS = 2000
const STATUS_POLL_INTERVAL_MS = 5000
const WS_PING_INTERVAL_MS = 10000
const DEFAULT_CONFIG: StartConfig = {
  symbols: ['AAPL', 'TSLA', 'SPY'],
  steps: 200,
  initial_cash: 100000,
  enable_llm_agents: false,
  enable_news_agent: true,
  enable_risk_agent: false,
  enable_evaluator_agent: false,
  enable_advisor_agent: true,
  llm_allow_live_trading: false,
  llm_max_tool_calls: 5,
}

function buildAuthHeaders(includeJsonContentType = false): Record<string, string> {
  const headers: Record<string, string> = {}
  if (includeJsonContentType) {
    headers['Content-Type'] = 'application/json'
  }
  if (SIM_API_TOKEN) {
    headers.Authorization = `Bearer ${SIM_API_TOKEN}`
  }
  return headers
}

function buildWsUrl(): string {
  if (!SIM_API_TOKEN) {
    return WS_BASE_URL
  }
  const url = new URL(WS_BASE_URL)
  url.searchParams.set('token', SIM_API_TOKEN)
  return url.toString()
}

function App() {
  const [wsConnected, setWsConnected] = useState(false)
  const [simActive, setSimActive] = useState(false)
  const [simPaused, setSimPaused] = useState(false)
  const [tick, setTick] = useState<TickData | null>(null)
  const [config, setConfig] = useState<StartConfig>(DEFAULT_CONFIG)
  const [priceHistory, setPriceHistory] = useState<Record<string, Array<{ x: number; y: number }>>>({})
  const [trades, setTrades] = useState<TickData['trades']>([])
  const [agentValues, setAgentValues] = useState<Record<string, number>>({})
  const [news, setNews] = useState<TickData['news']>([])
  const [agentTraces, setAgentTraces] = useState<AgentTrace[]>([])
  const [advisorCards, setAdvisorCards] = useState<AdvisorCard[]>([])
  const [advisorHistory, setAdvisorHistory] = useState<AdvisorCard[]>([])
  const [llmStatus, setLlmStatus] = useState<LLMStatus>(DEFAULT_LLM_STATUS)
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus>(DEFAULT_RUNTIME_STATUS)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimerRef = useRef<number | null>(null)
  const pingTimerRef = useRef<number | null>(null)
  const mountedRef = useRef(true)

  const applyTickData = useCallback((data: TickData) => {
    setTick(data)
    setPriceHistory((prev) => {
      const next = { ...prev }
      for (const [sym, price] of Object.entries(data.prices)) {
        const series = next[sym] ? [...next[sym]] : []
        const nextPoint = { x: data.step, y: price }
        if (series.length > 0 && series[series.length - 1].x === data.step) {
          series[series.length - 1] = nextPoint
        } else {
          series.push(nextPoint)
        }
        next[sym] = series
      }
      return next
    })
    setTrades(data.trades)
    setAgentValues(data.agent_values)
    setNews(data.news)
    setAgentTraces(data.agent_traces ?? [])
    setAdvisorCards(data.advisor_cards ?? [])
    setAdvisorHistory(data.advisor_history ?? [])
    setLlmStatus(data.llm_status ?? DEFAULT_LLM_STATUS)
    setRuntimeStatus(data.runtime_status ?? DEFAULT_RUNTIME_STATUS)
  }, [])

  const clearReconnectTimer = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
  }, [])

  const clearPingTimer = useCallback(() => {
    if (pingTimerRef.current !== null) {
      window.clearInterval(pingTimerRef.current)
      pingTimerRef.current = null
    }
  }, [])

  const syncStatus = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/status`, {
        cache: 'no-store',
        headers: buildAuthHeaders(),
      })
      if (!response.ok) return
      const data: StatusPayload = await response.json()
      setSimActive(data.active)
      setSimPaused(data.paused)
      applyTickData({
        type: data.type,
        step: data.step,
        prices: data.prices,
        spreads: data.spreads,
        trades: data.trades,
        agent_values: data.agent_values,
        news: data.news,
        agent_traces: data.agent_traces ?? [],
        advisor_cards: data.advisor_cards ?? [],
        advisor_history: data.advisor_history ?? [],
        llm_status: data.llm_status ?? DEFAULT_LLM_STATUS,
        runtime_status: data.runtime_status ?? DEFAULT_RUNTIME_STATUS,
      })
    } catch {
      // 网络抖动时由下一次轮询或重连兜底
    }
  }, [applyTickData])

  const connectWS = useCallback(() => {
    if (!mountedRef.current) return
    if (wsRef.current && (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING)) {
      return
    }

    clearReconnectTimer()
    const ws = new WebSocket(buildWsUrl())
    wsRef.current = ws

    const scheduleReconnect = () => {
      if (!mountedRef.current || reconnectTimerRef.current !== null) return
      reconnectTimerRef.current = window.setTimeout(() => {
        reconnectTimerRef.current = null
        void syncStatus()
        connectWS()
      }, RECONNECT_DELAY_MS)
    }

    ws.onopen = () => {
      setWsConnected(true)
      clearPingTimer()
      void syncStatus()
      pingTimerRef.current = window.setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send('ping')
        }
      }, WS_PING_INTERVAL_MS)
    }

    ws.onclose = () => {
      setWsConnected(false)
      clearPingTimer()
      if (wsRef.current === ws) {
        wsRef.current = null
      }
      scheduleReconnect()
    }

    ws.onerror = () => {
      setWsConnected(false)
      clearPingTimer()
      try {
        ws.close()
      } catch {
        scheduleReconnect()
      }
    }

    ws.onmessage = (event) => {
      if (event.data === 'pong') return
      const data = JSON.parse(event.data) as TickData | { type: string; llm_status?: LLMStatus; runtime_status?: RuntimeStatus }
      if (data.type === 'done') {
        if ('prices' in data && 'spreads' in data && 'trades' in data && 'agent_values' in data && 'news' in data) {
          applyTickData(data as TickData)
        }
        setSimActive(false)
        if (data.llm_status) setLlmStatus(data.llm_status)
        if (data.runtime_status) setRuntimeStatus(data.runtime_status)
        void syncStatus()
        return
      }
      if (data.type === 'error') {
        if ('prices' in data && 'spreads' in data && 'trades' in data && 'agent_values' in data && 'news' in data) {
          applyTickData(data as TickData)
        }
        setSimActive(false)
        if (data.llm_status) setLlmStatus(data.llm_status)
        if (data.runtime_status) setRuntimeStatus(data.runtime_status)
        void syncStatus()
        return
      }
      setSimActive(true)
      applyTickData(data as TickData)
    }
  }, [applyTickData, clearPingTimer, clearReconnectTimer, syncStatus])

  useEffect(() => {
    mountedRef.current = true
    connectWS()
    void syncStatus()
    return () => {
      mountedRef.current = false
      clearReconnectTimer()
      clearPingTimer()
      wsRef.current?.close()
      wsRef.current = null
    }
  }, [clearPingTimer, clearReconnectTimer, connectWS, syncStatus])

  useEffect(() => {
    const pollId = window.setInterval(() => {
      if (simActive || !wsConnected) {
        void syncStatus()
      }
    }, STATUS_POLL_INTERVAL_MS)

    return () => window.clearInterval(pollId)
  }, [simActive, syncStatus, wsConnected])

  const updateConfig = <K extends keyof StartConfig>(key: K, value: StartConfig[K]) => {
    setConfig((prev) => ({ ...prev, [key]: value }))
  }

  const handleStart = async () => {
    setPriceHistory({})
    setTrades([])
    setAgentValues({})
    setNews([])
    setAgentTraces([])
    setAdvisorCards([])
    setAdvisorHistory([])
    setTick(null)
    setRuntimeStatus(DEFAULT_RUNTIME_STATUS)
    const response = await fetch(`${API_BASE}/api/start`, {
      method: 'POST',
      headers: buildAuthHeaders(true),
      body: JSON.stringify(config),
    })
    const payload = await response.json()
    setLlmStatus(payload.llm_status ?? DEFAULT_LLM_STATUS)
    setRuntimeStatus(payload.runtime_status ?? DEFAULT_RUNTIME_STATUS)
    setSimActive(true)
    setSimPaused(false)
    connectWS()
    void syncStatus()
  }

  const handlePause = async () => {
    await fetch(`${API_BASE}/api/pause`, {
      method: 'POST',
      headers: buildAuthHeaders(),
    })
    setSimPaused(true)
  }

  const handleResume = async () => {
    await fetch(`${API_BASE}/api/resume`, {
      method: 'POST',
      headers: buildAuthHeaders(),
    })
    setSimPaused(false)
  }

  return (
    <div className="app">
      <header className="dashboard-header">
        <div className="header-left">
          <h1 className="logo">NEXUS EXCHANGE</h1>
          <span className="header-sub">多智能体仿真系统</span>
        </div>
        <div className="header-right">
          <ConnectionStatus connected={wsConnected} step={tick?.step ?? 0} runtimeStatus={runtimeStatus} />
          <ControlButtons
            active={simActive}
            paused={simPaused}
            onStart={handleStart}
            onPause={handlePause}
            onResume={handleResume}
          />
        </div>
      </header>

      <section className="control-deck">
        <div className="panel config-panel">
          <div className="panel-header">
            <span className="panel-title">运行配置</span>
            <span className={`llm-state ${llmStatus.enabled ? 'ready' : llmStatus.requested ? 'warn' : 'idle'}`}>
              {llmStatus.enabled ? 'LLM 已注册' : llmStatus.requested ? 'LLM 待确认' : '规则模式'}
            </span>
          </div>
          <div className="config-grid">
            <label className="config-field">
              <span>运行步数</span>
              <input
                type="number"
                min={1}
                value={config.steps}
                onChange={(event) => updateConfig('steps', Number(event.target.value))}
              />
            </label>
            <label className="config-field">
              <span>初始资金</span>
              <input
                type="number"
                min={1000}
                step={1000}
                value={config.initial_cash}
                onChange={(event) => updateConfig('initial_cash', Number(event.target.value))}
              />
            </label>
            <label className="config-field">
              <span>最大工具调用</span>
              <input
                type="number"
                min={1}
                max={10}
                value={config.llm_max_tool_calls}
                onChange={(event) => updateConfig('llm_max_tool_calls', Number(event.target.value))}
              />
            </label>
            <div className="config-symbols">
              <span>交易标的</span>
              <div className="symbol-chip-row">
                {config.symbols.map((symbol) => (
                  <span key={symbol} className="symbol-chip">{symbol}</span>
                ))}
              </div>
            </div>
          </div>
          <div className="toggle-grid">
            <label className="config-toggle">
              <input
                type="checkbox"
                checked={config.enable_llm_agents}
                onChange={(event) => updateConfig('enable_llm_agents', event.target.checked)}
              />
              <span>启用策略智能体</span>
            </label>
            <label className="config-toggle">
              <input
                type="checkbox"
                checked={config.enable_news_agent}
                onChange={(event) => updateConfig('enable_news_agent', event.target.checked)}
              />
              <span>启用新闻智能体</span>
            </label>
            <label className="config-toggle">
              <input
                type="checkbox"
                checked={config.enable_evaluator_agent}
                onChange={(event) => updateConfig('enable_evaluator_agent', event.target.checked)}
              />
              <span>启用评估智能体</span>
            </label>
            <label className="config-toggle">
              <input
                type="checkbox"
                checked={config.enable_risk_agent}
                onChange={(event) => updateConfig('enable_risk_agent', event.target.checked)}
              />
              <span>启用风控智能体</span>
            </label>
            <label className="config-toggle">
              <input
                type="checkbox"
                checked={config.enable_advisor_agent}
                onChange={(event) => updateConfig('enable_advisor_agent', event.target.checked)}
              />
              <span>启用投研智能体</span>
            </label>
            <label className="config-toggle">
              <input
                type="checkbox"
                checked={config.llm_allow_live_trading}
                onChange={(event) => updateConfig('llm_allow_live_trading', event.target.checked)}
              />
              <span>允许真实下单</span>
            </label>
          </div>
        </div>
      </section>

      {news.length > 0 && (
        <div className="news-ticker">
          {news.map((item, index) => (
            <span key={index} className={`news-item ${item.change_pct >= 0 ? 'up' : 'down'}`}>
              [{item.symbol}] {item.news}
            </span>
          ))}
        </div>
      )}

      <main className="dashboard-grid">
        <div className="panel price-panel">
          <div className="panel-header">
            <span className="panel-title">价格走势</span>
            <span className="panel-badge">实时</span>
          </div>
          <PriceChart data={priceHistory} />
        </div>

        <div className="panel trades-panel">
          <div className="panel-header">
            <span className="panel-title">成交记录</span>
            <span className="panel-badge">{trades.length}</span>
          </div>
          <TradeHistoryPanel trades={trades} />
        </div>

        <div className="panel pnl-panel">
          <div className="panel-header">
            <span className="panel-title">智能体权益</span>
          </div>
          <AgentPnLPanel values={agentValues} />
        </div>

        <div className="panel trace-panel">
          <div className="panel-header">
            <span className="panel-title">智能体决策</span>
            <span className="panel-badge">{agentTraces.length}</span>
          </div>
          <AgentTracePanel
            traces={agentTraces}
            llmStatus={llmStatus}
            agentValues={agentValues}
            advisorCards={advisorCards}
            advisorHistory={advisorHistory}
          />
        </div>
      </main>
    </div>
  )
}

export default App
