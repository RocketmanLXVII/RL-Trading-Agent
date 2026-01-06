import React, { useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, AreaChart, Area, BarChart, Bar } from 'recharts';
import { Play, RotateCcw, ChevronDown, Activity, TrendingUp, ShieldAlert, BarChart3, Database, Calendar, Layers, Zap } from 'lucide-react';
import { DataPoint, SimulationMetrics, BacktestPeriod, RollingWindowResult, ScenarioType } from '../types';

enum ViewMode {
  STANDARD = 'Standard Simulation',
  ROLLING = 'Rolling Window Analysis',
  SCENARIO = 'Stress Scenario',
}

const Simulation: React.FC = () => {
  // Global Controls
  const [period, setPeriod] = useState<BacktestPeriod>(BacktestPeriod.VALIDATION);
  const [viewMode, setViewMode] = useState<ViewMode>(ViewMode.STANDARD);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Standard / Date Filter Controls
  const [dateStart, setDateStart] = useState<string>('');
  const [dateEnd, setDateEnd] = useState<string>('');

  // Scenario Controls
  const [scenario, setScenario] = useState<ScenarioType>(ScenarioType.FLASH_CRASH);

  // Data State
  const [data, setData] = useState<DataPoint[]>([]);
  const [rollingData, setRollingData] = useState<RollingWindowResult[]>([]);
  const [serverMetrics, setServerMetrics] = useState<SimulationMetrics | null>(null);

  const handleRun = async () => {
    setIsRunning(true);
    setError(null);
    setData([]);
    setRollingData([]);
    setServerMetrics(null);

    const modeId = period === BacktestPeriod.VALIDATION ? 'validation' : 'precrisis';

    try {
      let endpoint = '/run';
      let body: any = { mode: modeId };

      if (viewMode === ViewMode.ROLLING) {
        endpoint = '/rolling';
        body = {
          mode: modeId,
          window_days: 756,
          step_days: 30
        };
      } else if (viewMode === ViewMode.SCENARIO) {
        endpoint = '/scenario';
        body = { scenario: scenario };
      } else {
        // Standard
        if (dateStart) body.date_start = dateStart;
        if (dateEnd) body.date_end = dateEnd;
      }

      const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
      const response = await fetch(`${API_URL}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || `Server error: ${response.statusText}`);
      }

      const result = await response.json();

      if (viewMode === ViewMode.ROLLING) {
        setRollingData(result.series);
        // Maybe set some aggregate metrics or leave empty? 
        // For rolling we don't have single scalar metrics often.
      } else {
        // Standard or Scenario
        const ts = result.timeseries;
        const count = ts.dates.length;
        const newData: DataPoint[] = [];

        for (let i = 0; i < count; i++) {
          newData.push({
            date: ts.dates[i],
            equity: Math.round(ts.equity[i]),
            drawdown: Math.round(ts.drawdown[i] * 10000) / 100,
            exposure: Math.round(ts.exposure[i] * 100),
            safetyCap: Math.round(ts.drift_cap[i] * 100),
            drift: ts.drift_sigma[i]
          });
        }
        setData(newData);

        const m = result.metrics;
        setServerMetrics({
          annualizedReturn: `${(m.annual_return * 100).toFixed(2)}%`,
          sharpeRatio: m.sharpe.toFixed(2),
          maxDrawdown: `${(m.max_drawdown * 100).toFixed(2)}%`,
          turnover: `${(m.turnover * 100).toFixed(2)}%`,
          driftClassification: m.drift_green > 0.8 ? 'Alpha Stable' : (m.drift_red > 0.05 ? 'High Instability' : 'Caution')
        });
      }

    } catch (err: any) {
      console.error(err);
      setError(err.message || 'Simulation failed');
    } finally {
      setIsRunning(false);
    }
  };

  const displayMetrics = serverMetrics || {
    annualizedReturn: '—',
    sharpeRatio: '—',
    maxDrawdown: '—',
    turnover: '—',
    driftClassification: '—'
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 md:px-12 py-24 md:py-32">

      {/* Control Panel */}
      <div className="flex flex-col gap-6 mb-8 md:mb-12 glass-card p-6 rounded-[1.5rem] md:rounded-[2rem]">

        {/* Top Row: Mode & View Selectors */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            {/* Simulation Set */}
            <div className="flex items-center space-x-3 bg-white/5 rounded-xl px-4 py-2 border border-white/5">
              <Database className="w-4 h-4 text-purple-400" />
              <select
                value={period}
                onChange={(e) => setPeriod(e.target.value as BacktestPeriod)}
                className="bg-transparent text-sm font-medium focus:outline-none cursor-pointer"
              >
                {Object.values(BacktestPeriod).map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
            </div>

            {/* View Mode Tabs */}
            <div className="flex items-center space-x-2 bg-neutral-900 rounded-xl p-1 border border-white/5">
              {[ViewMode.STANDARD, ViewMode.ROLLING, ViewMode.SCENARIO].map((m) => (
                <button
                  key={m}
                  onClick={() => {
                    setViewMode(m);
                    setData([]);
                    setRollingData([]);
                    setServerMetrics(null);
                    setError(null);
                  }}
                  className={`px-4 py-1.5 rounded-lg text-xs font-bold transition-all ${viewMode === m ? 'bg-purple-600 text-white shadow-lg' : 'text-neutral-400 hover:text-white'}`}
                >
                  {m === ViewMode.STANDARD ? 'Standard' : m === ViewMode.ROLLING ? 'Rolling Window' : 'Stress Test'}
                </button>
              ))}
            </div>
          </div>

          <button
            onClick={handleRun}
            disabled={isRunning}
            className="w-full md:w-auto bg-white text-black font-bold px-8 py-3 rounded-xl flex items-center justify-center space-x-2 hover:bg-neutral-200 transition-colors disabled:opacity-50"
          >
            {isRunning ? <RotateCcw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
            <span>{isRunning ? 'Running...' : 'Run Simulation'}</span>
          </button>
        </div>

        {/* Second Row: Contextual Controls */}
        <div className="flex flex-col md:flex-row md:items-center gap-6 border-t border-white/5 pt-6">

          {viewMode === ViewMode.STANDARD && (
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <span className="text-xs text-neutral-400">Date Range (Optional):</span>
                <input
                  type="date"
                  className="bg-neutral-900 border border-white/10 rounded-lg px-3 py-1.5 text-xs focus:ring-1 focus:ring-purple-500 outline-none"
                  value={dateStart}
                  onChange={(e) => setDateStart(e.target.value)}
                />
                <span className="text-neutral-600">—</span>
                <input
                  type="date"
                  className="bg-neutral-900 border border-white/10 rounded-lg px-3 py-1.5 text-xs focus:ring-1 focus:ring-purple-500 outline-none"
                  value={dateEnd}
                  onChange={(e) => setDateEnd(e.target.value)}
                />
              </div>
            </div>
          )}

          {viewMode === ViewMode.ROLLING && (
            <div className="flex items-center gap-4 text-sm text-neutral-400">
              <Layers className="w-4 h-4" />
              <span>3-Year Rolling Windows (Step: 30 days)</span>
            </div>
          )}

          {viewMode === ViewMode.SCENARIO && (
            <div className="flex items-center gap-4">
              <div className="flex items-center space-x-3 bg-white/5 rounded-xl px-4 py-2 border border-white/5">
                <Zap className="w-4 h-4 text-yellow-400" />
                <select
                  value={scenario}
                  onChange={(e) => setScenario(e.target.value as ScenarioType)}
                  className="bg-transparent text-sm font-medium focus:outline-none cursor-pointer w-full"
                >
                  <option value={ScenarioType.FLASH_CRASH}>Flash Crash (-20% / 5d)</option>
                  <option value={ScenarioType.SLOW_GRIND}>Slow Grind (-30%)</option>
                  <option value={ScenarioType.VOL_SHOCK}>Volatility Shock</option>
                  <option value={ScenarioType.BULL_TREND}>Bully Trend (+50%)</option>
                </select>
              </div>
            </div>
          )}

        </div>
      </div>

      {error && (
        <div className="mb-8 p-4 bg-red-500/10 border border-red-500/20 text-red-200 rounded-xl">
          Error: {error}
        </div>
      )}

      {/* Main Content Area */}

      {/* CASE 1: STANDARD OR SCENARIO (Timeseries View) */}
      {(viewMode === ViewMode.STANDARD || viewMode === ViewMode.SCENARIO) && (
        <div className="grid grid-cols-1 xl:grid-cols-4 gap-8">
          <div className="xl:col-span-3 space-y-8 order-2 xl:order-1">
            {/* Equity & Drawdown */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
              <div className="glass-card p-6 md:p-8 rounded-[2rem]">
                <h3 className="font-semibold text-lg text-neutral-300 mb-6">Equity Curve</h3>
                <div className="h-[280px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={data}>
                      <defs>
                        <linearGradient id="colorEquity" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#6E44FF" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#6E44FF" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="date" axisLine={false} tickLine={false} tick={{ fill: '#666', fontSize: 10 }} minTickGap={30} />
                      <Tooltip contentStyle={{ backgroundColor: '#1A1A1A', border: '1px solid #333', borderRadius: '12px' }} itemStyle={{ color: '#fff' }} />
                      <Area type="monotone" dataKey="equity" stroke="#6E44FF" strokeWidth={2} fill="url(#colorEquity)" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div className="glass-card p-6 md:p-8 rounded-[2rem]">
                <h3 className="font-semibold text-lg text-neutral-300 mb-6">Drawdown (%)</h3>
                <div className="h-[280px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={data}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="date" axisLine={false} tickLine={false} tick={{ fill: '#666', fontSize: 10 }} minTickGap={30} />
                      <YAxis domain={['auto', 0]} axisLine={false} tickLine={false} tick={{ fill: '#666', fontSize: 10 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#1A1A1A', border: '1px solid #333', borderRadius: '12px' }} />
                      <Line type="step" dataKey="drawdown" stroke="#BA7CFF" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Exposure & Drift */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
              <div className="glass-card p-6 md:p-8 rounded-[2rem]">
                <h3 className="font-semibold text-lg text-neutral-300 mb-6">Exposure vs Safety Cap</h3>
                <div className="h-[240px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={data}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis hide />
                      <YAxis hide domain={[0, 110]} />
                      <Tooltip contentStyle={{ backgroundColor: '#1A1A1A', border: '1px solid #333', borderRadius: '12px' }} />
                      <Line type="step" dataKey="exposure" stroke="#9D7CFF" strokeWidth={2} dot={false} name="Exposure %" />
                      <Line type="step" dataKey="safetyCap" stroke="rgba(255,255,255,0.4)" strokeDasharray="5 5" dot={false} name="Safety Cap %" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div className="glass-card p-6 md:p-8 rounded-[2rem]">
                <h3 className="font-semibold text-lg text-neutral-300 mb-6">Market Drift (Sigma)</h3>
                <div className="h-[240px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={data}>
                      <XAxis hide />
                      <Tooltip contentStyle={{ backgroundColor: '#1A1A1A', border: '1px solid #333', borderRadius: '12px' }} />
                      <Area type="monotone" dataKey="drift" stroke="#6E44FF" fill="#6E44FF" fillOpacity={0.1} name="Drift Sigma" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>

          {/* Metrics Panel */}
          <div className="xl:col-span-1 space-y-6 order-1 xl:order-2">
            <div className="glass-card p-6 md:p-8 rounded-[2rem] sticky top-24">
              <h3 className="text-neutral-500 text-[10px] font-bold uppercase tracking-[0.2em] mb-8">Metrics</h3>
              <div className="space-y-8">
                <div>
                  <span className="text-neutral-500 text-xs block mb-1">Annual Return</span>
                  <span className="text-2xl font-semibold">{displayMetrics.annualizedReturn}</span>
                </div>
                <div>
                  <span className="text-neutral-500 text-xs block mb-1">Sharpe Ratio</span>
                  <span className="text-2xl font-semibold">{displayMetrics.sharpeRatio}</span>
                </div>
                <div>
                  <span className="text-neutral-500 text-xs block mb-1">Max Drawdown</span>
                  <span className="text-2xl font-semibold">{displayMetrics.maxDrawdown}</span>
                </div>
                <div>
                  <span className="text-neutral-500 text-xs block mb-1">Turnover</span>
                  <span className="text-2xl font-semibold">{displayMetrics.turnover}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* CASE 2: ROLLING WINDOW VIEW */}
      {viewMode === ViewMode.ROLLING && (
        <div className="space-y-8">
          <div className="glass-card p-8 rounded-[2rem]">
            <h3 className="font-semibold text-lg text-neutral-300 mb-6">Rolling Window Stability (3-Year Windows)</h3>

            {rollingData.length === 0 ? (
              <div className="h-[400px] flex items-center justify-center text-neutral-500">
                {isRunning ? 'Processing Rolling Windows...' : 'Run Simulation to see Rolling Analysis'}
              </div>
            ) : (
              <div className="space-y-12">
                {/* Rolling Sharpe */}
                <div className="h-[300px]">
                  <h4 className="text-xs font-bold text-neutral-500 uppercase tracking-wider mb-4">Rolling Sharpe Ratio</h4>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={rollingData}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="window_end" tick={{ fill: '#666', fontSize: 10 }} minTickGap={50} tickFormatter={(val) => val.substring(0, 4)} />
                      <YAxis tick={{ fill: '#666', fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#1A1A1A', border: '1px solid #333', borderRadius: '12px' }}
                        labelFormatter={(label, payload) => {
                          if (payload && payload.length > 0) {
                            const d = payload[0].payload;
                            return `${d.window_start} to ${d.window_end}`;
                          }
                          return label;
                        }}
                      />
                      <Line type="monotone" dataKey="sharpe" stroke="#6E44FF" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                {/* Rolling MaxDD */}
                <div className="h-[300px]">
                  <h4 className="text-xs font-bold text-neutral-500 uppercase tracking-wider mb-4">Rolling Max Drawdown</h4>
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={rollingData}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="window_end" tick={{ fill: '#666', fontSize: 10 }} minTickGap={50} tickFormatter={(val) => val.substring(0, 4)} />
                      <YAxis tick={{ fill: '#666', fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#1A1A1A', border: '1px solid #333', borderRadius: '12px' }}
                        labelFormatter={(label, payload) => {
                          if (payload && payload.length > 0) {
                            const d = payload[0].payload;
                            return `${d.window_start} to ${d.window_end}`;
                          }
                          return label;
                        }}
                      />
                      <Area type="monotone" dataKey="max_drawdown" stroke="#ff4d4d" fill="#ff4d4d" fillOpacity={0.2} dot={false} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Disclaimer */}
      <div className="mt-16 border-t border-white/5 pt-8 text-center">
        <p className="text-neutral-500 text-xs max-w-2xl mx-auto leading-relaxed">
          DISCLAIMER: This platform performs historical simulation and synthetic scenario testing.
          It does not forecast future prices or expected returns. Results shown are hypothetical simulations only.
          Past performance is not indicative of future results.
        </p>
      </div>
    </div>
  );
};

export default Simulation;
