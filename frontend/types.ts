
export interface DataPoint {
  date: string;
  equity: number;
  drawdown: number;
  exposure: number;
  safetyCap: number;
  drift: number;
}

export interface SimulationMetrics {
  annualizedReturn: string;
  sharpeRatio: string;
  maxDrawdown: string;
  turnover: string;
  driftClassification: string;
}

export enum BacktestPeriod {
  VALIDATION = 'Validation (2018–2023)',
  PRE_CRISIS = 'Pre-Crisis (2005–2007)',
}

export interface RollingWindowResult {
  window_start: string;
  window_end: string;
  annual_return: number;
  sharpe: number;
  max_drawdown: number;
}

export enum ScenarioType {
  FLASH_CRASH = "flash_crash",
  VOL_SHOCK = "vol_shock",
  SLOW_GRIND = "slow_grind",
  BULL_TREND = "bull_trend",
}
