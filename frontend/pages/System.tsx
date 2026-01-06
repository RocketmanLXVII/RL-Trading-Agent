
import React from 'react';
import { Shield, Zap, Target, BarChart3, FileSearch } from 'lucide-react';

const System: React.FC = () => {
  const architecture = [
    { title: 'Policy Layer', description: 'Governs high-level allocation constraints based on long-term macro volatility indicators.', icon: Shield },
    { title: 'Execution Engine', description: 'Deterministic rebalancing algorithm that prioritizes minimal slippage and market impact.', icon: Zap },
    { title: 'Drift Monitor', description: 'Real-time observation of price deviation from foundational value models to trigger risk reduction.', icon: Target },
    { title: 'Risk Shield', description: 'Asymmetric hedging module that activates during high-kurtosis market environments.', icon: BarChart3 },
    { title: 'Reporting', description: 'Institutional-grade audit logs and performance attribution updated every session.', icon: FileSearch },
  ];

  return (
    <div className="relative min-h-screen">
      <div className="mesh-bg"></div>
      <div className="max-w-7xl mx-auto px-6 md:px-12 py-32 md:py-48 relative z-10">
        {/* Design Philosophy */}
        <section className="mb-24 md:mb-32">
          <h2 className="text-3xl md:text-4xl font-bold mb-10 md:mb-16 border-l-4 border-purple-500 pl-6 md:pl-8">Design Philosophy</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-10 md:gap-16">
            <div className="space-y-8 md:space-y-12">
              <div>
                <h3 className="text-lg md:text-xl font-semibold mb-3">Preserve Capital First</h3>
                <p className="text-neutral-400 leading-relaxed text-sm md:text-base">
                  Our primary objective is never maximizing upside. We operate under the axiom that avoiding catastrophic loss is the only path to sustainable compounding.
                </p>
              </div>
              <div>
                <h3 className="text-lg md:text-xl font-semibold mb-3">Risk Overrides Returns</h3>
                <p className="text-neutral-400 leading-relaxed text-sm md:text-base">
                  When performance and risk models conflict, the risk model holds absolute veto power. No trade is justified by projected returns if it violates risk parameters.
                </p>
              </div>
            </div>
            <div className="space-y-8 md:space-y-12">
              <div>
                <h3 className="text-lg md:text-xl font-semibold mb-3">Uncertainty Mitigation</h3>
                <p className="text-neutral-400 leading-relaxed text-sm md:text-base">
                  The system reacts to uncertainty by systematically reducing exposure. We favor liquid neutrality over speculative conviction in volatile regimes.
                </p>
              </div>
              <div>
                <h3 className="text-lg md:text-xl font-semibold mb-3">Not a Trading Toy</h3>
                <p className="text-neutral-400 leading-relaxed text-sm md:text-base">
                  This is a rigorously-designed engineering framework, not a retail signal service. Every decision is traceable to cold mathematical logic.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* Architecture Cards */}
        <section className="mb-24 md:mb-32">
          <h2 className="text-3xl md:text-4xl font-bold mb-10 md:mb-16 border-l-4 border-purple-500 pl-6 md:pl-8">Architecture</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6 md:gap-8">
            {architecture.map((item, idx) => (
              <div key={idx} className="purple-card-gradient p-8 md:p-10 rounded-[2.5rem] group">
                <item.icon className="w-6 h-6 md:w-8 md:h-8 text-purple-400 mb-6 group-hover:scale-110 transition-transform" />
                <h3 className="text-lg md:text-xl font-bold mb-4">{item.title}</h3>
                <p className="text-neutral-400 text-xs md:text-sm leading-relaxed">{item.description}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Safety Model */}
        <section className="mb-12 md:mb-20">
          <h2 className="text-3xl md:text-4xl font-bold mb-10 md:mb-16 border-l-4 border-purple-500 pl-6 md:pl-8">Safety Model</h2>
          <div className="purple-card-gradient p-10 md:p-16 rounded-[3rem] text-center max-w-4xl mx-auto">
            <div className="flex justify-center items-end space-x-8 md:space-x-12 mb-12 md:mb-16">
              <div className="flex flex-col items-center">
                <div className="w-3 md:w-4 h-16 md:h-24 bg-green-500 rounded-full mb-4 shadow-[0_0_20px_rgba(34,197,94,0.3)]" />
                <span className="text-[10px] md:text-sm font-bold tracking-widest text-green-500 uppercase">Full</span>
              </div>
              <div className="flex flex-col items-center">
                <div className="w-3 md:w-4 h-10 md:h-16 bg-yellow-500 rounded-full mb-4 opacity-50" />
                <span className="text-[10px] md:text-sm font-bold tracking-widest text-neutral-500 uppercase">Capped</span>
              </div>
              <div className="flex flex-col items-center">
                <div className="w-3 md:w-4 h-6 md:h-8 bg-red-500 rounded-full mb-4 opacity-30" />
                <span className="text-[10px] md:text-sm font-bold tracking-widest text-neutral-500 uppercase">Cash</span>
              </div>
            </div>
            <h3 className="text-xl md:text-2xl font-semibold mb-6">Graduated Drift Control</h3>
            <p className="text-neutral-400 text-sm md:text-base max-w-xl mx-auto">
              Our safety dial dynamically modulates equity exposure based on volatility drift. 
              Green signifies structural stability, while Red forces immediate liquidation to 
              protect remaining principal.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
};

export default System;
