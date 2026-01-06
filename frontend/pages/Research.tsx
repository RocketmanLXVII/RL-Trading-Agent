
import React from 'react';
import { ExternalLink, BookOpen, Terminal, ClipboardCheck } from 'lucide-react';

const Research: React.FC = () => {
  return (
    <div className="relative min-h-screen">
      <div className="mesh-bg"></div>
      <div className="max-w-4xl mx-auto px-6 py-32 md:py-48 relative z-10">
        <h1 className="text-5xl font-bold mb-6">Research Documentation</h1>
        <p className="text-xl text-neutral-400 font-light mb-16 leading-relaxed">
          Our methodology is built on a foundation of conservative machine learning and
          classical risk management principles. We maintain absolute transparency in our
          logic and model governance.
        </p>

        <div className="space-y-20">
          <section>
            <div className="flex items-center space-x-4 mb-8">
              <BookOpen className="text-purple-400" />
              <h2 className="text-2xl font-bold">Methodology Overview</h2>
            </div>
            <div className="prose prose-invert max-w-none text-neutral-400 leading-loose">
              <p className="mb-6">
                The Smart Defensive Equity Overlay utilizes a proprietary <strong>Drift-Aware Allocation (DAA)</strong> engine.
                Unlike traditional momentum-based systems, DAA observes the distance between realized price paths and expected
                long-term fundamental distributions.
              </p>
              <p>
                When high frequency noise begins to structurally deviate from foundational stability (Drift Factor &gt; 1.5),
                the model triggers a prioritized de-risking event, moving capital into short-duration cash equivalents until
                stability is re-established.
              </p>
            </div>
          </section>

          <section>
            <div className="flex items-center space-x-4 mb-8">
              <ClipboardCheck className="text-purple-400" />
              <h2 className="text-2xl font-bold">Governance Principles</h2>
            </div>
            <ul className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <li className="purple-card-gradient p-8 rounded-[2rem] group">
                <h3 className="text-white font-bold mb-3 text-lg">Immutable Backtests</h3>
                <p className="text-neutral-400 text-sm leading-relaxed">We strictly avoid over-fitting and p-hacking by freezing model parameters before run.</p>
              </li>
              <li className="purple-card-gradient p-8 rounded-[2rem] group">
                <h3 className="text-white font-bold mb-3 text-lg">Zero Predictive Reliance</h3>
                <p className="text-neutral-400 text-sm leading-relaxed">The model does not "predict" prices; it reacts to realized risk regimes.</p>
              </li>
              <li className="purple-card-gradient p-8 rounded-[2rem] group">
                <h3 className="text-white font-bold mb-3 text-lg">Liquidity Verification</h3>
                <p className="text-neutral-400 text-sm leading-relaxed">Every simulated trade accounts for real-world depth and execution slippage.</p>
              </li>
              <li className="purple-card-gradient p-8 rounded-[2rem] group">
                <h3 className="text-white font-bold mb-3 text-lg">Fail-Safe Hierarchy</h3>
                <p className="text-neutral-400 text-sm leading-relaxed">A multi-layered circuit breaker system ensures capital protection during flash events.</p>
              </li>
            </ul>
          </section>

          <section className="purple-card-gradient p-10 md:p-14 rounded-[3rem] group">
            <div className="flex flex-col md:flex-row items-center justify-between relative z-10">
              <div className="mb-8 md:mb-0">
                <div className="flex items-center space-x-3 mb-4">
                  <Terminal className="text-purple-400 w-5 h-5" />
                  <span className="text-xs font-bold tracking-[0.2em] text-purple-400 uppercase">Open Access</span>
                </div>
                <h2 className="text-2xl md:text-3xl font-bold">Developer Resources</h2>
                <p className="text-neutral-400 mt-3 max-w-sm">Explore the source logic and historical datasets within our secure repository.</p>
              </div>
              <a
                href="https://github.com/RocketmanLXVII/RL-Trading-Agent"
                target="_blank"
                className="flex items-center space-x-2 bg-white text-black font-bold px-8 py-4 rounded-full transition-all hover:bg-purple-600 hover:text-white"
              >
                <span>GitHub Repository</span>
                <ExternalLink className="w-4 h-4" />
              </a>
            </div>
            <div className="absolute -bottom-10 -right-10 w-48 h-48 bg-purple-600/10 blur-[60px] rounded-full pointer-events-none group-hover:bg-purple-600/20 transition-colors" />
          </section>
        </div>
      </div>
    </div>
  );
};

export default Research;
