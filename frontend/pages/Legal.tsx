
import React from 'react';
import { ShieldAlert } from 'lucide-react';

const Legal: React.FC = () => {
  return (
    <div className="relative min-h-screen">
      <div className="mesh-bg"></div>
      <div className="max-w-4xl mx-auto px-6 py-32 md:py-48 relative z-10">
        <div className="purple-card-gradient p-12 rounded-[3rem] border-red-500/10">
          <div className="flex items-center space-x-4 mb-10 text-red-400">
            <ShieldAlert className="w-8 h-8" />
            <h1 className="text-3xl font-bold">Legal & Disclaimer</h1>
          </div>

          <div className="space-y-10 text-neutral-400 leading-relaxed text-sm">
            <section>
              <h2 className="text-white font-semibold mb-3 text-base">Research Use Only</h2>
              <p>
                The Smart Defensive Equity Overlay platform is a demonstration and research tool. It is 
                not a live trading environment. Any simulations presented are based on historical 
                data and do not represent actual trading results.
              </p>
            </section>

            <section>
              <h2 className="text-white font-semibold mb-3 text-base">Not Investment Advice</h2>
              <p>
                Content provided on this site does not constitute investment, financial, legal, or tax 
                advice. Users should consult with professional advisors before making any financial 
                decisions based on the concepts presented here.
              </p>
            </section>

            <section>
              <h2 className="text-white font-semibold mb-3 text-base">Historical Simulation</h2>
              <p>
                Past performance is not indicative of future results. Backtested performance results 
                have inherent limitations, as they do not reflect the impact that material economic 
                and market factors might have had on the decision-making process if the model was 
                actually being managed in a live environment.
              </p>
            </section>

            <section>
              <h2 className="text-white font-semibold mb-3 text-base">No Guarantees</h2>
              <p>
                There is no guarantee that the risk management framework described will achieve its 
                objectives or avoid significant losses. Market conditions can change rapidly and 
                violently, rendering any quantitative model ineffective.
              </p>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Legal;
