
import React from 'react';

const About: React.FC = () => {
  return (
    <div className="relative min-h-screen">
      <div className="mesh-bg"></div>
      <div className="max-w-4xl mx-auto px-6 py-32 md:py-48 relative z-10">
        <h1 className="text-5xl font-bold mb-16">About the Platform</h1>
        
        <div className="space-y-16">
          <section>
            <h2 className="text-neutral-500 text-sm font-bold uppercase tracking-[0.2em] mb-6">The Purpose</h2>
            <p className="text-2xl font-light leading-relaxed">
              Smart Defensive Equity Overlay was created to address a critical gap in institutional equity 
              investing: the need for systematic, high-fidelity risk mitigation that prioritizes the 
              avoidance of permanent capital loss over all else.
            </p>
          </section>

          <section className="grid grid-cols-1 md:grid-cols-2 gap-12">
            <div>
              <h3 className="text-lg font-semibold mb-4">Why Safety Matters</h3>
              <p className="text-neutral-400 leading-relaxed text-sm">
                In a world of increasing market correlation and tail-risk events, the ability to 
                "step away" from the market is the ultimate competitive advantage. We believe 
                that true performance is not found in higher yields, but in lower drawdowns.
              </p>
            </div>
            <div>
              <h3 className="text-lg font-semibold mb-4">Conservative ML-Finance</h3>
              <p className="text-neutral-400 leading-relaxed text-sm">
                While the industry chases complex generative models, we focus on robust, 
                interpretable engineering. Our machine learning approach is focused on regime 
                classification and stability detection rather than price direction forecasting.
              </p>
            </div>
          </section>

          <section className="border-t border-white/5 pt-16">
            <p className="text-neutral-500 text-sm leading-relaxed max-w-2xl italic">
              "Discipline is the bridge between goals and accomplishment. In finance, discipline 
              is the bridge between survival and extinction."
            </p>
          </section>
        </div>
      </div>
    </div>
  );
};

export default About;
