
import React from 'react';
import { Link } from 'react-router-dom';
import { Shield, Activity, Lock, ArrowUpRight } from 'lucide-react';

const Home: React.FC = () => {
  return (
    <div className="relative min-h-screen overflow-hidden flex flex-col items-center">
      <div className="mesh-bg"></div>
      {/* Decorative Curved Lines Background - Refined for premium feel */}
      <svg className="curved-lines absolute top-0 left-0 w-full h-full opacity-[0.07] pointer-events-none" viewBox="0 0 1440 1024" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M-100 1024C100 800 600 900 800 400C1000 -100 1440 200 1540 500" stroke="white" strokeWidth="0.5" />
        <path d="M1540 0C1340 224 840 124 640 624C440 1124 0 824 -100 524" stroke="white" strokeWidth="0.5" />
        <path d="M0 200C300 100 800 500 1200 300" stroke="rgba(110, 68, 255, 0.3)" strokeWidth="0.5" />
      </svg>

      {/* Hero Section - Increased pt-32/pt-48 to handle navbar overlap gracefully */}
      <section className="relative w-full pt-32 md:pt-48 pb-12 md:pb-24 px-6 md:px-16 hero-gradient z-10 flex flex-col md:flex-row items-center justify-between max-w-[1600px] mx-auto">
        <div className="max-w-4xl text-center md:text-left">
          <div className="flex items-center justify-center md:justify-start space-x-3 mb-6">
            <div className="h-[1px] w-8 md:w-12 bg-purple-500" />
            <span className="nav-text text-purple-400 text-[10px] md:text-xs">Institutional Grade Framework</span>
          </div>

          <h1 className="text-4xl sm:text-5xl md:text-7xl lg:text-8xl font-bold tracking-tight mb-8 leading-[1.05] md:leading-[0.95] max-w-3xl mx-auto md:mx-0">
            Protecting Capital In All <span className="purple-text-gradient">Regimes</span>
          </h1>

          <p className="text-base md:text-xl text-neutral-400 font-light mb-10 md:mb-12 max-w-2xl mx-auto md:mx-0 leading-relaxed">
            Smart Defensive is the premier risk-aware infrastructure for institutional equity participation.
          </p>

          <div className="flex flex-col sm:flex-row items-center justify-center md:justify-start space-y-6 sm:space-y-0 sm:space-x-8">
            <Link
              to="/simulation"
              className="w-full sm:w-auto bg-white text-black font-bold px-10 py-4 md:py-5 rounded-full text-base md:text-lg hover:bg-purple-600 hover:text-white transition-all duration-500 flex items-center justify-center space-x-3 group shadow-2xl"
            >
              <span>GET STARTED</span>
              <ArrowUpRight className="w-5 h-5 group-hover:translate-x-1 group-hover:-translate-y-1 transition-transform" />
            </Link>
            <div className="text-xs md:text-sm text-neutral-500 max-w-[280px] text-center md:text-left font-medium leading-relaxed">
              Renowned for powering the backbone of defensive strategies with state-of-the-art drift monitoring.
            </div>
          </div>
        </div>
      </section>

      {/* Metric Grid - All with Premium Uniform Hover Transitions */}
      <section className="w-full px-6 md:px-16 pb-20 md:pb-32 max-w-[1600px] mx-auto z-10">
        <div className="grid grid-cols-12 gap-6 auto-rows-auto">

          {/* Main Stat Card */}
          <div className="col-span-12 lg:col-span-6 purple-card-gradient rounded-[2.5rem] md:rounded-[3rem] p-8 md:p-12 flex flex-col justify-end min-h-[300px] md:min-h-[400px] group">
            <div className="absolute top-6 md:top-10 right-6 md:right-10 opacity-30 group-hover:opacity-100 transition-opacity duration-700">
              <Shield className="w-8 h-8 md:w-12 md:h-12 text-purple-400" />
            </div>
            <div className="absolute -top-20 -left-20 w-80 h-80 bg-purple-600/5 blur-[100px] rounded-full pointer-events-none group-hover:bg-purple-600/10 transition-colors duration-700" />

            <h2 className="text-6xl md:text-8xl font-bold mb-4 tracking-tighter">10%</h2>
            <p className="nav-text text-neutral-500 text-[10px] md:text-xs">Maximum Drawdown Cap</p>
            <div className="mt-8 flex -space-x-3">
              {[1, 2, 3, 4].map(i => (
                <div key={i} className="w-8 h-8 md:w-10 md:h-10 rounded-full bg-neutral-900 border-2 border-white/10 flex items-center justify-center text-[8px] md:text-[10px] font-bold text-neutral-400 group-hover:border-purple-500/30 transition-colors">L{i}</div>
              ))}
            </div>
          </div>

          {/* Side Cards (Alpha / Secure) */}
          <div className="col-span-12 md:col-span-6 lg:col-span-3 flex flex-col gap-6">
            <div className="flex-1 purple-card-gradient rounded-[2.5rem] md:rounded-[3rem] p-6 md:p-8 flex flex-col justify-between min-h-[150px] group">
              <div className="absolute -top-10 -right-10 w-32 h-32 bg-purple-500/5 blur-[40px] rounded-full group-hover:bg-purple-500/10 transition-colors" />
              <div className="w-8 h-8 md:w-10 md:h-10 bg-white/5 rounded-full flex items-center justify-center border border-white/5 group-hover:border-purple-500/20">
                <Activity className="w-4 h-4 md:w-5 md:h-5 text-purple-400 group-hover:scale-110 transition-transform duration-500" />
              </div>
              <div>
                <h3 className="text-3xl md:text-4xl font-bold mb-2">Alpha</h3>
                <p className="nav-text text-neutral-500 text-[10px]">Graduated Drift Control</p>
              </div>
            </div>
            <div className="flex-1 purple-card-gradient rounded-[2.5rem] md:rounded-[3rem] p-6 md:p-8 flex flex-col justify-between min-h-[150px] group">
              <div className="absolute -top-10 -right-10 w-32 h-32 bg-purple-500/5 blur-[40px] rounded-full group-hover:bg-purple-500/10 transition-colors" />
              <div className="w-8 h-8 md:w-10 md:h-10 bg-white/5 rounded-full flex items-center justify-center border border-white/5 group-hover:border-purple-500/20">
                <Lock className="w-4 h-4 md:w-5 md:h-5 text-purple-400 group-hover:scale-110 transition-transform duration-500" />
              </div>
              <div>
                <h3 className="text-3xl md:text-4xl font-bold mb-2">Secure</h3>
                <p className="nav-text text-neutral-500 text-[10px]">Policy Hierarchy</p>
              </div>
            </div>
          </div>

          {/* Tall Card (Status) */}
          <div className="col-span-12 md:col-span-6 lg:col-span-3 purple-card-gradient rounded-[2.5rem] md:rounded-[3rem] p-6 md:p-8 flex flex-col justify-between min-h-[300px] group">
            <div className="absolute -top-20 -right-20 w-56 h-56 bg-purple-600/5 blur-[80px] rounded-full group-hover:bg-purple-600/10 transition-colors" />
            <div className="nav-text text-white/80 text-[10px] mb-8 flex items-center">
              <div className="w-1.5 h-1.5 rounded-full bg-green-500 mr-2 animate-pulse" />
              System Status
            </div>
            <div className="space-y-4 md:space-y-6 flex-grow">
              <div className="flex items-center justify-between border-b border-white/5 pb-4 group-hover:border-purple-500/10 transition-colors">
                <span className="text-neutral-400 text-sm font-medium">Policy Layer</span>
                <span className="text-green-500 text-[10px] font-bold">ACTIVE</span>
              </div>
              <div className="flex items-center justify-between border-b border-white/5 pb-4 group-hover:border-purple-500/10 transition-colors">
                <span className="text-neutral-400 text-sm font-medium">Drift Monitor</span>
                <span className="text-green-500 text-[10px] font-bold">READY</span>
              </div>
              <div className="flex items-center justify-between border-b border-white/5 pb-4 group-hover:border-purple-500/10 transition-colors">
                <span className="text-neutral-400 text-sm font-medium">Asset Map</span>
                <span className="text-neutral-500 text-[10px]">V.3.4.1</span>
              </div>
            </div>
            <Link to="/system" className="mt-8 nav-text text-purple-400 hover:text-white flex items-center space-x-2 text-[10px] transition-colors group/link">
              <span>VIEW ARCHITECTURE</span>
              <ArrowUpRight className="w-4 h-4 group-hover/link:translate-x-0.5 group-hover/link:-translate-y-0.5 transition-transform duration-500" />
            </Link>
          </div>

        </div>
      </section>
    </div>
  );
};

export default Home;
