
import React, { useState, useEffect } from 'react';
import { HashRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import Home from './pages/Home';
import System from './pages/System';
import Simulation from './pages/Simulation';
import Research from './pages/Research';
import About from './pages/About';
import Legal from './pages/Legal';
import Navbar from './components/Navbar';
import Footer from './components/Footer';

const App: React.FC = () => {
  return (
    <Router>
      <div className="min-h-screen flex flex-col selection:bg-purple-500/30">
        <Navbar />
        {/* Removed pt-24/pt-28 to allow backgrounds to bleed into the header area */}
        <main className="flex-grow">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/system" element={<System />} />
            <Route path="/simulation" element={<Simulation />} />
            <Route path="/research" element={<Research />} />
            <Route path="/about" element={<About />} />
            <Route path="/legal" element={<Legal />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </Router>
  );
};

export default App;
