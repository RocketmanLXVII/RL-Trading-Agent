
import React from 'react';
import { Link } from 'react-router-dom';

const Footer: React.FC = () => {
  return (
    <footer className="border-t border-white/5 py-12 px-6 md:px-12 bg-black">
      <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center space-y-6 md:space-y-0">
        <div className="flex items-center space-x-6">
          <span className="text-neutral-500 text-sm">
            &copy; {new Date().getFullYear()} Smart Defensive Equity Overlay. All rights reserved.
          </span>
        </div>
        
        <div className="flex space-x-8 text-sm text-neutral-500">
          <Link to="/legal" className="hover:text-white transition-colors">Legal & Disclaimer</Link>
          <Link to="/about" className="hover:text-white transition-colors">Governance</Link>
          <a href="https://github.com" target="_blank" rel="noopener noreferrer" className="hover:text-white transition-colors">Research Repository</a>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
