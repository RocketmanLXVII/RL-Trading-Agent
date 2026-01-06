
import React, { useState, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Menu, X, ArrowUpRight, Home } from 'lucide-react';

const Navbar: React.FC = () => {
  const location = useLocation();
  const [isMenuOpen, setIsMenuOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      setScrolled(window.scrollY > 20);
    };
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  const navLinks = [
    { name: 'Home', path: '/', icon: Home },
    { name: 'System', path: '/system' },
    { name: 'Simulation', path: '/simulation' },
    { name: 'Research', path: '/research' },
    { name: 'About', path: '/about' },
  ];

  const toggleMenu = () => {
    setIsMenuOpen(!isMenuOpen);
    if (!isMenuOpen) {
      document.body.style.overflow = 'hidden';
    } else {
      document.body.style.overflow = 'unset';
    }
  };

  const closeMenu = () => {
    setIsMenuOpen(false);
    document.body.style.overflow = 'unset';
  };

  return (
    <>
      {/* Floating Navbar Container - No background here to prevent blocking gradients */}
      <div className={`fixed top-0 left-0 right-0 z-[60] px-4 py-3 md:py-6 transition-all duration-700 ease-[cubic-bezier(0.23,1,0.32,1)] ${scrolled ? 'translate-y-0' : 'translate-y-0'}`}>
        <nav className={`max-w-[1200px] mx-auto h-14 md:h-16 flex items-center justify-between px-5 md:px-8 rounded-full border transition-all duration-700 ease-[cubic-bezier(0.23,1,0.32,1)] ${
          scrolled 
            ? 'bg-black/40 backdrop-blur-2xl border-white/10 shadow-[0_20px_50px_rgba(0,0,0,0.3)]' 
            : 'bg-white/5 backdrop-blur-sm border-white/5'
        }`}>
          {/* Logo */}
          <Link to="/" onClick={closeMenu} className="flex items-center space-x-2 z-[70] transition-opacity hover:opacity-80">
            <span className="font-bold text-sm md:text-lg tracking-tighter heading-font uppercase">
              Smart<span className="text-purple-500">Defensive</span>
            </span>
          </Link>

          {/* Desktop Links */}
          <div className="hidden lg:flex items-center space-x-6">
            {navLinks.map((link) => (
              <Link
                key={link.path}
                to={link.path}
                className={`nav-text text-[10px] md:text-[11px] transition-all relative group py-2 ${
                  location.pathname === link.path
                    ? 'text-white'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                {link.name}
                <span className={`absolute bottom-0 left-0 h-[1.5px] bg-purple-500 transition-all duration-500 ease-[cubic-bezier(0.23,1,0.32,1)] ${location.pathname === link.path ? 'w-full' : 'w-0 group-hover:w-full'}`} />
              </Link>
            ))}
            
            <Link
              to="/simulation"
              className="nav-text text-[10px] bg-white text-black px-5 py-2 rounded-full hover:bg-purple-600 hover:text-white transition-all duration-500 ease-[cubic-bezier(0.23,1,0.32,1)] flex items-center space-x-2 font-bold group shadow-lg"
            >
              <span>Execute</span>
              <ArrowUpRight size={12} className="group-hover:translate-x-0.5 group-hover:-translate-y-0.5 transition-transform" />
            </Link>
          </div>

          {/* Mobile/Tablet Menu Button */}
          <button 
            className="lg:hidden z-[70] flex items-center justify-center w-10 h-10 text-white bg-white/5 rounded-full border border-white/10 hover:bg-white/10 transition-all duration-300"
            onClick={toggleMenu}
            aria-label="Toggle menu"
          >
            {isMenuOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </nav>
      </div>

      {/* Mobile Menu Overlay */}
      <div className={`fixed inset-0 z-50 lg:hidden transition-all duration-700 ease-[cubic-bezier(0.23,1,0.32,1)] ${isMenuOpen ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'}`}>
        {/* Background Mesh Blur */}
        <div className="absolute inset-0 bg-black/60 backdrop-blur-3xl transition-opacity duration-700" onClick={closeMenu} />
        
        {/* Menu Content */}
        <div className={`absolute top-0 right-0 h-full w-full max-w-[280px] bg-neutral-900/90 border-l border-white/5 flex flex-col pt-24 px-8 transition-transform duration-700 ease-[cubic-bezier(0.23,1,0.32,1)] ${isMenuOpen ? 'translate-x-0' : 'translate-x-full'}`}>
          <div className="nav-text text-purple-500 mb-8 text-[9px] tracking-[0.4em] opacity-60">Section Menu</div>
          
          <div className="flex flex-col space-y-5">
            {navLinks.map((link, idx) => (
              <Link
                key={link.path}
                to={link.path}
                onClick={closeMenu}
                className={`text-xl md:text-2xl font-bold heading-font tracking-tight transition-all duration-500 ease-[cubic-bezier(0.23,1,0.32,1)] flex items-center group ${
                  location.pathname === link.path ? 'text-white' : 'text-neutral-500 hover:text-white'
                }`}
                style={{ 
                  transitionDelay: `${idx * 40}ms`,
                  transform: isMenuOpen ? 'translateX(0)' : 'translateX(20px)',
                  opacity: isMenuOpen ? 1 : 0
                }}
              >
                <span className={`w-1.5 h-1.5 rounded-full bg-purple-500 mr-3 transition-all duration-500 ${location.pathname === link.path ? 'scale-100' : 'scale-0 group-hover:scale-100'}`} />
                {link.name}
              </Link>
            ))}
          </div>

          <div className="mt-auto pb-10 space-y-6" style={{ 
              transitionDelay: `${navLinks.length * 40}ms`,
              transform: isMenuOpen ? 'translateY(0)' : 'translateY(20px)',
              opacity: isMenuOpen ? 1 : 0,
              transition: 'all 0.7s cubic-bezier(0.23,1,0.32,1)'
            }}>
            <Link
              to="/simulation"
              onClick={closeMenu}
              className="w-full bg-white text-black font-bold py-4 rounded-xl flex items-center justify-center space-x-2 text-sm heading-font hover:bg-purple-600 hover:text-white transition-all duration-500 ease-[cubic-bezier(0.23,1,0.32,1)] active:scale-95"
            >
              <span>Execute Simulation</span>
              <ArrowUpRight size={16} />
            </Link>
            <div className="text-center text-neutral-600 text-[9px] uppercase tracking-widest font-medium opacity-50">
              Institutional Framework v3.4.1
            </div>
          </div>
        </div>
      </div>
    </>
  );
};

export default Navbar;
