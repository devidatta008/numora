/**
 * Numora — Main Application
 *
 * Premium redesign: light metallic theme matching the RobotHero landing page.
 * Full header, sidebar concept browser, main simulation viewport, footer.
 */

import { useState, useEffect } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import SimulationPlayer, { registerScene, registerPlotScene, registerScene3D, registerDerivedFn } from './components/SimulationPlayer';
import { loadConceptSpec } from './engine/schemaValidator';
import type { ConceptSpec } from './types/conceptSpec';
import { fetchConcepts, fetchConceptSpec, resolveQuery, extractParams, generateConcept, checkIsAdmin, type ConceptMetadata } from './api';
import 'katex/dist/katex.min.css';
import './App.css';
import { RobotHero } from '@/components/ui/robot-hero';
import { AuthScreen } from '@/components/ui/auth-screen';
import { StaticPage } from '@/components/ui/static-page';
import { AdminPage } from '@/components/ui/admin-page';
import { useUser, UserButton, useAuth } from '@clerk/clerk-react';

import { ydseScene, computeYDSEDerived } from './scenes/ydse_scene';
import { functionSecantTangentScene, computeDerivativeDerived } from './scenes/function_secant_tangent_scene';
import { projectileMotionScene, computeProjectileDerived } from './scenes/projectile_motion_scene';
import { orbitalMotionScene } from './scenes/orbital_motion_scene';
import { genericScene, genericPlotScene } from './scenes/generic_scene';

// Register scenes
registerScene('ydse_scene', ydseScene);
registerPlotScene('function_secant_tangent_scene', functionSecantTangentScene);
registerScene('projectile_motion_scene', projectileMotionScene);
registerScene3D('orbital_motion_scene', orbitalMotionScene);
registerScene('generic_scene', genericScene);
registerPlotScene('generic_scene', genericPlotScene);

// Register derived quantity functions
registerDerivedFn('ydse.computeIntensity', computeYDSEDerived);
registerDerivedFn('calc.secantSlope', computeDerivativeDerived);
registerDerivedFn('projectile.integrate', computeProjectileDerived);

const DOMAIN_LABELS: Record<string, string> = {
  mechanics: 'Mechanics',
  waves_and_optics: 'Waves & Optics',
  electromagnetism: 'EM',
  thermodynamics: 'Thermo',
  quantum: 'Quantum',
  fluid_dynamics: 'Fluid Dynamics',
  math_calculus: 'Calculus',
  math_linear_algebra: 'Linear Algebra',
  math_probability_stats: 'Probability',
  math_geometry: 'Geometry',
};

const DOMAIN_ICONS: Record<string, string> = {
  mechanics: '⚙️',
  waves_and_optics: '🌊',
  electromagnetism: '⚡',
  thermodynamics: '🌡️',
  quantum: '⚛️',
  fluid_dynamics: '💧',
  math_calculus: '∫',
  math_linear_algebra: '𝕄',
  math_probability_stats: '📊',
  math_geometry: '△',
};

function App() {
  const [hasEntered, setHasEntered] = useState<boolean>(false);
  const [showAuth, setShowAuth] = useState<boolean>(false);
  const [concepts, setConcepts] = useState<ConceptMetadata[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [currentSpec, setCurrentSpec] = useState<ConceptSpec | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [domainFilter, setDomainFilter] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [paramOverrides, setParamOverrides] = useState<Record<string, number | string>>({});
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(false);
  const [staticPage, setStaticPage] = useState<string | null>(null);
  const [isAdminView, setIsAdminView] = useState<boolean>(false);
  const [isUserAdmin, setIsUserAdmin] = useState<boolean>(false);

  // Detect mobile viewport
  const isMobile = () => window.innerWidth <= 768;

  const { isSignedIn, isLoaded } = useUser();
  const { getToken } = useAuth();

  // ── Auth gate: only allow entry if signed in ──────────────────────────────
  // Called by every CTA button. If Clerk hasn't loaded yet, or user isn't
  // signed in, redirect to the auth screen instead of the simulation.
  const handleCtaClick = () => {
    if (isLoaded && isSignedIn) {
      setHasEntered(true);
    } else {
      setShowAuth(true);
    }
  };

  // If user signs out while inside the simulation, kick them back to landing
  useEffect(() => {
    if (hasEntered && isLoaded && !isSignedIn) {
      setHasEntered(false);
      setIsUserAdmin(false);
    }
    
    // Check admin status when signed in
    if (isSignedIn && isLoaded) {
      getToken().then(token => {
        if (token) {
          checkIsAdmin(token).then(isAdmin => setIsUserAdmin(isAdmin));
        }
      });
    }
  }, [hasEntered, isSignedIn, isLoaded, getToken]);

  useEffect(() => {
    if (!hasEntered) return; // don't fetch until user has entered the app
    let cancelled = false;
    getToken().then((token) => {
      if (cancelled) return;
      fetchConcepts(token)
        .then((data) => {
          if (cancelled) return;
          setConcepts(data);
          if (data.length > 0) {
            setSelectedId(data[0].id);
          } else {
            setIsLoading(false);
          }
        })
        .catch((err) => {
          if (cancelled) return;
          console.error(err);
          setError('Failed to connect to Numora backend.');
          setIsLoading(false);
        });
    });
    return () => { cancelled = true; };
  }, [hasEntered]);

  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    setIsLoading(true);
    getToken().then((token) => {
      if (cancelled) return;
      fetchConceptSpec(selectedId, token)
        .then((specRaw) => {
          if (cancelled) return;
          try {
            const validSpec = loadConceptSpec(specRaw);
            setCurrentSpec(validSpec);
            setError(null);
          } catch (validationErr) {
            console.error('Schema validation failed:', validationErr);
            setError(`Concept spec invalid: ${(validationErr as Error).message}`);
          }
          setIsLoading(false);
        })
        .catch((err) => {
          if (cancelled) return;
          console.error(err);
          setError(`Failed to load concept ${selectedId}`);
          setIsLoading(false);
        });
    });
    return () => { cancelled = true; };
  }, [selectedId]);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setIsLoading(true);
    setError(null);
    setParamOverrides({});
    try {
      const token = await getToken();
      const resolveRes = await resolveQuery(searchQuery, token);
      if (resolveRes.status === 'matched' && resolveRes.concept_id) {
        const overrides = await extractParams(resolveRes.concept_id, searchQuery, token);
        setParamOverrides(overrides);
        setSelectedId(resolveRes.concept_id);
      } else if (resolveRes.status === 'generate') {
        const newSpec = await generateConcept(searchQuery, token);
        const validSpec = loadConceptSpec(newSpec);
        setCurrentSpec(validSpec);
        setSelectedId(null);
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setIsLoading(false);
    }
  };



  if (showAuth) {
    return (
      <AnimatePresence mode="wait">
        <motion.div key="auth"
          initial={{ opacity: 0, scale: 0.98 }}
          animate={{ opacity: 1, scale: 1, transition: { duration: 0.45 } }}
          exit={{ opacity: 0, scale: 1.02, transition: { duration: 0.28 } }}
        >
          <AuthScreen
            onSuccess={() => { setShowAuth(false); setHasEntered(true); }}
            onBack={() => setShowAuth(false)}
          />
        </motion.div>
      </AnimatePresence>
    );
  }

  if (staticPage) {
    return (
      <AnimatePresence mode="wait">
        <motion.div key="static"
          initial={{ opacity: 0, scale: 0.98 }}
          animate={{ opacity: 1, scale: 1, transition: { duration: 0.45 } }}
          exit={{ opacity: 0, scale: 1.02, transition: { duration: 0.28 } }}
        >
          <StaticPage pageId={staticPage} onBack={() => setStaticPage(null)} />
        </motion.div>
      </AnimatePresence>
    );
  }

  if (isAdminView) {
    return (
      <AnimatePresence mode="wait">
        <motion.div key="admin"
          initial={{ opacity: 0, scale: 0.98 }}
          animate={{ opacity: 1, scale: 1, transition: { duration: 0.45 } }}
          exit={{ opacity: 0, scale: 1.02, transition: { duration: 0.28 } }}
        >
          <AdminPage onBack={() => setIsAdminView(false)} />
        </motion.div>
      </AnimatePresence>
    );
  }

  if (!hasEntered) {
    return (
      <AnimatePresence mode="wait">
        <motion.div key="landing"
          initial={{ opacity: 0, scale: 0.98 }}
          animate={{ opacity: 1, scale: 1, transition: { duration: 0.45 } }}
          exit={{ opacity: 0, scale: 1.02, transition: { duration: 0.28 } }}
        >
          <RobotHero
            onCtaClick={handleCtaClick}
            onAuthClick={() => setShowAuth(true)}
            onNavigate={(id) => setStaticPage(id)}
          />
        </motion.div>
      </AnimatePresence>
    );
  }

  const filteredConcepts = concepts.filter(
    (c) => domainFilter === 'all' || c.domain === domainFilter,
  );
  const uniqueDomains = [...new Set(concepts.map((c) => c.domain))];

  return (
    <div className="napp">
      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header className="napp-header">
        <div className="napp-header-left">
          <button
            className="napp-sidebar-toggle"
            onClick={() => setSidebarOpen((v) => !v)}
            title="Toggle sidebar"
          >
            <span className={`napp-toggle-icon ${sidebarOpen ? 'open' : ''}`}>
              <span /><span /><span />
            </span>
          </button>
          <a
            href="#"
            className="napp-logo"
            onClick={(e) => { e.preventDefault(); setHasEntered(false); }}
          >
            <span className="napp-logo-mark">◉</span>
            <span className="napp-logo-text napp-hide-mobile">Numora</span>
          </a>
        </div>

        <form className="napp-search" onSubmit={handleSearch}>
          <div className="napp-search-inner">
            <span className="napp-search-icon">⌖</span>
            <input
              type="text"
              className="napp-search-input"
              placeholder="Ask anything — 'projectile at 60°', 'quantum tunneling'…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <button type="submit" className="napp-search-btn">
              Visualize
            </button>
          </div>
        </form>

        <div className="napp-header-right">
          <button
            className="napp-btn-primary"
            onClick={() => setHasEntered(false)}
          >
            ← <span className="napp-hide-mobile">Home</span>
          </button>
          {isUserAdmin && (
            <button 
              className="napp-btn-outline" 
              onClick={() => setIsAdminView(true)}
              style={{ fontSize: '13px', padding: '6px 12px', borderRadius: '8px', marginLeft: '12px' }}
            >
              ⚙️ <span className="napp-hide-mobile">AI Settings</span>
            </button>
          )}
          <div style={{ marginLeft: '12px' }}>
            <UserButton afterSignOutUrl="/" appearance={{ elements: { userButtonAvatarBox: { width: 36, height: 36 } } }} />
          </div>
        </div>
      </header>

      {/* ── Body ────────────────────────────────────────────────────────────── */}
      <div className="napp-body">
        {/* Sidebar */}
        <aside className={`napp-sidebar ${sidebarOpen ? 'open' : 'closed'}`}>
          <div className="napp-sidebar-inner">
            <div className="napp-sidebar-header">
              <span className="napp-sidebar-title">Library</span>
              <span className="napp-sidebar-count">{filteredConcepts.length}</span>
            </div>

            {/* Domain filter pills */}
            <div className="napp-domain-pills">
              <button
                className={`napp-pill ${domainFilter === 'all' ? 'active' : ''}`}
                onClick={() => setDomainFilter('all')}
              >
                All
              </button>
              {uniqueDomains.map((d) => (
                <button
                  key={d}
                  className={`napp-pill ${domainFilter === d ? 'active' : ''}`}
                  onClick={() => setDomainFilter(d)}
                  title={DOMAIN_LABELS[d] ?? d}
                >
                  <span>{DOMAIN_ICONS[d] ?? '●'}</span>
                  <span>{DOMAIN_LABELS[d] ?? d}</span>
                </button>
              ))}
            </div>

            {/* Concept cards */}
            <div className="napp-concept-list">
              {filteredConcepts.map((concept) => (
                <button
                  key={concept.id}
                  id={`nav-${concept.id}`}
                  className={`napp-concept-card ${concept.id === selectedId ? 'active' : ''}`}
                  onClick={() => {
                    setParamOverrides({});
                    setSelectedId(concept.id);
                    // Auto-close sidebar on mobile after selection
                    if (isMobile()) setSidebarOpen(false);
                  }}
                >
                  <span className="napp-card-icon">
                    {DOMAIN_ICONS[concept.domain] ?? '◈'}
                  </span>
                  <span className="napp-card-body">
                    <span className="napp-card-label">
                      {DOMAIN_LABELS[concept.domain] ?? concept.domain}
                    </span>
                    <span className="napp-card-title">{concept.title}</span>
                  </span>
                  {concept.id === selectedId && (
                    <span className="napp-card-active-dot" />
                  )}
                </button>
              ))}
            </div>
          </div>
        </aside>

        {/* Mobile overlay — closes sidebar when tapped */}
        {sidebarOpen && (
          <div
            className="napp-sidebar-overlay"
            onClick={() => setSidebarOpen(false)}
            aria-hidden
          />
        )}

        {/* Main content */}
        <main className="napp-main">
          {isLoading ? (
            <div className="napp-state">
              <div className="napp-spinner" />
              <p className="napp-state-text">Loading simulation…</p>
            </div>
          ) : error ? (
            <div className="napp-state napp-state-error">
              <div className="napp-error-icon">⚠</div>
              <p className="napp-state-text">{error}</p>
              <button
                className="napp-btn-primary"
                onClick={() => setError(null)}
              >
                Dismiss
              </button>
            </div>
          ) : currentSpec ? (
            <div className="napp-player-wrap">
              <SimulationPlayer spec={currentSpec} initialParams={paramOverrides} />
            </div>
          ) : (
            <div className="napp-state">
              <div className="napp-empty-icon">◎</div>
              <p className="napp-state-text">No concepts found in the library.</p>
            </div>
          )}
        </main>
      </div>

      {/* ── Footer ──────────────────────────────────────────────────────────── */}
      <footer className="napp-footer">
        <div className="napp-footer-inner">
          <div className="napp-footer-brand">
            <span className="napp-footer-logo">◉ Numora</span>
            <span className="napp-footer-tagline">
              Physics & Math Simulations — v0.3.0
            </span>
          </div>
          <nav className="napp-footer-links">
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('docs'); }}>Docs</a>
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('github'); }}>GitHub</a>
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('about'); }}>About</a>
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('contact'); }}>Contact</a>
          </nav>
          <span className="napp-footer-copy">
            © 2026 Numora. Built with ♥ & physics.
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
