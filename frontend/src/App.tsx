/**
 * Numora — Main Application
 *
 * Premium redesign: light metallic theme matching the RobotHero landing page.
 * Full header, sidebar concept browser, main simulation viewport, footer.
 */

import { useState, useEffect } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import SimulationPlayer, { registerScene, registerPlotScene, registerScene3D, registerDerivedFn } from './components/SimulationPlayer';
import { ConceptCatalog } from './components/ConceptCatalog';
import { loadConceptSpec } from './engine/schemaValidator';
import type { ConceptSpec } from './types/conceptSpec';
import { fetchConcepts, fetchConceptSpec, resolveQuery, extractParams, generateConcept, checkIsAdmin, type ConceptMetadata } from './api';
import 'katex/dist/katex.min.css';
import './App.css';
import { RobotHero } from '@/components/ui/robot-hero';
import { AuthScreen } from '@/components/ui/auth-screen';
import { StaticPage } from '@/components/ui/static-page';
import { AdminPage } from '@/components/ui/admin-page';
import { SpotlightSearch } from '@/components/ui/SpotlightSearch';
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

function App() {
  const [hasEntered, setHasEntered] = useState<boolean>(false);
  const [showAuth, setShowAuth] = useState<boolean>(false);
  const [concepts, setConcepts] = useState<ConceptMetadata[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [currentSpec, setCurrentSpec] = useState<ConceptSpec | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [paramOverrides, setParamOverrides] = useState<Record<string, number | string>>({});
  const [staticPage, setStaticPage] = useState<string | null>(null);
  const [isAdminView, setIsAdminView] = useState<boolean>(false);
  const [isUserAdmin, setIsUserAdmin] = useState<boolean>(false);
  const [isSpotlightOpen, setIsSpotlightOpen] = useState<boolean>(false);

  const { isSignedIn, isLoaded } = useUser();
  const { getToken } = useAuth();

  const handleCtaClick = () => {
    if (isLoaded && isSignedIn) {
      setHasEntered(true);
    } else {
      setShowAuth(true);
    }
  };

  useEffect(() => {
    if (hasEntered && isLoaded && !isSignedIn) {
      setHasEntered(false);
      setIsUserAdmin(false);
    }
    
    if (isSignedIn && isLoaded) {
      getToken().then(token => {
        if (token) {
          checkIsAdmin(token).then(isAdmin => setIsUserAdmin(isAdmin));
        }
      });
    }
  }, [hasEntered, isSignedIn, isLoaded, getToken]);

  // Fetch concept catalog list when entering
  const reloadConcepts = () => {
    getToken().then((token) => {
      fetchConcepts(token)
        .then((data) => {
          setConcepts(data);
        })
        .catch((err) => {
          console.error(err);
        });
    });
  };

  useEffect(() => {
    if (!hasEntered) return;
    reloadConcepts();
  }, [hasEntered]);

  // Listen for Cmd+K or Ctrl+K to open Spotlight
  useEffect(() => {
    const handleGlobalKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        // Only open if we are fully entered into the app (catalog or sim)
        if (hasEntered && !showAuth && !staticPage && !isAdminView) {
          setIsSpotlightOpen(prev => !prev);
        }
      }
    };
    window.addEventListener('keydown', handleGlobalKeyDown);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown);
  }, [hasEntered, showAuth, staticPage, isAdminView]);

  // Fetch full spec when selectedId is chosen
  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    setIsLoading(true);
    setError(null);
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

  // Execute AI resolver / generator query
  const executeQuery = async (queryText: string) => {
    if (!queryText.trim()) return;
    setIsLoading(true);
    setError(null);
    setParamOverrides({});
    try {
      const token = await getToken();
      const resolveRes = await resolveQuery(queryText, token);
      if (resolveRes.status === 'matched' && resolveRes.concept_id) {
        const overrides = await extractParams(resolveRes.concept_id, queryText, token);
        setParamOverrides(overrides);
        setSelectedId(resolveRes.concept_id);
      } else {
        // Trigger AI Physics Engine generator
        const newSpec = await generateConcept(queryText, token);
        const validSpec = loadConceptSpec(newSpec);
        setCurrentSpec(validSpec);
        setSelectedId(null);
        // Refresh catalog in background so newly persisted concept appears
        reloadConcepts();
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setIsLoading(false);
    }
  };

  const handleHeaderSearch = (e: React.FormEvent) => {
    e.preventDefault();
    setIsSpotlightOpen(true);
  };

  const handleBackToCatalog = () => {
    setSelectedId(null);
    setCurrentSpec(null);
    setError(null);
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

  const isSimActive = Boolean(selectedId || currentSpec);

  return (
    <div className="napp">
      <SpotlightSearch 
        isOpen={isSpotlightOpen} 
        onClose={() => setIsSpotlightOpen(false)} 
        onSearch={executeQuery} 
      />
      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header className="napp-header">
        <div className="napp-header-left">
          <a
            href="#"
            className="napp-logo"
            onClick={(e) => { e.preventDefault(); handleBackToCatalog(); }}
          >
            <span className="napp-logo-mark">◉</span>
            <span className="napp-logo-text">Numora</span>
          </a>
          {isSimActive && (
            <button
              className="napp-btn-back-hub"
              onClick={handleBackToCatalog}
              title="Return to Class 11 & 12 Concept Catalog"
            >
              ← <span className="napp-hide-mobile">All Concepts</span>
            </button>
          )}
        </div>

        {isSimActive && (
          <form className="napp-search" onSubmit={handleHeaderSearch}>
            <div className="napp-search-inner">
              <span className="napp-search-icon">🔍</span>
              <input
                type="text"
                className="napp-search-input"
                placeholder="Search concepts... (⌘K)"
                readOnly
                onClick={() => setIsSpotlightOpen(true)}
              />
            </div>
          </form>
        )}

        <div className="napp-header-right">
          <button
            className="napp-btn-outline-home"
            onClick={() => { setHasEntered(false); handleBackToCatalog(); }}
            title="Landing page"
          >
            🏠 <span className="napp-hide-mobile">Home</span>
          </button>
          {isUserAdmin && (
            <button 
              className="napp-btn-outline" 
              onClick={() => setIsAdminView(true)}
              style={{ fontSize: '13px', padding: '6px 12px', borderRadius: '8px' }}
              title="AI Provider Settings"
            >
              ⚙️ <span className="napp-hide-mobile">AI Config</span>
            </button>
          )}
          <div className="napp-user-avatar-wrap">
            <UserButton afterSignOutUrl="/" appearance={{ elements: { userButtonAvatarBox: { width: 34, height: 34 } } }} />
          </div>
        </div>
      </header>

      {/* ── Main Body ────────────────────────────────────────────────────────── */}
      <main className="napp-main-hub">
        {isLoading && !isSimActive ? (
          <div className="napp-state">
            <div className="napp-spinner" />
            <p className="napp-state-text">Physics Engine synthesizing simulation...</p>
          </div>
        ) : error ? (
          <div className="napp-state napp-state-error">
            <div className="napp-error-icon">⚠</div>
            <p className="napp-state-text">{error}</p>
            <div style={{ display: 'flex', gap: '12px' }}>
              <button
                className="napp-btn-primary"
                onClick={handleBackToCatalog}
              >
                ← Back to Catalog
              </button>
              <button
                className="napp-btn-outline"
                onClick={() => setError(null)}
              >
                Dismiss
              </button>
            </div>
          </div>
        ) : isSimActive ? (
          <div className="napp-player-wrap">
            {isLoading ? (
              <div className="napp-state">
                <div className="napp-spinner" />
                <p className="napp-state-text">Loading simulation spec...</p>
              </div>
            ) : currentSpec ? (
              <SimulationPlayer spec={currentSpec} initialParams={paramOverrides} />
            ) : null}
          </div>
        ) : (
          <ConceptCatalog
            concepts={concepts}
            onSelectConcept={(id) => {
              setParamOverrides({});
              setSelectedId(id);
            }}
            onSearchQuery={() => setIsSpotlightOpen(true)}
            isSearching={isLoading}
          />
        )}
      </main>

      {/* ── Footer ──────────────────────────────────────────────────────────── */}
      <footer className="napp-footer">
        <div className="napp-footer-inner">
          <div className="napp-footer-brand">
            <span className="napp-footer-logo">◉ Numora</span>
            <span className="napp-footer-tagline">
              Class 11 & 12 Interactive Physics & Mathematics
            </span>
          </div>
          <nav className="napp-footer-links">
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('docs'); }}>Docs</a>
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('github'); }}>GitHub</a>
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('about'); }}>About</a>
            <a href="#" onClick={(e) => { e.preventDefault(); setStaticPage('contact'); }}>Contact</a>
          </nav>
          <span className="napp-footer-copy">
            © 2026 Numora. Interactive Physics Engine.
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
