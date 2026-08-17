"use client";

import { useMemo, useRef, useState, useEffect, useCallback } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Environment, ContactShadows } from "@react-three/drei";
import * as THREE from "three";
import { motion, AnimatePresence } from "framer-motion";
import { ArrowRight, Atom, FlaskConical, Layers, BookOpen, Star, Zap, Code } from "lucide-react";
import { useUser, UserButton } from "@clerk/clerk-react";

/* ─── HeartCurve ────────────────────────────────────────────────────────────── */
class HeartCurve extends THREE.Curve<THREE.Vector3> {
  constructor() { super(); }
  getPoint(t: number, optionalTarget = new THREE.Vector3()) {
    t = t * Math.PI * 2;
    const x = 16 * Math.pow(Math.sin(t), 3);
    const y = 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t);
    return optionalTarget.set(x * 0.002, (y + 6) * 0.002, 0);
  }
}
const sharedHeartCurve = new HeartCurve();

/* ─── Materials ─────────────────────────────────────────────────────────────── */
const earBaseMat = new THREE.MeshStandardMaterial({ color: "#f0f0f0", roughness: 0.5 });
const earRingMat = new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.3 });
const earCenterMat = new THREE.MeshStandardMaterial({ color: "#cccccc", roughness: 0.8 });
const antennaBaseMat = new THREE.MeshStandardMaterial({ color: "#999999", roughness: 0.4, metalness: 0.5 });
const antennaStickMat = new THREE.MeshStandardMaterial({ color: "#d0d0d0", roughness: 0.4, metalness: 0.2 });
const antennaTipMat = new THREE.MeshStandardMaterial({ color: "#ff3366", roughness: 0.2, toneMapped: false });
const eyeMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(2, 2, 2), toneMapped: false, transparent: true });
const heartMat = new THREE.MeshBasicMaterial({ color: "#ff3366", toneMapped: false });

/* ─── ResponsiveGroup ───────────────────────────────────────────────────────── */
function ResponsiveGroup({ children, scale = 1 }: { children: React.ReactNode; scale?: number }) {
  const { viewport } = useThree();
  const s = Math.min(1.3, viewport.width / 2.8) * scale;
  return <group scale={s}>{children}</group>;
}

/* ─── GlassCapsule ──────────────────────────────────────────────────────────── */
function GlassCapsule({ color, power, intensity }: { color: string; power: number; intensity: number }) {
  const materialRef = useRef<THREE.ShaderMaterial>(null);
  const uniforms = useMemo(() => ({
    color: { value: new THREE.Color("#ffffff") },
    power: { value: 2.5 },
    intensity: { value: 0.6 },
  }), []);
  useFrame(() => {
    if (materialRef.current) {
      materialRef.current.uniforms.color.value.set(color);
      materialRef.current.uniforms.power.value = power;
      materialRef.current.uniforms.intensity.value = intensity;
    }
  });
  return (
    <mesh>
      <sphereGeometry args={[0.3, 64, 64, 0, Math.PI * 2, 0, Math.PI]} />
      <shaderMaterial ref={materialRef} uniforms={uniforms}
        vertexShader={`varying vec3 vNormal; varying vec3 vViewPosition; void main() { vec4 mvPosition = modelViewMatrix * vec4(position, 1.0); vViewPosition = -mvPosition.xyz; vNormal = normalize(normalMatrix * normal); gl_Position = projectionMatrix * mvPosition; }`}
        fragmentShader={`uniform vec3 color; uniform float power; uniform float intensity; varying vec3 vNormal; varying vec3 vViewPosition; void main() { vec3 normal = normalize(vNormal); vec3 viewDir = normalize(vViewPosition); float fresnel = 1.0 - max(dot(viewDir, normal), 0.0); fresnel = pow(fresnel, power); gl_FragColor = vec4(color, fresnel * intensity); }`}
        transparent={true} blending={THREE.AdditiveBlending} depthWrite={false}
      />
    </mesh>
  );
}

/* ─── RobotEar ──────────────────────────────────────────────────────────────── */
function RobotEar({ position, scale = 1, isLeft = false }: { position: [number, number, number]; scale?: number; isLeft?: boolean }) {
  const dir = isLeft ? -1 : 1;
  return (
    <group position={position} scale={scale}>
      <mesh rotation={[0, 0, Math.PI / 2]} castShadow receiveShadow material={earBaseMat}><cylinderGeometry args={[0.04, 0.04, 0.025, 32]} /></mesh>
      <mesh position={[dir * 0.012, 0, 0]} rotation={[0, 0, Math.PI / 2]} castShadow receiveShadow material={earRingMat}><torusGeometry args={[0.032, 0.008, 16, 32]} /></mesh>
      <mesh position={[dir * 0.012, 0, 0]} rotation={[0, 0, Math.PI / 2]} castShadow receiveShadow material={earCenterMat}><cylinderGeometry args={[0.03, 0.03, 0.005, 32]} /></mesh>
      <group position={[dir * 0.015, 0.035, 0]} rotation={[-0.4, 0, 0]}>
        <mesh position={[0, 0.01, 0]} castShadow receiveShadow material={antennaBaseMat}><cylinderGeometry args={[0.006, 0.008, 0.02, 16]} /></mesh>
        <mesh position={[0, 0.06, 0]} castShadow receiveShadow material={antennaStickMat}><cylinderGeometry args={[0.003, 0.003, 0.1, 8]} /></mesh>
        <mesh position={[0, 0.11, 0]} castShadow receiveShadow material={antennaTipMat}><sphereGeometry args={[0.006, 16, 16]} /></mesh>
      </group>
    </group>
  );
}

/* ─── RobotEye ──────────────────────────────────────────────────────────────── */
function RobotEye({ position, rotation, scale = 1, blinkDuration = 0.45, blinkCycle = 3.0, isLovedRef }: {
  position: [number, number, number]; rotation: [number, number, number]; scale?: number;
  blinkDuration?: number; blinkCycle?: number; isLovedRef: React.MutableRefObject<boolean>;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const normalEyesRef = useRef<THREE.Group>(null);
  const heartEyeRef = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (!groupRef.current || !normalEyesRef.current || !heartEyeRef.current) return;
    const isHeart = isLovedRef.current;
    normalEyesRef.current.visible = !isHeart;
    heartEyeRef.current.visible = isHeart;
    const cycle = clock.getElapsedTime() % blinkCycle;
    let sy = 1;
    if (cycle < blinkDuration && !isHeart) sy = Math.max(0.05, 1 - Math.sin((cycle / blinkDuration) * Math.PI));
    groupRef.current.scale.set(scale, scale * sy, scale);
  });
  const { topPath, bottomPath } = useMemo(() => {
    const w = 0.025, h = 0.035, r = 0.02, g = 0.005;
    const tPath = new THREE.CurvePath<THREE.Vector3>();
    tPath.add(new THREE.LineCurve3(new THREE.Vector3(-w, g, 0), new THREE.Vector3(-w, h - r, 0)));
    tPath.add(new THREE.QuadraticBezierCurve3(new THREE.Vector3(-w, h - r, 0), new THREE.Vector3(-w, h, 0), new THREE.Vector3(-w + r, h, 0)));
    tPath.add(new THREE.LineCurve3(new THREE.Vector3(-w + r, h, 0), new THREE.Vector3(w - r, h, 0)));
    tPath.add(new THREE.QuadraticBezierCurve3(new THREE.Vector3(w - r, h, 0), new THREE.Vector3(w, h, 0), new THREE.Vector3(w, h - r, 0)));
    tPath.add(new THREE.LineCurve3(new THREE.Vector3(w, h - r, 0), new THREE.Vector3(w, g, 0)));
    const bPath = new THREE.CurvePath<THREE.Vector3>();
    bPath.add(new THREE.LineCurve3(new THREE.Vector3(-w, -g, 0), new THREE.Vector3(-w, -(h - r), 0)));
    bPath.add(new THREE.QuadraticBezierCurve3(new THREE.Vector3(-w, -(h - r), 0), new THREE.Vector3(-w, -h, 0), new THREE.Vector3(-w + r, -h, 0)));
    bPath.add(new THREE.LineCurve3(new THREE.Vector3(-w + r, -h, 0), new THREE.Vector3(w - r, -h, 0)));
    bPath.add(new THREE.QuadraticBezierCurve3(new THREE.Vector3(w - r, -h, 0), new THREE.Vector3(w, -h, 0), new THREE.Vector3(w, -(h - r), 0)));
    bPath.add(new THREE.LineCurve3(new THREE.Vector3(w, -(h - r), 0), new THREE.Vector3(w, -g, 0)));
    return { topPath: tPath, bottomPath: bPath };
  }, []);
  return (
    <group ref={groupRef} position={position} rotation={rotation} scale={scale}>
      <mesh ref={heartEyeRef} visible={false} material={heartMat}><tubeGeometry args={[sharedHeartCurve, 64, 0.0035, 8, true]} /></mesh>
      <group ref={normalEyesRef}>
        <mesh material={eyeMat}><tubeGeometry args={[topPath, 20, 0.0035, 8, false]} /></mesh>
        <mesh material={eyeMat}><tubeGeometry args={[bottomPath, 20, 0.0035, 8, false]} /></mesh>
      </group>
    </group>
  );
}

/* ─── PBR Textures ──────────────────────────────────────────────────────────── */
function generatePbrTexturesAsync(): Promise<{ colorMap: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture }> {
  return new Promise((resolve) => {
    setTimeout(() => {
      const size = 512;
      const canvasC = document.createElement("canvas"), canvasB = document.createElement("canvas");
      canvasC.width = canvasB.width = canvasC.height = canvasB.height = size;
      const ctxC = canvasC.getContext("2d"), ctxB = canvasB.getContext("2d");
      if (ctxC && ctxB) {
        ctxC.fillStyle = "#dcdcdc"; ctxC.fillRect(0, 0, size, size);
        ctxB.fillStyle = "#808080"; ctxB.fillRect(0, 0, size, size);
        for (let i = 0; i < 10000; i++) {
          const x = Math.random() * size, y = Math.random() * size, r = 0.5 + Math.random() * 1.5, d = Math.random() > 0.15;
          ctxC.beginPath(); ctxC.arc(x, y, r, 0, Math.PI * 2); ctxC.fillStyle = d ? "#222" : "#ddd"; ctxC.fill();
          ctxB.beginPath(); ctxB.arc(x, y, r, 0, Math.PI * 2); ctxB.fillStyle = d ? "#000" : "#fff"; ctxB.fill();
        }
      }
      const texC = new THREE.CanvasTexture(canvasC), texB = new THREE.CanvasTexture(canvasB);
      [texC, texB].forEach((t) => { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(6, 3); t.needsUpdate = true; });
      resolve({ colorMap: texC, bumpMap: texB });
    }, 0);
  });
}

/* ─── RobotPrototype ────────────────────────────────────────────────────────── */
function RobotPrototype({ color = "#c4c4c4", pantallaColor = "#00ffc6", pantallaBrillo = 1.2, blinkCycle = 3.0, metalness = 0.0, onLove }: {
  color?: string; pantallaColor?: string; pantallaBrillo?: number; blinkCycle?: number; metalness?: number; onLove?: () => void;
}) {
  const isLovedRef = useRef(false);
  const timeoutRef = useRef<number | null>(null);
  const bodyRef = useRef<THREE.Group>(null);
  const headRef = useRef<THREE.Group>(null);
  const [textures, setTextures] = useState<{ colorMap: THREE.CanvasTexture | null; bumpMap: THREE.CanvasTexture | null }>({ colorMap: null, bumpMap: null });

  useFrame((state, delta) => {
    if (!bodyRef.current || !headRef.current) return;
    const dt = Math.min(delta, 0.1);
    const tx = state.pointer.x, ty = state.pointer.y;
    const maxX = state.viewport.width / 5;
    bodyRef.current.position.x = THREE.MathUtils.lerp(bodyRef.current.position.x, tx * maxX, 0.4 * dt);
    const rel = tx - bodyRef.current.position.x / 2.5;
    bodyRef.current.rotation.y = THREE.MathUtils.lerp(bodyRef.current.rotation.y, -rel * 0.95, 12 * dt);
    bodyRef.current.rotation.x = THREE.MathUtils.lerp(bodyRef.current.rotation.x, -ty * 0.25, 12 * dt);
    bodyRef.current.rotation.z = THREE.MathUtils.lerp(bodyRef.current.rotation.z, -rel * 0.15, 12 * dt);
    headRef.current.rotation.y = THREE.MathUtils.lerp(headRef.current.rotation.y, rel * 1.8, 22 * dt);
    headRef.current.rotation.x = THREE.MathUtils.lerp(headRef.current.rotation.x, -ty * 0.3, 22 * dt);
  });

  useEffect(() => {
    let mounted = true;
    let maps: { colorMap: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } | null = null;
    generatePbrTexturesAsync().then((res) => { if (mounted) { maps = res; setTextures(res); } else { res.colorMap.dispose(); res.bumpMap.dispose(); } });
    return () => { mounted = false; if (maps) { maps.colorMap.dispose(); maps.bumpMap.dispose(); } };
  }, []);

  const handlePointerDown = (e: import("@react-three/fiber").ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    isLovedRef.current = true;
    onLove?.();
    if (timeoutRef.current) clearTimeout(timeoutRef.current);
    timeoutRef.current = setTimeout(() => { isLovedRef.current = false; }, 2000) as unknown as number;
  };

  const neckProfile = useMemo(() => [
    new THREE.Vector2(0.1, -0.05), new THREE.Vector2(0.215, -0.05),
    new THREE.Vector2(0.28, 0.02), new THREE.Vector2(0.295, 0.045),
    new THREE.Vector2(0.27, 0.055), new THREE.Vector2(0.1, 0.055),
  ], []);

  const headMat = useMemo(() => new THREE.MeshStandardMaterial({ color: "#111111", roughness: 1.0, metalness: 0.0 }), []);
  if (!textures.colorMap) return null;

  const mp = { color, map: textures.colorMap!, bumpMap: textures.bumpMap!, bumpScale: 0.005, roughness: 1.0, metalness, envMapIntensity: 0.0 };

  return (
    <group ref={bodyRef} position={[0, -0.3, 0]}
      onPointerDown={handlePointerDown}
      onPointerOver={() => (document.body.style.cursor = "pointer")}
      onPointerOut={() => (document.body.style.cursor = "")}
    >
      <mesh castShadow receiveShadow><sphereGeometry args={[0.43, 64, 64, 0, Math.PI * 2, Math.PI * 0.15, Math.PI * 0.85]} /><meshStandardMaterial {...mp} /></mesh>
      <mesh position={[0, 0.34, 0]} rotation={[Math.PI / 2, 0, 0]} castShadow receiveShadow>
        <torusGeometry args={[0.235, 0.025, 32, 64]} /><meshStandardMaterial {...mp} />
      </mesh>
      <mesh position={[0, 0.38, 0]} receiveShadow castShadow><latheGeometry args={[neckProfile, 64]} /><meshStandardMaterial {...mp} /></mesh>
      <group ref={headRef} position={[0, 0.6, 0]}>
        <mesh material={headMat} castShadow receiveShadow><sphereGeometry args={[0.28, 64, 64, 0, Math.PI * 2, 0, Math.PI]} /></mesh>
        <GlassCapsule color={pantallaColor} power={3.8} intensity={pantallaBrillo} />
        <group position={[0, -0.02, 0.29]}>
          <RobotEye position={[-0.07, 0, 0]} rotation={[0, -0.2, 0]} scale={1.1} blinkCycle={blinkCycle} isLovedRef={isLovedRef} />
          <RobotEye position={[0.07, 0, 0]} rotation={[0, 0.2, 0]} scale={1.1} blinkCycle={blinkCycle} isLovedRef={isLovedRef} />
        </group>
        <RobotEar position={[-0.29, 0, 0]} isLeft scale={1.3} />
        <RobotEar position={[0.29, 0, 0]} scale={1.3} />
      </group>
    </group>
  );
}

/* ─── Custom Cursor ─────────────────────────────────────────────────────────── */
export function CustomCursor() {
  const cursorRef = useRef<HTMLDivElement>(null);
  const trailRef = useRef<HTMLDivElement>(null);
  const pos = useRef({ x: -100, y: -100 });
  const trail = useRef({ x: -100, y: -100 });
  const raf = useRef<number>(0);

  useEffect(() => {
    const move = (e: MouseEvent) => { pos.current = { x: e.clientX, y: e.clientY }; };
    document.addEventListener("mousemove", move);
    const tick = () => {
      trail.current.x += (pos.current.x - trail.current.x) * 0.12;
      trail.current.y += (pos.current.y - trail.current.y) * 0.12;
      if (cursorRef.current) {
        cursorRef.current.style.transform = `translate(${pos.current.x - 6}px, ${pos.current.y - 6}px)`;
      }
      if (trailRef.current) {
        trailRef.current.style.transform = `translate(${trail.current.x - 16}px, ${trail.current.y - 16}px)`;
      }
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => { 
      document.removeEventListener("mousemove", move); 
      cancelAnimationFrame(raf.current); 
      document.body.style.cursor = ""; 
    };
  }, []);

  return (
    <div className="rh-cursor-wrapper" style={{ position: "fixed", inset: 0, pointerEvents: "none", zIndex: 9999 }}>
      <div ref={trailRef} className="rh-cursor-trail" />
      <div ref={cursorRef} className="rh-cursor-dot" />
    </div>
  );
}

/* ─── RobotCanvasBackground ─────────────────────────────────────────────────── */
export function RobotCanvasBackground({
  color = "#c4c4c4",
  scale = 1,
  pantallaColor = "#00ffc6",
  pantallaBrillo = 1.2,
  blinkCycle = 3.0,
  metalness = 0.0,
  onLove
}: {
  color?: string;
  scale?: number;
  pantallaColor?: string;
  pantallaBrillo?: number;
  blinkCycle?: number;
  metalness?: number;
  onLove?: () => void;
}) {
  return (
    <Canvas shadows camera={{ position: [0, 0.2, 6], fov: 34 }} style={{ cursor: "none", background: "transparent" }}>
      <ambientLight intensity={0.78} />
      <Environment preset="studio" blur={0.5} />
      <ResponsiveGroup scale={scale}>
        <ContactShadows position={[0, -0.79, 0]} opacity={0.85} scale={15} blur={1.7} far={2.5} color="#000000" />
        <RobotPrototype color={color} pantallaColor={pantallaColor} pantallaBrillo={pantallaBrillo} blinkCycle={blinkCycle} metalness={metalness} onLove={onLove} />
      </ResponsiveGroup>
    </Canvas>
  );
}

/* ─── Topics ────────────────────────────────────────────────────────────────── */
const TOPICS = [
  { icon: Atom, label: "Quantum Physics" },
  { icon: Layers, label: "Wave Optics" },
  { icon: Zap, label: "Electromagnetism" },
  { icon: FlaskConical, label: "Calculus" },
  { icon: Star, label: "Orbital Mechanics" },
  { icon: BookOpen, label: "Thermodynamics" },
];

/* ─── Exports ───────────────────────────────────────────────────────────────── */
export interface RobotHeroProps {
  onCtaClick?: () => void;
  onAuthClick?: () => void;
  onNavigate?: (pageId: string) => void;
  color?: string;
  scale?: number;
  pantallaColor?: string;
  pantallaBrillo?: number;
  blinkCycle?: number;
  metalness?: number;
}

export function RobotHero({
  onCtaClick,
  onAuthClick,
  onNavigate,
  color = "#c4c4c4",
  scale = 1,
  pantallaColor = "#00ffc6",
  pantallaBrillo = 1.2,
  blinkCycle = 3.0,
  metalness = 0.0,
}: RobotHeroProps = {}) {
  const [loved, setLoved] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { isSignedIn } = useUser();

  const handleLove = useCallback(() => {
    setLoved(true);
    setTimeout(() => setLoved(false), 2200);
  }, []);

  return (
    <div className="rh-wrap">
      {/* Custom cursor */}
      <CustomCursor />

      {/* Background */}
      <div className="rh-bg" />

      {/* ── Navbar ── */}
      <nav className="rh-nav">
        <div className="rh-nav-inner">
          <div className="rh-logo">
            <span className="rh-logo-mark">◉</span>
            <span className="rh-logo-text">Numora</span>
          </div>

          <div className="rh-nav-links">
            {[
              { id: 'docs', label: 'Documentation' },
              { id: 'about', label: 'About' },
              { id: 'github', label: 'Open Source' },
              { id: 'contact', label: 'Contact' }
            ].map(({ id, label }) => (
              <a key={id} href={`#${id}`} className="rh-nav-link" onClick={(e) => {
                e.preventDefault();
                onNavigate?.(id);
              }}>{label}</a>
            ))}
          </div>

          <div className="rh-nav-right">
            {!isSignedIn ? (
              <button className="rh-btn-ghost" onClick={onAuthClick}>Sign In</button>
            ) : (
              <UserButton afterSignOutUrl="/" appearance={{ elements: { userButtonAvatarBox: { width: 32, height: 32 } } }} />
            )}
            <button className="rh-btn-cyan" onClick={onCtaClick}>
              Enter Simulation <ArrowRight size={14} />
            </button>
          </div>

          {/* Mobile hamburger */}
          <button className="rh-hamburger" onClick={() => setMobileMenuOpen(v => !v)} aria-label="Menu">
            <span className={mobileMenuOpen ? "open" : ""} />
            <span className={mobileMenuOpen ? "open" : ""} />
            <span className={mobileMenuOpen ? "open" : ""} />
          </button>
        </div>

        {/* Mobile menu */}
        <AnimatePresence>
          {mobileMenuOpen && (
            <motion.div className="rh-mobile-menu"
              initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.2 }}
            >
              {[
                { id: 'docs', label: 'Documentation' },
                { id: 'about', label: 'About' },
                { id: 'github', label: 'Open Source' },
                { id: 'contact', label: 'Contact' }
              ].map(({ id, label }) => (
                <a key={id} href={`#${id}`} className="rh-mobile-link" onClick={(e) => { 
                  e.preventDefault(); 
                  setMobileMenuOpen(false); 
                  onNavigate?.(id);
                }}>{label}</a>
              ))}
              <div className="rh-mobile-actions">
                {!isSignedIn ? (
                  <button className="rh-btn-ghost" onClick={() => { setMobileMenuOpen(false); onAuthClick?.(); }}>Sign In</button>
                ) : (
                  <UserButton afterSignOutUrl="/" appearance={{ elements: { userButtonAvatarBox: { width: 32, height: 32 } } }} />
                )}
                <button className="rh-btn-cyan" onClick={() => { setMobileMenuOpen(false); onCtaClick?.(); }}>
                  Enter Simulation
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="rh-nav-line" />
      </nav>

      {/* ── Hero ── */}
      <div className="rh-hero">
        {/* LEFT: copy */}
        <motion.div
          className="rh-copy"
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
        >
          <motion.div className="rh-badge"
            initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: 0.1 }}
          >
            <span className="rh-badge-dot" />
            AI-Powered Physics Engine
          </motion.div>

          <h1 className="rh-headline">
            Physics &amp; Math,<br />
            <span className="rh-headline-accent">Made Visual.</span>
          </h1>

          <p className="rh-sub">
            Where equations become experiences.
          </p>

          <div className="rh-actions">
            <button className="rh-btn-primary" onClick={onCtaClick}>
              <span>Start Exploring</span>
              <ArrowRight size={16} />
            </button>
            {!isSignedIn && (
              <button className="rh-btn-outline" onClick={onAuthClick}>
                Create Account
              </button>
            )}
          </div>

          <div className="rh-topics">
            {TOPICS.map(({ icon: Icon, label }) => (
              <div key={label} className="rh-topic-pill">
                <Icon size={11} />
                {label}
              </div>
            ))}
          </div>
        </motion.div>

        {/* RIGHT: full robot canvas */}
        <motion.div
          className="rh-canvas-wrap"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.9, delay: 0.2 }}
        >
          {/* Watermark */}
          <div className="rh-watermark" aria-hidden>NUMORA</div>

          <RobotCanvasBackground
            color={color}
            scale={scale}
            pantallaColor={pantallaColor}
            pantallaBrillo={pantallaBrillo}
            blinkCycle={blinkCycle}
            metalness={metalness}
            onLove={handleLove}
          />

          {/* Love flash */}
          <AnimatePresence>
            {loved && (
              <motion.div className="rh-love-flash"
                initial={{ opacity: 0, scale: 0.8 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 1.2 }}
                transition={{ duration: 0.3 }}
              >♥</motion.div>
            )}
          </AnimatePresence>

          <div className="rh-canvas-hint">Click me ♥</div>
        </motion.div>
      </div>

      {/* ── Dark CTA Section ── */}
      <div id="features" className="rh-dark-cta">
        {/* Ticker */}
        <div className="rh-ticker">
          <div className="rh-ticker-track">
            {Array(4).fill("INTERACTIVE PHYSICS ✦ REAL-TIME SIMULATION ✦ AI POWERED ✦ MATHEMATICAL VISUALIZATION ✦ OPEN SOURCE ✦ ").map((text, i) => (
              <span key={i}>{text}</span>
            ))}
          </div>
        </div>

        {/* Content */}
        <div className="rh-dark-content">
          <h2 className="rh-dark-headline">Ready to begin?</h2>
          
          <div className="rh-dark-buttons">
            <button className="rh-dark-btn" onClick={() => onNavigate?.('docs')}>
              <Code size={18} /> Documentation
            </button>
            <button className="rh-dark-btn" onClick={onCtaClick}>
              <Zap size={18} /> Enter Simulation
            </button>
          </div>

          <div className="rh-dark-links">
            <a href="#" onClick={(e) => { e.preventDefault(); onNavigate?.('privacy'); }}>Privacy Policy</a>
            <a href="#" onClick={(e) => { e.preventDefault(); onNavigate?.('terms'); }}>Terms of Service</a>
            <a href="#" onClick={(e) => { e.preventDefault(); onNavigate?.('support'); }}>Support</a>
          </div>
        </div>
        
        {/* Giant background text */}
        <div className="rh-dark-watermark">NUMORA</div>
        <div className="rh-dark-footer-copy">© 2026 Numora. All rights reserved.</div>
      </div>
    </div>
  );
}

export default RobotHero;
