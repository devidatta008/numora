import { motion } from "framer-motion";
import { ImageStreamHero } from "./image-stream-hero";
import { ArrowRight, Sparkles, Code2, PlaySquare } from "lucide-react";

const CDN = "https://pub-940ccf6255b54fa799a9b01050e6c227.r2.dev";

const IMAGES = [
  { src: `${CDN}/stock-images/767d99bb371a54d0d36751e8cecae43c.jpg`, alt: "Abstract visualization" },
  { src: `${CDN}/gradients/hero_gradient/hero-gradients-01.png`, alt: "Gradient wash" },
  { src: `${CDN}/stock-images/821d815affa6496c39cbdeeec7a84603.jpg`, alt: "Double-exposure" },
  { src: `${CDN}/gradients/crimson_aura/crimson-aura-02.png`, alt: "Crimson aura" },
  { src: `${CDN}/stock-images/937438c560ada1c83317f2c11b3454b0.jpg`, alt: "Motion-blurred" },
  { src: `${CDN}/gradients/hue-flow/hue-flow-01.png`, alt: "Flowing hue" },
  { src: `${CDN}/stock-images/98f89cb9994f5c382ab964062c4039db.jpg`, alt: "Cloud visualization" },
  { src: `${CDN}/gradients/moon/moon-grade-03.png`, alt: "Moon-toned" },
  { src: `${CDN}/stock-images/ddcbee38be8b7274e19e132d7ab35b53.jpg`, alt: "Colourful cutout" },
  { src: `${CDN}/gradients/hero_gradient/hero-gradients-03.png`, alt: "Layered hero" },
  { src: `${CDN}/gradients/hue-flow/hue-flow-02.png`, alt: "Second flowing hue" },
  { src: `${CDN}/gradients/moon/moon-grade-05.png`, alt: "Deep moon-toned" },
];

interface StoryLandingPageProps {
  onCtaClick: () => void;
  onNavigate: (pageId: string) => void;
}

export function StoryLandingPage({ onCtaClick, onNavigate }: StoryLandingPageProps) {
  return (
    <div className="w-full bg-[#0a0a0a] text-[#eeeeee] overflow-hidden font-sans">
      
      {/* ─── Hero Section ────────────────────────────────────────── */}
      <section className="relative h-screen w-full bg-black">
        <ImageStreamHero
          images={IMAGES}
          speed={30}
          cards={12}
          axis={50}
          className="h-full w-full absolute inset-0"
        >
          {/* Hero Content Overlay with Radial Gradient (not flat mud) */}
          <div className="relative z-10 flex h-full flex-col items-center justify-center text-center px-6 bg-[radial-gradient(circle_at_center,rgba(0,0,0,0.85)_0%,rgba(0,0,0,0.4)_50%,transparent_100%)]">
            
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 1, ease: "easeOut" }}
            >
              <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-[#111111]/80 border border-[#333] mb-8 backdrop-blur-md shadow-[0_0_15px_rgba(0,0,0,0.5)]">
                <Sparkles className="w-3.5 h-3.5 text-[#00ffc6]" />
                <span className="text-[11px] font-bold tracking-[0.2em] text-[#cccccc] uppercase">
                  Numora Physics Engine
                </span>
              </div>
            </motion.div>

            <motion.h1
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 1, ease: "easeOut", delay: 0.1 }}
              className="text-balance text-6xl font-bold tracking-tighter sm:text-8xl mb-6 max-w-4xl"
            >
              Your ideas,<br />
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-[#ffffff] via-[#00ffc6] to-[#00b8ff]">
                made visual.
              </span>
            </motion.h1>

            <motion.p
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 1, ease: "easeOut", delay: 0.2 }}
              className="max-w-2xl text-balance text-lg sm:text-xl text-[#888888] font-light leading-relaxed mb-12"
            >
              Describe any physical system or mathematical concept in natural language. 
              Our engine instantly derives the math and builds a real-time, 
              interactive simulation.
            </motion.p>

            <motion.div
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.8, delay: 0.4 }}
            >
              <button
                onClick={onCtaClick}
                className="group relative inline-flex items-center gap-3 px-8 py-4 bg-white/5 backdrop-blur-md border border-white/10 text-white font-medium text-lg rounded-2xl overflow-hidden transition-all hover:scale-105 active:scale-95 shadow-[0_0_40px_-10px_rgba(0,255,198,0.3)] hover:shadow-[0_0_60px_-15px_rgba(0,255,198,0.6)] hover:border-[#00ffc6]/50"
              >
                <div className="absolute inset-0 bg-gradient-to-r from-[#00ffc6]/20 to-[#00b8ff]/20 opacity-0 group-hover:opacity-100 transition-opacity duration-500" />
                <span className="relative z-10 flex items-center gap-2">
                  Start Simulating 
                  <ArrowRight className="w-5 h-5 text-[#00ffc6] transition-transform group-hover:translate-x-1" />
                </span>
              </button>
            </motion.div>
          </div>
          
          {/* Deep Fade transition to next section */}
          <div className="absolute bottom-0 left-0 right-0 h-64 bg-gradient-to-t from-[#0a0a0a] via-[#0a0a0a]/80 to-transparent z-10" />
        </ImageStreamHero>
      </section>

      {/* ─── Story Section (Minimalist Typography Layout) ──────── */}
      <section className="relative w-full pt-20 pb-40 px-6 sm:px-12 lg:px-24 max-w-7xl mx-auto">
        <div className="text-center mb-32">
          <h2 className="text-4xl md:text-6xl font-bold tracking-tighter mb-6">How It Works</h2>
          <p className="text-[#666] text-xl font-light max-w-2xl mx-auto tracking-wide">
            From natural language to a fully interactive viewport in seconds.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-16 relative">
          
          {/* Glowing Animated Connecting Wire (Desktop) */}
          <div className="hidden md:block absolute top-[60px] left-[15%] right-[15%] h-[1px] bg-gradient-to-r from-transparent via-[#333] to-transparent z-0 overflow-hidden">
             <motion.div 
               className="w-1/3 h-full bg-gradient-to-r from-transparent via-[#00ffc6] to-transparent opacity-50"
               animate={{ x: ["-100%", "300%"] }}
               transition={{ duration: 3, repeat: Infinity, ease: "linear" }}
             />
          </div>

          {/* Step 1 */}
          <div className="relative z-10 flex flex-col items-center text-center group cursor-default">
            <div className="relative w-32 h-32 mb-8 flex items-center justify-center">
              <span className="absolute text-[120px] font-black text-white/5 tracking-tighter -top-8 transition-colors duration-700 group-hover:text-[#00ffc6]/10">01</span>
              <Sparkles className="w-10 h-10 text-[#555] transition-all duration-500 group-hover:text-[#00ffc6] group-hover:scale-110 drop-shadow-[0_0_15px_rgba(0,255,198,0)] group-hover:drop-shadow-[0_0_20px_rgba(0,255,198,0.8)]" />
            </div>
            <h3 className="text-2xl font-semibold mb-4 tracking-tight group-hover:text-white transition-colors duration-500">You Prompt</h3>
            <p className="text-[#888] font-light leading-relaxed px-4 group-hover:text-[#aaa] transition-colors duration-500">
              Type what you want to see. <br/><span className="italic text-[#666] group-hover:text-[#00ffc6]/70 transition-colors">"Simulate a projectile launched at 60 degrees from a 10m cliff."</span>
            </p>
          </div>

          {/* Step 2 */}
          <div className="relative z-10 flex flex-col items-center text-center group cursor-default">
            <div className="relative w-32 h-32 mb-8 flex items-center justify-center">
              <span className="absolute text-[120px] font-black text-white/5 tracking-tighter -top-8 transition-colors duration-700 group-hover:text-[#00b8ff]/10">02</span>
              <Code2 className="w-10 h-10 text-[#555] transition-all duration-500 group-hover:text-[#00b8ff] group-hover:scale-110 drop-shadow-[0_0_15px_rgba(0,184,255,0)] group-hover:drop-shadow-[0_0_20px_rgba(0,184,255,0.8)]" />
            </div>
            <h3 className="text-2xl font-semibold mb-4 tracking-tight group-hover:text-white transition-colors duration-500">AI Derives</h3>
            <p className="text-[#888] font-light leading-relaxed px-4 group-hover:text-[#aaa] transition-colors duration-500">
              Numora's engine understands the physics, derives the governing equations, and generates a strict parameter schema.
            </p>
          </div>

          {/* Step 3 */}
          <div className="relative z-10 flex flex-col items-center text-center group cursor-default">
            <div className="relative w-32 h-32 mb-8 flex items-center justify-center">
              <span className="absolute text-[120px] font-black text-white/5 tracking-tighter -top-8 transition-colors duration-700 group-hover:text-[#a855f7]/10">03</span>
              <PlaySquare className="w-10 h-10 text-[#555] transition-all duration-500 group-hover:text-[#a855f7] group-hover:scale-110 drop-shadow-[0_0_15px_rgba(168,85,247,0)] group-hover:drop-shadow-[0_0_20px_rgba(168,85,247,0.8)]" />
            </div>
            <h3 className="text-2xl font-semibold mb-4 tracking-tight group-hover:text-white transition-colors duration-500">You Interact</h3>
            <p className="text-[#888] font-light leading-relaxed px-4 group-hover:text-[#aaa] transition-colors duration-500">
              A high-performance WebGL viewport renders instantly, complete with live parameter sliders and real-time graphs.
            </p>
          </div>

        </div>
      </section>

      {/* ─── Simple Footer ───────────────────────────────────────── */}
      <footer className="w-full border-t border-[#1a1a1a] py-12 px-6">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center gap-6">
          <div className="flex items-center gap-3 opacity-50 hover:opacity-100 transition-opacity">
            <div className="w-6 h-6 rounded-full bg-white flex items-center justify-center">
              <span className="text-black font-bold text-[10px]">◉</span>
            </div>
            <span className="text-lg font-semibold tracking-tight text-white">Numora</span>
          </div>
          <div className="flex gap-8 text-[13px] font-medium tracking-wide text-[#666] uppercase">
            <button onClick={() => onNavigate('about')} className="hover:text-white transition-colors">About</button>
            <button onClick={() => onNavigate('docs')} className="hover:text-white transition-colors">Docs</button>
            <a href="https://github.com/devidatta008/numora" target="_blank" rel="noreferrer" className="hover:text-white transition-colors">GitHub</a>
          </div>
        </div>
      </footer>
    </div>
  );
}
