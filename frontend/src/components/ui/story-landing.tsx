import React from "react";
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
    <div className="w-full bg-[#0a0a0a] text-white overflow-hidden font-sans">
      
      {/* ─── Hero Section ────────────────────────────────────────── */}
      <section className="relative h-screen w-full">
        <ImageStreamHero
          images={IMAGES}
          speed={22}
          cards={12}
          axis={50}
          className="h-full w-full absolute inset-0"
        >
          {/* Hero Content Overlay */}
          <div className="relative z-10 flex h-full flex-col items-center justify-center text-center px-6 bg-black/40 backdrop-blur-[2px]">
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            >
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/10 border border-white/20 mb-6 backdrop-blur-md">
                <Sparkles className="w-4 h-4 text-[#00ffc6]" />
                <span className="text-sm font-medium tracking-wide text-[#eeeeee]">Numora AI Physics Engine</span>
              </div>
            </motion.div>

            <motion.h1
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.8, ease: "easeOut", delay: 0.1 }}
              className="text-balance text-5xl font-bold tracking-tight sm:text-7xl mb-6 max-w-4xl"
              style={{ textShadow: "0 4px 24px rgba(0,0,0,0.5)" }}
            >
              Your ideas, <br />
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-[#00ffc6] to-[#00b8ff]">
                made visual.
              </span>
            </motion.h1>

            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.8, ease: "easeOut", delay: 0.2 }}
              className="max-w-xl text-balance text-lg text-gray-300 mb-10"
            >
              Describe any physical system or mathematical concept in plain English. 
              Our AI derives the math, writes the engine, and builds a real-time 
              simulation instantly.
            </motion.p>

            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.5, delay: 0.4 }}
            >
              <button
                onClick={onCtaClick}
                className="group relative inline-flex items-center gap-3 px-8 py-4 bg-[#00ffc6] text-black font-semibold text-lg rounded-xl overflow-hidden transition-transform hover:scale-105 active:scale-95"
              >
                <span className="relative z-10 flex items-center gap-2">
                  Start Simulating <ArrowRight className="w-5 h-5 transition-transform group-hover:translate-x-1" />
                </span>
                <div className="absolute inset-0 bg-white/20 translate-y-full group-hover:translate-y-0 transition-transform duration-300 ease-out" />
              </button>
            </motion.div>
          </div>
          
          {/* Fade transition to next section */}
          <div className="absolute bottom-0 left-0 right-0 h-48 bg-gradient-to-t from-[#0a0a0a] to-transparent z-10" />
        </ImageStreamHero>
      </section>

      {/* ─── Story Section (How it works) ────────────────────────── */}
      <section className="relative w-full py-32 px-6 sm:px-12 lg:px-24 max-w-7xl mx-auto">
        <div className="text-center mb-24">
          <h2 className="text-3xl md:text-5xl font-bold tracking-tight mb-4">How Numora Works</h2>
          <p className="text-gray-400 text-lg max-w-2xl mx-auto">From natural language to a fully interactive viewport in seconds.</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-12 relative">
          {/* Connecting Line */}
          <div className="hidden md:block absolute top-[45px] left-[15%] right-[15%] h-[2px] bg-gradient-to-r from-transparent via-[#333] to-transparent z-0" />

          {/* Step 1 */}
          <div className="relative z-10 flex flex-col items-center text-center group">
            <div className="w-24 h-24 rounded-2xl bg-[#111] border border-[#333] flex items-center justify-center mb-8 shadow-xl transition-colors group-hover:border-[#00ffc6] group-hover:bg-[#00ffc6]/5">
              <Sparkles className="w-10 h-10 text-[#00ffc6]" />
            </div>
            <h3 className="text-2xl font-semibold mb-3">1. You Prompt</h3>
            <p className="text-gray-400 leading-relaxed">
              Type what you want to see. <br/><i>"Simulate a projectile launched at 60 degrees from a 10m cliff."</i>
            </p>
          </div>

          {/* Step 2 */}
          <div className="relative z-10 flex flex-col items-center text-center group">
            <div className="w-24 h-24 rounded-2xl bg-[#111] border border-[#333] flex items-center justify-center mb-8 shadow-xl transition-colors group-hover:border-[#00b8ff] group-hover:bg-[#00b8ff]/5">
              <Code2 className="w-10 h-10 text-[#00b8ff]" />
            </div>
            <h3 className="text-2xl font-semibold mb-3">2. AI Derives</h3>
            <p className="text-gray-400 leading-relaxed">
              Numora's AI understands the physics, derives the governing equations, and generates a strict JSON schema.
            </p>
          </div>

          {/* Step 3 */}
          <div className="relative z-10 flex flex-col items-center text-center group">
            <div className="w-24 h-24 rounded-2xl bg-[#111] border border-[#333] flex items-center justify-center mb-8 shadow-xl transition-colors group-hover:border-[#a855f7] group-hover:bg-[#a855f7]/5">
              <PlaySquare className="w-10 h-10 text-[#a855f7]" />
            </div>
            <h3 className="text-2xl font-semibold mb-3">3. You Interact</h3>
            <p className="text-gray-400 leading-relaxed">
              The engine renders a high-performance WebGL/Canvas viewport with live parameter sliders and real-time graphs.
            </p>
          </div>
        </div>
      </section>

      {/* ─── Simple Footer ───────────────────────────────────────── */}
      <footer className="w-full border-t border-[#222] py-12 px-6">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center gap-6">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-full bg-white flex items-center justify-center">
              <span className="text-black font-bold text-sm">◉</span>
            </div>
            <span className="text-xl font-semibold tracking-tight">Numora</span>
          </div>
          <div className="flex gap-6 text-sm text-gray-400">
            <button onClick={() => onNavigate('about')} className="hover:text-white transition-colors">About</button>
            <button onClick={() => onNavigate('docs')} className="hover:text-white transition-colors">Docs</button>
            <a href="https://github.com/devidatta008/numora" target="_blank" rel="noreferrer" className="hover:text-white transition-colors">GitHub</a>
          </div>
        </div>
      </footer>
    </div>
  );
}
