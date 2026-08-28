import React, { useState, useEffect, useRef } from 'react';
import { motion } from 'framer-motion';
import './AILoadingState.css';

const STREAM_LOGS = [
  "[System]: Connection established with Numora AI Core.",
  "[AI]: Parsing natural language request...",
  "[AI]: Extracting physical principles and constraints.",
  "[AI]: Mapping to taxonomy domain...",
  "[Engine]: Initializing simulation builder.",
  "[Physics]: Formulating governing equations (LaTeX).",
  "[Physics]: Checking dimensional consistency...",
  "[Physics]: Dimensional check OK (L, M, T, I, Theta).",
  "[State]: Defining variable space and boundary limits.",
  "[Solver]: Selecting numerical integrator (RK45/Analytic).",
  "[Renderer]: Constructing 2D coordinate space.",
  "[Renderer]: Binding state variables to visual elements.",
  "[System]: Synthesizing interactive components.",
  "[AI]: Generating pedagogical narration...",
  "[System]: Finalizing Numora Concept Spec JSON.",
  "[System]: Preparing to launch simulation environment..."
];

export const AILoadingState: React.FC = () => {
  const [logs, setLogs] = useState<string[]>([]);
  const terminalRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let currentIndex = 0;
    
    // Add first log immediately
    setLogs([STREAM_LOGS[0]]);
    currentIndex++;

    const interval = setInterval(() => {
      if (currentIndex < STREAM_LOGS.length) {
        setLogs(prev => [...prev, STREAM_LOGS[currentIndex]]);
        currentIndex++;
      } else {
        clearInterval(interval);
      }
    }, 1200); // Add a new log every ~1.2s

    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    // Auto-scroll terminal to bottom
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight;
    }
  }, [logs]);

  return (
    <div className="ai-loading-container">
      {/* Left side: Visual representation */}
      <div className="ai-loading-visual">
        <div className="ai-loading-orb-wrap">
          <motion.div 
            className="ai-loading-orb"
            animate={{
              scale: [1, 1.2, 1],
              rotate: [0, 180, 360],
              borderRadius: ["50%", "40%", "50%"]
            }}
            transition={{ duration: 3, repeat: Infinity, ease: "easeInOut" }}
          />
          <motion.div 
            className="ai-loading-orb-core"
            animate={{ scale: [1, 0.8, 1] }}
            transition={{ duration: 1.5, repeat: Infinity, ease: "easeInOut" }}
          />
        </div>
        <h3 className="ai-visual-title">Synthesizing Simulation</h3>
        <p className="ai-visual-subtitle">Numora AI Engine</p>
      </div>
      
      {/* Right side: AI Thought Stream Box */}
      <div className="ai-loading-terminal-box">
        <div className="terminal-header">
          <div className="terminal-dots">
            <span className="dot red"></span>
            <span className="dot yellow"></span>
            <span className="dot green"></span>
          </div>
          <div className="terminal-title">AI Processing Stream</div>
        </div>
        <div className="terminal-content" ref={terminalRef}>
          {logs.map((log, i) => (
            <motion.div 
              key={i} 
              className="terminal-log-line"
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.2 }}
            >
              <span className="log-timestamp">
                {new Date().toISOString().substring(11, 23)}
              </span>
              <span className="log-text">{log}</span>
            </motion.div>
          ))}
          {logs.length < STREAM_LOGS.length && (
            <motion.div 
              className="terminal-cursor"
              animate={{ opacity: [1, 0] }}
              transition={{ duration: 0.8, repeat: Infinity }}
            >
              █
            </motion.div>
          )}
        </div>
      </div>
    </div>
  );
};
