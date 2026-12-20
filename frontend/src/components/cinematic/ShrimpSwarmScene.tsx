import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";

interface ShrimpSpec {
  id: string;
  top: string;
  left: string;
  size: number;
  opacity: number;
  duration: number;
  delay: number;
  driftX: number;
  driftY: number;
  rotate: number;
  depth: number;
}

const SWARM: ShrimpSpec[] = [
  { id: "s1", top: "14%", left: "6%", size: 58, opacity: 0.20, duration: 15, delay: 0, driftX: 48, driftY: -18, rotate: 12, depth: 0.4 },
  { id: "s2", top: "70%", left: "10%", size: 42, opacity: 0.16, duration: 18, delay: 1.5, driftX: 38, driftY: -22, rotate: -10, depth: 0.7 },
  { id: "s3", top: "24%", left: "44%", size: 34, opacity: 0.13, duration: 20, delay: 2.2, driftX: -32, driftY: -16, rotate: 18, depth: 0.3 },
  { id: "s4", top: "82%", left: "38%", size: 52, opacity: 0.18, duration: 16, delay: 0.8, driftX: 52, driftY: -14, rotate: 6, depth: 0.9 },
  { id: "s5", top: "10%", left: "82%", size: 44, opacity: 0.15, duration: 19, delay: 3.1, driftX: -42, driftY: 20, rotate: -16, depth: 0.5 },
  { id: "s6", top: "64%", left: "86%", size: 64, opacity: 0.19, duration: 17, delay: 1.1, driftX: -46, driftY: -24, rotate: -8, depth: 1.0 },
];

const TranslucentLarvaSVG: React.FC<{ size: number }> = ({ size }) => (
  <svg
    width={size}
    height={size * 0.46}
    viewBox="0 0 120 55"
    fill="none"
    aria-hidden="true"
  >
    {/* Antennae */}
    <path
      d="M100 22 C110 14, 116 8, 119 4"
      stroke="rgba(165,243,252,0.55)"
      strokeWidth="1.2"
      strokeLinecap="round"
    />
    <path
      d="M98 25 C109 22, 115 24, 119 28"
      stroke="rgba(165,243,252,0.4)"
      strokeWidth="1.1"
      strokeLinecap="round"
    />
    {/* Tail fan */}
    <path
      d="M16 30 C9 25, 4 21, 1 20 M16 30 C8 32, 3 34, 1 36"
      stroke="rgba(94,234,212,0.55)"
      strokeWidth="1.6"
      strokeLinecap="round"
    />
    {/* Translucent segmented body */}
    <path
      d="M15 30 C28 16, 62 12, 95 21 C100 23, 100 28, 94 31 C68 38, 34 38, 15 30 Z"
      fill="url(#larvaGrad)"
      stroke="rgba(103,232,249,0.5)"
      strokeWidth="1.2"
    />
    {/* Segment arcs */}
    <path d="M40 19 C43 26, 43 31, 40 35" stroke="rgba(165,243,252,0.28)" strokeWidth="1" />
    <path d="M54 17 C57 25, 57 30, 54 35" stroke="rgba(165,243,252,0.28)" strokeWidth="1" />
    <path d="M68 18 C71 25, 71 29, 68 34" stroke="rgba(165,243,252,0.28)" strokeWidth="1" />
    {/* Dark eye */}
    <circle cx="92" cy="24" r="2.6" fill="rgba(15,23,42,0.85)" stroke="rgba(165,243,252,0.75)" strokeWidth="0.9" />
    <defs>
      <linearGradient id="larvaGrad" x1="15" y1="20" x2="98" y2="32" gradientUnits="userSpaceOnUse">
        <stop stopColor="rgba(45,212,191,0.08)" />
        <stop offset="0.55" stopColor="rgba(103,232,249,0.26)" />
        <stop offset="1" stopColor="rgba(224,242,254,0.42)" />
      </linearGradient>
    </defs>
  </svg>
);

export const ShrimpSwarmScene: React.FC = () => {
  const [parallax, setParallax] = useState({ x: 0, y: 0 });

  useEffect(() => {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;

    const handleMove = (e: MouseEvent) => {
      const nx = (e.clientX / window.innerWidth - 0.5) * 2;
      const ny = (e.clientY / window.innerHeight - 0.5) * 2;
      setParallax({ x: nx, y: ny });
    };
    window.addEventListener("mousemove", handleMove, { passive: true });
    return () => window.removeEventListener("mousemove", handleMove);
  }, []);

  return (
    <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden">
      {/* Subtle volumetric light rays */}
      <div className="volumetric-ray left-[8%] -top-20" />
      <div className="volumetric-ray volumetric-ray-delayed left-[52%] -top-24" />
      {/* Gentle scientific grid overlay */}
      <div className="scientific-grid-bg absolute inset-0 opacity-[0.07]" />

      {/* Multi-depth translucent swimming shrimp silhouettes */}
      {SWARM.map((s) => (
        <motion.div
          key={s.id}
          style={{
            top: s.top,
            left: s.left,
            opacity: s.opacity,
            transform: `translate3d(${parallax.x * 16 * s.depth}px, ${parallax.y * 12 * s.depth}px, 0)`,
          }}
          className="absolute will-change-transform transition-transform duration-300 ease-out"
        >
          <motion.div
            animate={{
              x: [0, s.driftX, 0],
              y: [0, s.driftY, 0],
              rotate: [s.rotate - 4, s.rotate + 5, s.rotate - 4],
            }}
            transition={{
              duration: s.duration,
              delay: s.delay,
              repeat: Infinity,
              ease: "easeInOut",
            }}
          >
            <TranslucentLarvaSVG size={s.size} />
          </motion.div>
        </motion.div>
      ))}
    </div>
  );
};
