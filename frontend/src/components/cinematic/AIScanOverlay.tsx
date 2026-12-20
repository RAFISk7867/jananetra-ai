import React from "react";
import { motion } from "framer-motion";

interface AIScanOverlayProps {
  active: boolean;
  label?: string;
}

export const AIScanOverlay: React.FC<AIScanOverlayProps> = ({
  active,
  label = "Running neural inference...",
}) => {
  if (!active) return null;

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="pointer-events-none absolute inset-0 z-20 overflow-hidden rounded-xl border border-aqua-400/60 bg-navy-950/35 backdrop-blur-[1px]"
    >
      {/* Subtle scientific grid */}
      <div className="scientific-grid-bg absolute inset-0 opacity-25" />

      {/* Sweeping CV scan line */}
      <motion.div
        initial={{ y: "-10%" }}
        animate={{ y: ["-10%", "110%"] }}
        transition={{ duration: 1.8, repeat: Infinity, ease: "easeInOut" }}
        className="absolute inset-x-0 h-16 bg-gradient-to-b from-transparent via-aqua-400/35 to-transparent border-b border-aqua-300"
      />

      {/* Corner reticles */}
      <span className="absolute top-2.5 left-2.5 w-5 h-5 border-t-2 border-l-2 border-aqua-300 rounded-tl-sm" />
      <span className="absolute top-2.5 right-2.5 w-5 h-5 border-t-2 border-r-2 border-aqua-300 rounded-tr-sm" />
      <span className="absolute bottom-2.5 left-2.5 w-5 h-5 border-b-2 border-l-2 border-aqua-300 rounded-bl-sm" />
      <span className="absolute bottom-2.5 right-2.5 w-5 h-5 border-b-2 border-r-2 border-aqua-300 rounded-br-sm" />

      {/* Truthful status badge (no fabricated percentages) */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full border border-aqua-400/40 bg-navy-950/85 px-3.5 py-1 text-[11px] font-mono text-aqua-300 shadow-lg">
        {label}
      </div>
    </motion.div>
  );
};
