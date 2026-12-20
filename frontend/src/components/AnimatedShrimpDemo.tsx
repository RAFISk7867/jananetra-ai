import React, { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import { Eye, Play, RotateCcw, ScanLine } from "lucide-react";

interface SampleBox {
  id: number;
  x: number; // %
  y: number; // %
  w: number; // %
  h: number; // %
  label: string;
}

const SAMPLE_SCENES = [
  {
    id: "vannamei-tray",
    title: "Litopenaeus vannamei Aquaculture Tray Sample",
    image: "/images/shrimp/shrimp-vannamei-1.jpg",
    boxes: [
      { id: 1, x: 16, y: 26, w: 18, h: 15, label: "PL#1 • Sample" },
      { id: 2, x: 42, y: 24, w: 16, h: 17, label: "PL#2 • Sample" },
      { id: 3, x: 64, y: 19, w: 17, h: 14, label: "PL#3 • Sample" },
      { id: 4, x: 24, y: 49, w: 20, h: 16, label: "PL#4 • Sample" },
      { id: 5, x: 48, y: 47, w: 17, h: 19, label: "PL#5 • Sample" },
      { id: 6, x: 68, y: 42, w: 15, h: 18, label: "PL#6 • Sample" },
      { id: 7, x: 35, y: 66, w: 19, h: 14, label: "PL#7 • Sample" },
      { id: 8, x: 58, y: 67, w: 16, h: 15, label: "PL#8 • Sample" },
    ] as SampleBox[],
  },
  {
    id: "palaemon-clear",
    title: "Translucent Palaemon elegans Camouflage Sample",
    image: "/images/shrimp/shrimp-palaemon-elegans-6.jpg",
    boxes: [
      { id: 1, x: 18, y: 31, w: 61, h: 27, label: "Shrimp #1 • Sample" },
    ] as SampleBox[],
  },
];

const STEP_DESCRIPTIONS = [
  "Step 1: Original aquaculture shrimp image acquired",
  "Step 2: Scanning frame with small-object spatial attention",
  "Step 3: Localizing shrimp bounding boxes",
  "Step 4: Assigning region labels and filtering overlaps",
  "Step 5: Final sample demonstration count revealed",
];

interface AnimatedShrimpDemoProps {
  compact?: boolean;
}

/**
 * 5-step scripted sample demonstration of the Jananetra AI detection workflow.
 * Explicitly badged as a Sample Demonstration (never represented as live model inference).
 */
export const AnimatedShrimpDemo: React.FC<AnimatedShrimpDemoProps> = ({ compact = false }) => {
  const shouldReduceMotion = useReducedMotion();
  const [sceneIdx, setSceneIdx] = useState(0);
  const [step, setStep] = useState<number>(shouldReduceMotion ? 5 : 1);
  const [playing, setPlaying] = useState(!shouldReduceMotion);

  const scene = SAMPLE_SCENES[sceneIdx];

  useEffect(() => {
    if (!playing || shouldReduceMotion) return;
    const timer = window.setInterval(() => {
      setStep((prev) => (prev >= 5 ? 1 : prev + 1));
    }, 1750);
    return () => window.clearInterval(timer);
  }, [playing, shouldReduceMotion]);

  const showScan = step === 2;
  const showBoxes = step >= 3;
  const showLabels = step >= 4;
  const showCount = step >= 5;

  return (
    <div className="rounded-2xl border border-slate-200/90 dark:border-navy-700 bg-white dark:bg-navy-900 shadow-scientific overflow-hidden">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-100 dark:border-navy-800 bg-slate-50/70 dark:bg-navy-950/60">
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 border border-amber-500/30 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800 dark:text-amber-300">
            <Eye className="w-3.5 h-3.5" />
            Sample Demonstration (Not Live Inference)
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {SAMPLE_SCENES.map((s, idx) => (
            <button
              key={s.id}
              type="button"
              onClick={() => {
                setSceneIdx(idx);
                setStep(1);
                setPlaying(true);
              }}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                sceneIdx === idx
                  ? "bg-navy-900 text-white dark:bg-aqua-500 dark:text-navy-950"
                  : "text-slate-600 hover:bg-slate-200/60 dark:text-slate-300 dark:hover:bg-navy-800"
              }`}
            >
              Sample {idx + 1}
            </button>
          ))}
        </div>
      </div>

      {/* Visual viewport */}
      <div className={`relative w-full ${compact ? "aspect-[16/10]" : "aspect-[16/10]"} bg-navy-950 overflow-hidden`}>
        <img
          src={scene.image}
          alt={scene.title}
          className="w-full h-full object-cover"
          loading="lazy"
        />

        {/* Step 2: Scanning beam */}
        {showScan && !shouldReduceMotion && (
          <motion.div
            initial={{ top: "0%" }}
            animate={{ top: ["0%", "96%", "0%"] }}
            transition={{ duration: 1.6, ease: "easeInOut" }}
            className="absolute left-0 right-0 h-1 bg-gradient-to-r from-transparent via-aqua-300 to-transparent shadow-[0_0_24px_6px_rgba(45,212,191,0.55)] z-20"
          />
        )}

        {/* Steps 3-5: Bounding boxes & labels */}
        {showBoxes &&
          scene.boxes.map((box, idx) => (
            <motion.div
              key={`${scene.id}-${box.id}`}
              initial={shouldReduceMotion ? false : { opacity: 0, scale: 0.92 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.28, delay: idx * 0.05 }}
              style={{
                left: `${box.x}%`,
                top: `${box.y}%`,
                width: `${box.w}%`,
                height: `${box.h}%`,
              }}
              className="absolute border-2 border-aqua-300 rounded-sm bg-aqua-400/10 shadow-[0_0_0_1px_rgba(7,24,44,0.65)] z-10"
            >
              {showLabels && (
                <motion.span
                  initial={shouldReduceMotion ? false : { opacity: 0, y: 2 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="absolute -top-5 left-0 whitespace-nowrap rounded bg-navy-950/90 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-aqua-300 border border-aqua-400/40"
                >
                  {box.label}
                </motion.span>
              )}
            </motion.div>
          ))}

        {/* Step 5: Count overlay */}
        {showCount && (
          <motion.div
            initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            className="absolute bottom-3 right-3 z-20 rounded-xl bg-navy-950/92 border border-aqua-400/40 px-4 py-2.5 text-white shadow-lg backdrop-blur-sm"
          >
            <div className="text-[10px] uppercase tracking-wider text-aqua-300 font-semibold">
              Sample Preview Count
            </div>
            <div className="font-mono text-2xl font-bold leading-tight">
              {scene.boxes.length}{" "}
              <span className="text-xs font-sans font-normal text-slate-300">annotated regions</span>
            </div>
          </motion.div>
        )}
      </div>

      {/* Step progress & controls */}
      <div className="px-4 py-3 border-t border-slate-100 dark:border-navy-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-200">
          <ScanLine className="w-4 h-4 text-aqua-500 shrink-0" />
          <span>{STEP_DESCRIPTIONS[step - 1]}</span>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1">
            {[1, 2, 3, 4, 5].map((s) => (
              <button
                key={s}
                type="button"
                aria-label={`Jump to demonstration step ${s}`}
                onClick={() => {
                  setPlaying(false);
                  setStep(s);
                }}
                className={`h-2 rounded-full transition-all ${
                  step === s
                    ? "w-6 bg-aqua-500"
                    : step > s
                    ? "w-2 bg-ocean-400"
                    : "w-2 bg-slate-300 dark:bg-navy-700"
                }`}
              />
            ))}
          </div>

          <button
            type="button"
            onClick={() => {
              if (playing) {
                setPlaying(false);
              } else {
                setStep(1);
                setPlaying(true);
              }
            }}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-navy-700 px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-800 transition"
          >
            {playing ? <RotateCcw className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {playing ? "Restart" : "Replay"}
          </button>
        </div>
      </div>
    </div>
  );
};
