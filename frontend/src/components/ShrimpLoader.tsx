import React from "react";

export type ShrimpLoaderMode = "fullscreen" | "overlay" | "inline";
export type ShrimpLoaderSize = "sm" | "md" | "lg";

interface ShrimpLoaderProps {
  mode?: ShrimpLoaderMode;
  size?: ShrimpLoaderSize;
  message?: string;
  subMessage?: string;
  progress?: number | null;
  className?: string;
}

const SIZE_MAP: Record<ShrimpLoaderSize, { box: number; shrimp: number }> = {
  sm: { box: 112, shrimp: 64 },
  md: { box: 168, shrimp: 98 },
  lg: { box: 224, shrimp: 132 },
};

/**
 * Signature Rotating Prawn Loading Animation for Jananetra AI.
 * Displays a detailed, translucent anatomical prawn/shrimp vector rotating smoothly
 * through 360 degrees around its geometric center, surrounded by a thin orbital ring
 * and subtle aquaculture water ripples.
 */
export const ShrimpLoader: React.FC<ShrimpLoaderProps> = ({
  mode = "inline",
  size = "md",
  message = "Analyzing shrimp images...",
  subMessage,
  progress = null,
  className = "",
}) => {
  const dims = SIZE_MAP[size];
  const hasRealProgress = typeof progress === "number" && Number.isFinite(progress) && progress >= 0 && progress <= 100;

  const core = (
    <div
      role="status"
      aria-live="polite"
      aria-label={message}
      className={`flex flex-col items-center justify-center text-center select-none ${className}`}
    >
      <div
        className="relative flex items-center justify-center"
        style={{ width: dims.box, height: dims.box }}
      >
        {/* Subtle water ripple rings */}
        <span
          aria-hidden="true"
          className="animate-water-ripple absolute inset-3 rounded-full border border-aqua-400/40"
        />
        <span
          aria-hidden="true"
          className="animate-water-ripple-delayed absolute inset-3 rounded-full border border-ocean-400/30"
        />

        {/* Thin counter-rotating orbital precision ring */}
        <svg
          aria-hidden="true"
          viewBox="0 0 160 160"
          className="animate-orbital-ring absolute inset-0 w-full h-full"
        >
          <defs>
            <linearGradient id="jn-orbit-grad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#2DD4BF" stopOpacity="0.95" />
              <stop offset="50%" stopColor="#0F4C81" stopOpacity="0.35" />
              <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.9" />
            </linearGradient>
          </defs>
          <circle
            cx="80"
            cy="80"
            r="72"
            fill="none"
            stroke="url(#jn-orbit-grad)"
            strokeWidth="1.75"
            strokeDasharray="110 22 18 22"
            strokeLinecap="round"
          />
          <circle cx="80" cy="8" r="2.8" fill="#2DD4BF" />
          <circle cx="80" cy="152" r="2.2" fill="#38BDF8" />
        </svg>

        {/* Ambient radial aqua glow */}
        <div
          aria-hidden="true"
          className="absolute inset-6 rounded-full bg-gradient-to-tr from-ocean-500/15 via-aqua-400/15 to-cyan-300/10 blur-md"
        />

        {/* Centered 360-degree rotating detailed prawn/shrimp illustration */}
        <div
          className="animate-shrimp-rotate relative z-10 flex items-center justify-center"
          style={{
            width: dims.shrimp,
            height: dims.shrimp,
            filter: "drop-shadow(0 0 12px rgba(20, 184, 166, 0.42))",
          }}
        >
          <svg
            viewBox="0 0 128 128"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            className="w-full h-full"
            aria-hidden="true"
          >
            <defs>
              <linearGradient id="prawn-body" x1="28" y1="24" x2="96" y2="104" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stopColor="#99F6E4" />
                <stop offset="45%" stopColor="#14B8A6" />
                <stop offset="100%" stopColor="#0F4C81" />
              </linearGradient>
              <linearGradient id="prawn-shell" x1="36" y1="36" x2="92" y2="92" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stopColor="#E0F2FE" stopOpacity="0.92" />
                <stop offset="100%" stopColor="#2DD4BF" stopOpacity="0.72" />
              </linearGradient>
            </defs>

            {/* Long delicate antennae sweeping smoothly */}
            <path
              d="M72 28C88 18 104 20 116 28"
              stroke="#5EEAD4"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeOpacity="0.85"
            />
            <path
              d="M70 31C89 26 105 31 114 42"
              stroke="#38BDF8"
              strokeWidth="1.3"
              strokeLinecap="round"
              strokeOpacity="0.7"
            />

            {/* Sharp rostrum */}
            <path
              d="M66 30L86 24L72 35Z"
              fill="url(#prawn-shell)"
              stroke="#CCFBF1"
              strokeWidth="1"
              strokeLinejoin="round"
            />

            {/* Cephalothorax (carapace) */}
            <path
              d="M52 33C60 28 70 30 74 37C77 43 74 52 67 55C59 58 50 53 47 45C45 39 47 36 52 33Z"
              fill="url(#prawn-body)"
              stroke="#CCFBF1"
              strokeWidth="1.4"
            />

            {/* Segmented curved abdomen (6 anatomical segments) */}
            <path
              d="M48 45C37 49 30 57 29 66C36 66 44 63 50 56Z"
              fill="url(#prawn-body)"
              stroke="#99F6E4"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            <path
              d="M29 66C28 76 32 85 39 91C45 87 48 79 47 70C41 68 35 67 29 66Z"
              fill="url(#prawn-body)"
              stroke="#99F6E4"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            <path
              d="M39 91C47 97 57 99 66 96C66 89 61 83 53 81C48 84 43 88 39 91Z"
              fill="url(#prawn-body)"
              stroke="#99F6E4"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />
            <path
              d="M66 96C74 94 81 89 85 83C80 79 73 79 66 82C65 87 65 92 66 96Z"
              fill="url(#prawn-shell)"
              stroke="#99F6E4"
              strokeWidth="1.2"
              strokeLinejoin="round"
            />

            {/* Tail fan (uropods & telson) */}
            <path
              d="M84 83L99 77L95 87L84 83Z"
              fill="#2DD4BF"
              fillOpacity="0.85"
              stroke="#CCFBF1"
              strokeWidth="1.1"
              strokeLinejoin="round"
            />
            <path
              d="M84 84L98 92L91 98L84 84Z"
              fill="#0D9488"
              fillOpacity="0.9"
              stroke="#99F6E4"
              strokeWidth="1.1"
              strokeLinejoin="round"
            />

            {/* Walking legs (pereiopods) & swimmerets (pleopods) */}
            <path
              d="M65 54L73 63M60 55L66 65M54 54L59 64M41 77L48 75M47 86L54 82M56 93L61 88"
              stroke="#5EEAD4"
              strokeWidth="1.5"
              strokeLinecap="round"
            />

            {/* Compound eye on stalk */}
            <circle cx="71" cy="33" r="3.4" fill="#07182C" stroke="#E0F2FE" strokeWidth="1.2" />
            <circle cx="72" cy="32.2" r="1.1" fill="#FFFFFF" />

            {/* Subtle internal translucent highlight */}
            <path
              d="M55 39C45 45 38 56 38 69C38 80 46 89 58 90"
              stroke="#F0FDFA"
              strokeWidth="1.2"
              strokeLinecap="round"
              strokeOpacity="0.45"
              strokeDasharray="4 3"
            />
          </svg>
        </div>
      </div>

      {/* Contextual loading message */}
      <p className="mt-4 text-sm font-semibold tracking-wide text-navy-900 dark:text-slate-100">
        {message}
      </p>
      {subMessage && (
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 max-w-xs">
          {subMessage}
        </p>
      )}
      {hasRealProgress && (
        <div className="mt-3 w-48">
          <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-navy-800 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-ocean-500 to-aqua-400 transition-all duration-300"
              style={{ width: `${Math.round(progress)}%` }}
            />
          </div>
          <span className="mt-1 block font-mono text-[11px] text-aqua-600 dark:text-aqua-300">
            {Math.round(progress)}%
          </span>
        </div>
      )}
    </div>
  );

  if (mode === "fullscreen") {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-50/95 dark:bg-navy-950/95 backdrop-blur-sm">
        {core}
      </div>
    );
  }

  if (mode === "overlay") {
    return (
      <div className="absolute inset-0 z-30 flex items-center justify-center rounded-xl bg-white/85 dark:bg-navy-950/85 backdrop-blur-sm">
        {core}
      </div>
    );
  }

  return <div className="flex items-center justify-center py-8">{core}</div>;
};
