import React from "react";

interface JananetraLogoProps {
  size?: number;
  lightText?: boolean;
  showTagline?: boolean;
  className?: string;
}

/**
 * Jananetra AI Brand Mark:
 * Combines a scientific precision eye contour, subtle water wave arc,
 * and an integrated stylized shrimp/prawn silhouette in the iris/pupil.
 */
export const JananetraLogo: React.FC<JananetraLogoProps> = ({
  size = 38,
  lightText = false,
  showTagline = false,
  className = "",
}) => {
  return (
    <div className={`inline-flex items-center gap-3 select-none ${className}`}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 64 64"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0"
      >
        <defs>
          <linearGradient id="jn-eye-grad" x1="8" y1="12" x2="56" y2="52" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#0F4C81" />
            <stop offset="55%" stopColor="#0D9488" />
            <stop offset="100%" stopColor="#2DD4BF" />
          </linearGradient>
          <linearGradient id="jn-shrimp-grad" x1="22" y1="20" x2="44" y2="44" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#5EEAD4" />
            <stop offset="100%" stopColor="#0D9488" />
          </linearGradient>
        </defs>

        {/* Outer scientific optical lens ring */}
        <circle cx="32" cy="32" r="29" stroke="url(#jn-eye-grad)" strokeWidth="2" strokeOpacity="0.35" />

        {/* Eye aperture */}
        <path
          d="M8 32C14.5 20.5 23 16 32 16C41 16 49.5 20.5 56 32C49.5 43.5 41 48 32 48C23 48 14.5 43.5 8 32Z"
          fill="#07182C"
          stroke="url(#jn-eye-grad)"
          strokeWidth="2.5"
        />

        {/* Subtle water wave horizon inside eye */}
        <path
          d="M14 35.5C19 32.5 24 37.5 31 35C38 32.5 44 37 50 34.5"
          stroke="#2DD4BF"
          strokeWidth="1.6"
          strokeLinecap="round"
          strokeOpacity="0.65"
        />

        {/* Iris ring */}
        <circle cx="32" cy="32" r="11" stroke="#14B8A6" strokeWidth="1.5" strokeDasharray="3 2.5" />

        {/* Stylized shrimp / prawn curve integrated into pupil */}
        <path
          d="M36.5 24.5C32.5 22.8 27.2 24.6 25.5 28.8C24.2 32.1 25.8 36 29.2 37.5C31.4 38.5 34.2 38 35.8 36.2"
          stroke="url(#jn-shrimp-grad)"
          strokeWidth="2.8"
          strokeLinecap="round"
        />
        {/* Rostrum & antennae */}
        <path
          d="M36.5 24.5L40.5 22.8M36 25.5C38.8 26.2 40.5 28 41.2 30.2"
          stroke="#99F6E4"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
        {/* Eye spot */}
        <circle cx="35.3" cy="25.2" r="1.3" fill="#F0FDFA" />
        {/* Tail fan */}
        <path
          d="M35.8 36.2L39.2 38.2M35.8 36.2L38.2 40"
          stroke="#5EEAD4"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
      </svg>

      <div className="flex flex-col">
        <span
          className={`font-display text-lg font-bold tracking-tight leading-none ${
            lightText ? "text-white" : "text-navy-900 dark:text-white"
          }`}
        >
          Jananetra <span className="text-aqua-400">AI</span>
        </span>
        {showTagline && (
          <span
            className={`text-[11px] font-medium tracking-wide mt-1 ${
              lightText ? "text-slate-300" : "text-slate-500 dark:text-slate-400"
            }`}
          >
            Precision Vision for Smarter Aquaculture
          </span>
        )}
      </div>
    </div>
  );
};
