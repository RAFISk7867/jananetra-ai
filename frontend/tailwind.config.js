/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#05101E",
          900: "#07182C",
          800: "#0B2440",
          700: "#103358",
          600: "#164675",
        },
        ocean: {
          600: "#0F4C81",
          500: "#1668A6",
          400: "#2889CC",
        },
        aqua: {
          600: "#0F766E",
          500: "#0D9488",
          400: "#14B8A6",
          300: "#5EEAD4",
          100: "#CCFBF1",
          50: "#F0FDFA",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        display: ["Plus Jakarta Sans", "Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
      boxShadow: {
        scientific: "0 1px 3px rgba(7, 24, 44, 0.06), 0 8px 24px -6px rgba(15, 76, 129, 0.08)",
        elevated: "0 12px 36px -10px rgba(7, 24, 44, 0.16)",
      },
    },
  },
  plugins: [],
};
