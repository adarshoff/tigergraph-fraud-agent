/** Sentinel theme: dark charcoal surfaces, one orange accent, quiet borders. */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink:    { 900: "#0B0C0E", 800: "#0F1114", 700: "#14171B", 600: "#191D22", 500: "#20252B" },
        line:   { DEFAULT: "#262B32", soft: "#1D2228" },
        accent: { DEFAULT: "#F26A21", soft: "#FF8A4C", dim: "#7A3410" },
        fg:     { DEFAULT: "#E8EAED", muted: "#98A0AA", faint: "#6B737D" },
        verdict:{ fraud: "#FF5A5A", legit: "#37D399", uncertain: "#FFB020" },
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      boxShadow: { panel: "0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px rgba(0,0,0,0.35)" },
      keyframes: {
        pulseRing: { "0%,100%": { opacity: "0.35" }, "50%": { opacity: "1" } },
        slideUp: { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
      },
      animation: { pulseRing: "pulseRing 2s ease-in-out infinite", slideUp: "slideUp .25s ease-out both" },
    },
  },
  plugins: [],
}
