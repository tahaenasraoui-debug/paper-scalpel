const token = (name) => `rgb(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Schibsted Grotesk Variable"', "ui-sans-serif", "system-ui", "sans-serif"],
        serif: ['"STIX Two Text Variable"', "Georgia", "serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
      },
      colors: {
        canvas: token("desk"),
        surface: token("surface"),
        "surface-2": token("surface-2"),
        border: token("border"),
        ink: token("text"),
        muted: token("muted"),
        primary: token("pencil"),
        "on-primary": token("on-pencil"),
        accent: token("pencil"),
        warn: token("check"),
        danger: token("missing"),
      },
    },
  },
  plugins: [],
};
