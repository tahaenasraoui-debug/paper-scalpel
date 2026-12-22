import katex from "katex";
import "katex/dist/katex.min.css";

/** HTML for a LaTeX expression. Aligned lines come without their environment, which KaTeX needs. */
export function latexHtml(latex: string, displayMode = true): string {
  let expr = latex.trim().replace(/^\$+|\$+$/g, "");
  if (displayMode && /\\\\|(?<!\\)&/.test(expr) && !expr.includes("\\begin{")) {
    expr = `\\begin{aligned}${expr}\\end{aligned}`;
  }
  return katex.renderToString(expr, { displayMode, throwOnError: false, strict: false, errorColor: "currentColor" });
}
