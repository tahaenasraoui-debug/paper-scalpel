"""
paper_scalpel/video/director.py
Generates structured, citation-grounded VideoStoryboard IRs from ParsedPaper
using the user's BYO LLM API or deterministic clean heuristic/demo builders.
"""

from __future__ import annotations

import re

from paper_scalpel.analyzer import PaperAnalyzer
from paper_scalpel.llm_engine import HybridLLMEngine
from paper_scalpel.models import ParsedPaper
from paper_scalpel.video.narrator import sanitize_for_tts, trim_to_sentence_budget
from paper_scalpel.video.schema import (
    BeatType,
    ChartDatum,
    ConceptSplitSpec,
    CurveSeries,
    EquationStep,
    FlowEdge,
    FlowNode,
    MatrixGridSpec,
    ScalingCurveSpec,
    SceneVisualSpec,
    SplitSide,
    StoryboardScene,
    StylePreset,
    VideoStoryboard,
    VisualBeat,
    VisualKind,
)

_STORYBOARD_SYSTEM_PROMPT = """You are a 3Blue1Brown / arXivisual video director turning an academic paper into a crisp, deeply visual, dynamic animated explainer.

STRICT RULES:
1. GROUNDING ONLY: Every equation, architecture stage, number, and citation MUST come strictly from the provided paper context. NEVER invent or guess benchmark numbers. If no quantitative comparison table is provided, use "matrix_grid" or "scaling_curve" instead of "benchmark_bars".
2. SPOKEN VOICEOVER QUALITY:
   - Write conversational, plain-English narration as if teaching at a whiteboard.
   - Break each scene into 2 or 3 short `beats` (15-28 words per beat; ~45-70 words per scene total).
   - FORBIDDEN in `narration` and `beats[].narration`: backslashes, LaTeX commands, curly braces, dollar signs, markdown `#`/`**`, bracket keys like `[sec:1]`, URLs, emails, author blocks, or meta-narration like "this animation shows" / "let's dissect" / "at the heart of".
   - Pronounce math naturally ("order N squared", "square root of d k").
3. VISUAL-FIRST CHOREOGRAPHY (NO STATIC TEXT-WALL SLIDES):
   - Vary `visual.visual_kind` across the 5 scenes:
     1) Scene 1 (`hook`): `visual_kind="concept_split"` — contrast the bottleneck (`concept_split.left`) vs paper breakthrough (`concept_split.right`).
     2) Scene 2 (`architecture`): `visual_kind="dataflow_packets"` — 3 to 4 crisp stages (`flow_nodes`, `flow_edges`) with 2-4 word labels.
     3) Scene 3 (`equation`): `visual_kind="equation_walkthrough"` — 1 clean LaTeX expression in `equations` (no `$$` wrappers, no `\\label`) + 2 to 3 `equation_steps` (`symbol`, `meaning`).
     4) Scene 4 (`benchmark` or `ablation`): `visual_kind="benchmark_bars"` ONLY when real numbers exist in EXTRACTED TABLES; otherwise `visual_kind="matrix_grid"` (for tensor/attention/KV-cache/quantization/tiling papers) or `visual_kind="scaling_curve"`.
     5) Scene 5 (`verdict`): `visual_kind="key_takeaways"` — 2 to 3 concise takeaway bullets (max 10 words each) + 1 short `callout`.
   - Keep on-screen text scannable (2-6 words per label).
4. OUTPUT STRICT JSON ONLY matching this schema:
{
  "paper_title": "...",
  "arxiv_id": null,
  "style_preset": "arxiv_obsidian",
  "target_duration_sec": 120,
  "scenes": [
    {
      "scene_id": "scene_1",
      "beat_type": "hook" | "architecture" | "equation" | "benchmark" | "ablation" | "verdict",
      "title": "Short 4-6 word title",
      "subtitle": "Short 5-9 word framing subtitle",
      "beats": [
        {"narration": "15-28 words of crisp spoken English.", "visual_cue": "reveal left bottleneck", "focus": "left"},
        {"narration": "15-28 words advancing to the solution.", "visual_cue": "animate transform right", "focus": "right"}
      ],
      "narration": "Combined spoken script of all beats.",
      "duration_sec": 16.0,
      "citations": ["Sec. 1"],
      "visual": {
        "visual_kind": "concept_split" | "dataflow_packets" | "equation_walkthrough" | "matrix_grid" | "scaling_curve" | "benchmark_bars" | "key_takeaways",
        "concept_split": {"left": {"heading": "...", "badge": "Bottleneck", "items": ["...", "..."]}, "right": {"heading": "...", "badge": "Proposed", "items": ["...", "..."]}, "transform_label": "..."},
        "flow_nodes": [{"id": "n1", "label": "Input", "sublabel": "Token stream"}],
        "flow_edges": [{"src": "n1", "dst": "n2", "label": "project"}],
        "equations": ["y = f_{\\theta}(x)"],
        "equation_steps": [{"symbol": "f_\\theta", "meaning": "Learned transformation"}],
        "matrix_grid": {"title": "...", "rows": 4, "cols": 6, "row_label": "Tokens", "col_label": "Channels", "mode": "quantize", "before_caption": "...", "after_caption": "..."},
        "scaling_curve": {"title": "...", "x_label": "Context Length", "y_label": "Memory Cost", "series": [{"label": "Standard", "kind": "quadratic", "highlight": false}, {"label": "Proposed", "kind": "linear", "highlight": true}]},
        "chart_title": "",
        "chart_items": [],
        "bullet_points": [],
        "callout": ""
      }
    }
  ]
}
"""

_ALLOWED_BEATS: tuple[BeatType, ...] = (
    "hook",
    "architecture",
    "equation",
    "benchmark",
    "ablation",
    "verdict",
)
_ALLOWED_KINDS: tuple[VisualKind, ...] = (
    "auto",
    "concept_split",
    "dataflow_packets",
    "equation_walkthrough",
    "matrix_grid",
    "scaling_curve",
    "benchmark_bars",
    "key_takeaways",
)


def _shorten_words(text: str, max_words: int = 8, max_chars: int = 72) -> str:
    """Shortens prose strictly on word boundaries — never truncating mid-word."""
    clean = sanitize_for_tts(text)
    if not clean:
        return ""
    words = clean.split()
    out: list[str] = []
    for w in words:
        cand = " ".join([*out, w])
        if out and (len(out) >= max_words or len(cand) > max_chars):
            break
        out.append(w)
    res = " ".join(out).rstrip(".,;:- ")
    return res


def _split_clean_sentences(text: str, min_words: int = 5) -> list[str]:
    without_headings = re.sub(r"(?m)^\s*#{1,6}\s.*$", "", text or "")
    clean = sanitize_for_tts(without_headings)
    if not clean:
        return []
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.split()) >= min_words]
    return parts


def _split_narration_into_beats(narration: str, target_beats: int = 2) -> list[VisualBeat]:
    clean = sanitize_for_tts(narration)
    if not clean:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if len(sents) <= 1:
        words = clean.split()
        if len(words) > 26:
            mid = len(words) // 2
            # Search near middle for comma pause if available
            split_idx = mid
            for offset in range(0, min(6, mid - 2)):
                for cand in (mid + offset, mid - offset):
                    if 4 <= cand < len(words) - 4 and words[cand - 1].endswith((",", ";")):
                        split_idx = cand
                        break
                if split_idx != mid:
                    break
            p1 = " ".join(words[:split_idx]).strip()
            p2 = " ".join(words[split_idx:]).strip()
            return [
                VisualBeat(narration=p1, visual_cue="introduce core visual", focus="stage"),
                VisualBeat(narration=p2, visual_cue="highlight key mechanism", focus="highlight"),
            ]
        return [VisualBeat(narration=clean, visual_cue="animate scene focus", focus="stage")]

    groups: list[list[str]] = [[] for _ in range(min(3, max(2, target_beats), len(sents)))]
    for i, s in enumerate(sents):
        bucket = min(len(groups) - 1, (i * len(groups)) // len(sents))
        groups[bucket].append(s)

    beats: list[VisualBeat] = []
    cues = ("introduce visual state", "animate key transformation", "highlight result takeaway")
    for idx, grp in enumerate(groups):
        txt = " ".join(grp).strip()
        if txt:
            beats.append(VisualBeat(narration=txt, visual_cue=cues[idx % len(cues)], focus=f"beat_{idx + 1}"))
    return beats


def _extract_equation_steps(latex_expr: str, paper_text: str) -> list[EquationStep]:
    """Derives short readable symbol breakdowns from clean paper prose + LaTeX tokens."""
    steps: list[EquationStep] = []
    seen_sym: set[str] = set()

    # Look for inline definitions: "where x denotes/is the normalized..."
    where_matches = re.finditer(
        r"\bwhere\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_]{0,8})\s+(?:is|denotes|represents|tracks|scales)\s+([^.,;]{6,68})",
        sanitize_for_tts(paper_text),
        flags=re.IGNORECASE,
    )
    for m in where_matches:
        sym = m.group(1).strip()
        meaning = _shorten_words(m.group(2), max_words=7, max_chars=52)
        if sym and meaning and sym not in seen_sym:
            seen_sym.add(sym)
            steps.append(EquationStep(symbol=sym, meaning=meaning))
            if len(steps) >= 3:
                return steps

    # Common ML/Math symbol heuristics matched against actual equation tokens
    catalog: list[tuple[str, str, str]] = [
        (r"\\mathbf\{H\}|\bH\b", "H", "Orthogonal rotation matrix"),
        (r"\\tilde\{x\}|\\tilde\{\\mathbf\{x\}\}", "x~", "Rotated normalized direction"),
        (r"\br\b", "r", "Scalar vector magnitude norm"),
        (r"\bQ\b|\\mathbf\{q\}", "Q", "Query representation"),
        (r"\bK\b|\\mathbf\{k\}", "K", "Key representation"),
        (r"\bV\b|\\mathbf\{v\}", "V", "Value payload vectors"),
        (r"\\sqrt\{d_k\}", "sqrt(d_k)", "Dimension scaling factor"),
        (r"\\phi", "phi", "Kernel feature map"),
        (r"\\mathcal\{C\}|\bc_i\b", "C", "Quantization codebook centroids"),
        (r"\bt_i\b", "t_i", "Decision threshold boundary"),
        (r"\bp\(x\)", "p(x)", "Empirical feature distribution"),
        (r"\\beta|\\boldsymbol\{\\beta\}", "beta", "Projection bias offset"),
        (r"\\theta", "theta", "Trainable model parameters"),
    ]
    for pat, sym, meaning in catalog:
        if sym not in seen_sym and re.search(pat, latex_expr):
            seen_sym.add(sym)
            steps.append(EquationStep(symbol=sym, meaning=meaning))
            if len(steps) >= 3:
                break

    if not steps:
        steps = [
            EquationStep(symbol="Input", meaning="Normalized state representation"),
            EquationStep(symbol="Operator", meaning="Core mathematical mapping"),
        ]
    return steps[:3]


def _derive_domain_matrix_spec(paper: ParsedPaper) -> MatrixGridSpec:
    blob = f"{paper.title} {paper.sections.get('Abstract', '')} {paper.sections.get('Methodology', '')}".lower()
    if any(k in blob for k in ("quantiz", "kv", "nvm", "bit", "codebook", "outlier")):
        return MatrixGridSpec(
            title="KV Cache Normalization & Quantization",
            rows=4,
            cols=6,
            row_label="Tokens",
            col_label="Channels",
            mode="quantize",
            before_caption="Outlier channels stretch fixed quantizer range",
            after_caption="Normalized dense cells fit fixed-bit on-chip NVM",
        )
    if any(k in blob for k in ("prune", "sparse", "evict", "compress", "drop")):
        return MatrixGridSpec(
            title="Token & State Compression Map",
            rows=4,
            cols=6,
            row_label="Heads",
            col_label="Tokens",
            mode="prune",
            before_caption="Dense cache holds redundant token states",
            after_caption="Low-saliency entries pruned cleanly",
        )
    if any(k in blob for k in ("tile", "sram", "flash", "block", "hbm", "memory")):
        return MatrixGridSpec(
            title="On-Chip Tiled Execution",
            rows=4,
            cols=6,
            row_label="Queries",
            col_label="Keys",
            mode="tile",
            before_caption="Large matrix stalls on slow memory bandwidth",
            after_caption="Fused SRAM tiles stay compute-bound",
        )
    return MatrixGridSpec(
        title="Token Interaction Matrix",
        rows=4,
        cols=6,
        row_label="Queries",
        col_label="Keys",
        mode="attention",
        before_caption="Unstructured dense interactions across sequence",
        after_caption="Focused high-weight routing structure",
    )


def _derive_methodology_flow(paper: ParsedPaper) -> tuple[list[FlowNode], list[FlowEdge]]:
    method = paper.sections.get("Methodology", "") or paper.sections.get("Introduction", "")
    # Extract clean markdown subheadings (### ...) if present as pipeline stages
    headings: list[str] = []
    for raw_line in method.splitlines():
        st = raw_line.strip()
        if st.startswith("#"):
            clean_h = _shorten_words(re.sub(r"^#+\s*", "", st), max_words=3, max_chars=24)
            if clean_h and len(clean_h) >= 4 and clean_h not in headings:
                headings.append(clean_h)
        if len(headings) >= 4:
            break

    blob = f"{paper.title} {method} {paper.sections.get('Abstract', '')}".lower()
    if len(headings) >= 3:
        nodes = [
            FlowNode(id=f"s{i+1}", label=h, sublabel=f"Stage {i+1}")
            for i, h in enumerate(headings[:4])
        ]
    elif any(k in blob for k in ("kv", "quantiz", "codebook", "nvm")):
        nodes = [
            FlowNode(id="s1", label="KV States", sublabel="De-biased vectors"),
            FlowNode(id="s2", label="Hadamard Rot", sublabel="Spread outliers"),
            FlowNode(id="s3", label="Codebook Quant", sublabel="Fixed-range cells"),
            FlowNode(id="s4", label="On-Chip NVM", sublabel="Zero metadata overhead"),
        ]
    elif any(k in blob for k in ("attention", "transformer", "routing", "kernel")):
        nodes = [
            FlowNode(id="s1", label="Token Embeds", sublabel="Q, K, V inputs"),
            FlowNode(id="s2", label="Feature Map", sublabel="Compact projection"),
            FlowNode(id="s3", label="Fusion Pass", sublabel="Sub-quadratic mix"),
            FlowNode(id="s4", label="Output Logits", sublabel="Next token"),
        ]
    else:
        sents = _split_clean_sentences(method, min_words=5)[:4]
        labels = [_shorten_words(s, max_words=3, max_chars=22) for s in sents]
        while len(labels) < 3:
            labels.append(["Input State", "Core Transform", "Target Output"][len(labels)])
        nodes = [FlowNode(id=f"s{i+1}", label=lbl, sublabel=f"Step {i+1}") for i, lbl in enumerate(labels[:4])]

    edges = [
        FlowEdge(src=nodes[i].id, dst=nodes[i + 1].id, label=["feed", "transform", "store", "emit"][i % 4])
        for i in range(len(nodes) - 1)
    ]
    return nodes, edges


def _sanitize_storyboard(sb: VideoStoryboard, mode: str | None = None) -> VideoStoryboard:
    """Ensures every narration & visual label across scenes is TTS-safe and beat-synced."""
    for sc in sb.scenes:
        sc.title = _shorten_words(sc.title, max_words=9, max_chars=84) or "Paper Concept"
        sc.subtitle = _shorten_words(sc.subtitle, max_words=14, max_chars=120)

        cleaned_beats: list[VisualBeat] = []
        for b in sc.beats:
            b_txt = sanitize_for_tts(b.narration)
            if b_txt:
                cleaned_beats.append(
                    VisualBeat(
                        narration=b_txt,
                        visual_cue=sanitize_for_tts(b.visual_cue)[:180],
                        focus=b.focus[:70],
                    )
                )

        if not cleaned_beats:
            cleaned_beats = _split_narration_into_beats(sc.narration, target_beats=2)

        sc.beats = cleaned_beats[:4]
        sc.narration = " ".join(b.narration for b in sc.beats).strip() or sanitize_for_tts(sc.title)
        est_dur = max(5.5, min(60.0, round(len(sc.narration.split()) / 2.35 + 1.0, 1)))
        sc.duration_sec = est_dur

        vis = sc.visual
        vis.bullet_points = [_shorten_words(bp, max_words=14, max_chars=110) for bp in vis.bullet_points if sanitize_for_tts(bp)][:4]
        vis.callout = _shorten_words(vis.callout, max_words=18, max_chars=160)
        vis.chart_title = _shorten_words(vis.chart_title, max_words=12, max_chars=90)
        vis.equations = [
            re.sub(r"\\label\{[^}]*\}", "", eq.strip().strip("$")).strip()
            for eq in vis.equations
            if eq and eq.strip().strip("$")
        ][:2]
        if vis.concept_split:
            vis.concept_split.left.heading = _shorten_words(vis.concept_split.left.heading, 6, 52) or "Baseline"
            vis.concept_split.left.badge = _shorten_words(vis.concept_split.left.badge, 3, 28)
            vis.concept_split.left.items = [_shorten_words(x, 8, 56) for x in vis.concept_split.left.items if sanitize_for_tts(x)][:3]
            vis.concept_split.right.heading = _shorten_words(vis.concept_split.right.heading, 6, 52) or "Proposed"
            vis.concept_split.right.badge = _shorten_words(vis.concept_split.right.badge, 3, 28)
            vis.concept_split.right.items = [_shorten_words(x, 8, 56) for x in vis.concept_split.right.items if sanitize_for_tts(x)][:3]
            vis.concept_split.transform_label = _shorten_words(vis.concept_split.transform_label, 4, 40)

    if mode in ("ai", "heuristic", "demo"):
        sb.generation_mode = mode  # type: ignore[assignment]
    return sb


def _coerce_storyboard_payload(
    raw_obj: dict,
    paper: ParsedPaper,
    style_preset: StylePreset,
    target_duration_sec: int,
) -> dict:
    """Hardens slightly messy LLM JSON before strict Pydantic validation."""
    raw_scenes = raw_obj.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ValueError("Storyboard JSON contains no valid 'scenes' list.")

    coerced_scenes: list[dict] = []
    for idx, sc in enumerate(raw_scenes[:8], start=1):
        if not isinstance(sc, dict):
            continue
        beat_type = str(sc.get("beat_type", "hook")).strip().lower()
        if beat_type not in _ALLOWED_BEATS:
            beat_type = _ALLOWED_BEATS[min(idx - 1, len(_ALLOWED_BEATS) - 1)]

        beats_raw = sc.get("beats") if isinstance(sc.get("beats"), list) else []
        beats_clean: list[dict] = []
        for b in beats_raw[:4]:
            if isinstance(b, dict) and str(b.get("narration", "")).strip():
                beats_clean.append(
                    {
                        "narration": str(b["narration"])[:580],
                        "visual_cue": str(b.get("visual_cue", ""))[:190],
                        "focus": str(b.get("focus", ""))[:75],
                    }
                )
            elif isinstance(b, str) and b.strip():
                beats_clean.append({"narration": b[:580], "visual_cue": "", "focus": ""})

        narr = str(sc.get("narration", "")).strip()
        if not narr and beats_clean:
            narr = " ".join(b["narration"] for b in beats_clean)
        if not narr:
            narr = str(sc.get("title", f"Scene {idx}"))

        vis_raw = sc.get("visual") if isinstance(sc.get("visual"), dict) else {}
        vk = str(vis_raw.get("visual_kind", "auto")).strip().lower()
        if vk not in _ALLOWED_KINDS:
            vk = "auto"

        eqs = vis_raw.get("equations", [])
        if isinstance(eqs, str):
            eqs = [eqs] if eqs.strip() else []
        elif not isinstance(eqs, list):
            eqs = []

        bullets = vis_raw.get("bullet_points", [])
        if isinstance(bullets, str):
            bullets = [bullets] if bullets.strip() else []
        elif not isinstance(bullets, list):
            bullets = []

        chart_items: list[dict] = []
        for ci in (vis_raw.get("chart_items") or [])[:6]:
            if not isinstance(ci, dict):
                continue
            raw_val = ci.get("value")
            if isinstance(raw_val, (int, float)):
                num_val = float(raw_val)
            else:
                m_num = re.search(r"-?\d+(?:\.\d+)?", str(raw_val or ""))
                if not m_num:
                    continue
                num_val = float(m_num.group(0))
            lbl = str(ci.get("label", "")).strip()[:44]
            if lbl:
                chart_items.append(
                    {
                        "label": lbl,
                        "value": num_val,
                        "unit": str(ci.get("unit", ""))[:14],
                        "highlight": bool(ci.get("highlight", False)),
                    }
                )

        coerced_vis = {
            **vis_raw,
            "visual_kind": vk,
            "equations": [str(e) for e in eqs if str(e).strip()][:2],
            "bullet_points": [str(b) for b in bullets if str(b).strip()][:4],
            "chart_title": str(vis_raw.get("chart_title", ""))[:95],
            "chart_items": chart_items,
            "callout": str(vis_raw.get("callout", ""))[:210],
        }

        coerced_scenes.append(
            {
                "scene_id": str(sc.get("scene_id") or f"scene_{idx}")[:38],
                "beat_type": beat_type,
                "title": (str(sc.get("title") or f"Part {idx}").strip())[:88],
                "subtitle": str(sc.get("subtitle", ""))[:135],
                "narration": narr[:1750],
                "beats": beats_clean,
                "duration_sec": max(4.0, min(85.0, float(sc.get("duration_sec") or 12.0))),
                "citations": [str(c) for c in (sc.get("citations") or []) if str(c).strip()][:5],
                "visual": coerced_vis,
            }
        )

    if not coerced_scenes:
        raise ValueError("No valid scene objects remained after storyboard coercion.")

    return {
        "paper_title": (str(raw_obj.get("paper_title") or paper.title))[:220],
        "arxiv_id": paper.arxiv_id,
        "style_preset": style_preset,
        "target_duration_sec": target_duration_sec,
        "generation_mode": "ai",
        "scenes": coerced_scenes,
    }


class StoryboardDirector:
    """Produces VideoStoryboard IRs from ParsedPaper via BYO LLM or deterministic rules."""

    @staticmethod
    def generate_storyboard(
        paper: ParsedPaper,
        engine: HybridLLMEngine,
        analysis_results: dict[str, str] | None = None,
        target_duration_sec: int = 120,
        style_preset: StylePreset = "3b1b_dark",
    ) -> VideoStoryboard:
        sections_digest: list[str] = []
        for sec in ("Abstract", "Introduction", "Methodology", "Experiments & Benchmarks", "Limitations", "Conclusion"):
            raw_txt = paper.sections.get(sec, "").strip()
            if raw_txt:
                clean_txt = sanitize_for_tts(raw_txt)
                if clean_txt:
                    sections_digest.append(f"## [{sec}]\n{clean_txt[:2200]}")

        eq_digest = "\n".join(
            f"- {eq.eq_id} ({eq.section}): {eq.latex}" for eq in paper.equations[:8]
        )
        tbl_digest = paper.get_tables_markdown()[:3200]
        teardown_digest = ""
        if analysis_results:
            teardown_digest = "\n\n".join(
                f"### {k}\n{sanitize_for_tts(v)[:1200]}" for k, v in analysis_results.items() if v
            )

        user_prompt = (
            f"# PAPER TITLE: {paper.title}\n"
            f"# ARXIV ID: {paper.arxiv_id}\n"
            f"# STYLE PRESET: {style_preset}\n"
            f"# TARGET DURATION: {target_duration_sec} seconds (5 distinct scenes)\n\n"
            f"## CLEAN PAPER SECTIONS\n" + "\n\n".join(sections_digest) + "\n\n"
            f"## EXTRACTED EQUATIONS\n{eq_digest or 'None explicitly extracted'}\n\n"
            f"## EXTRACTED TABLES\n{tbl_digest or 'No numeric benchmark tables extracted — DO NOT fabricate numbers; use matrix_grid or scaling_curve instead.'}\n\n"
            + (f"## PRIOR TEARDOWN NOTES\n{teardown_digest}\n\n" if teardown_digest else "")
            + "Return ONLY the JSON storyboard object."
        )

        raw_obj = engine.complete_json(
            system_prompt=_STORYBOARD_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=min(4096, engine.config.max_output_tokens),
            retries=2,
        )
        if not isinstance(raw_obj, dict):
            raise ValueError("Storyboard JSON must be an object.")

        coerced = _coerce_storyboard_payload(raw_obj, paper, style_preset, target_duration_sec)
        sb = VideoStoryboard.model_validate(coerced)
        return _sanitize_storyboard(sb, mode="ai")

    @staticmethod
    def build_heuristic_storyboard(
        paper: ParsedPaper,
        target_duration_sec: int = 120,
        style_preset: StylePreset = "3b1b_dark",
    ) -> VideoStoryboard:
        """Zero-LLM deterministic visual storyboard built from sanitized ParsedPaper artifacts."""
        abs_sents = _split_clean_sentences(paper.sections.get("Abstract", ""))
        intro_sents = _split_clean_sentences(paper.sections.get("Introduction", ""))
        method_sents = _split_clean_sentences(paper.sections.get("Methodology", ""))
        exp_sents = _split_clean_sentences(paper.sections.get("Experiments & Benchmarks", ""))
        concl_sents = _split_clean_sentences(
            paper.sections.get("Conclusion", "") or paper.sections.get("Limitations", "")
        )

        # Scene 1: Concept Split (Problem bottleneck vs Proposed breakthrough)
        hook_s1 = (
            abs_sents[0]
            if abs_sents
            else (intro_sents[0] if intro_sents else f"{paper.title} addresses a core efficiency bottleneck.")
        )
        hook_s2 = (
            abs_sents[1]
            if len(abs_sents) > 1
            else (abs_sents[0] if abs_sents else "The paper introduces a targeted architectural optimization.")
        )
        hook_s3 = abs_sents[2] if len(abs_sents) > 2 else ""

        left_pt1 = _shorten_words(hook_s1, max_words=6, max_chars=44) or "Existing bottleneck"
        right_pt1 = _shorten_words(hook_s2, max_words=6, max_chars=44) or "Proposed optimization"
        concept_split = ConceptSplitSpec(
            left=SplitSide(
                heading="Existing Bottleneck",
                badge="Bottleneck",
                items=[
                    left_pt1,
                    _shorten_words(intro_sents[0], 6, 44) if intro_sents else "High memory / compute cost",
                ],
            ),
            right=SplitSide(
                heading="Proposed Method",
                badge="This Paper",
                items=[
                    right_pt1,
                    _shorten_words(hook_s3, 6, 44) if hook_s3 else "Structured hardware fit",
                ],
            ),
            transform_label="Core Shift",
        )
        scene1_beats = [
            VisualBeat(
                narration=trim_to_sentence_budget(hook_s1, max_words=28),
                visual_cue="Reveal existing bottleneck on left panel",
                focus="left",
            ),
            VisualBeat(
                narration=trim_to_sentence_budget(" ".join(x for x in (hook_s2, hook_s3) if x), max_words=32),
                visual_cue="Animate shift into proposed method on right",
                focus="right",
            ),
        ]

        # Scene 2: System Architecture & Animated Dataflow Packets
        flow_nodes, flow_edges = _derive_methodology_flow(paper)
        arch_b1 = (
            trim_to_sentence_budget(method_sents[0], max_words=26)
            if method_sents
            else f"The pipeline transforms inputs cleanly through {flow_nodes[0].label} and {flow_nodes[1].label}."
        )
        arch_b2 = (
            trim_to_sentence_budget(method_sents[1], max_words=28)
            if len(method_sents) > 1
            else f"Data then flows into {flow_nodes[-2].label} before final storage in {flow_nodes[-1].label}."
        )
        scene2_beats = [
            VisualBeat(narration=arch_b1, visual_cue="Build pipeline blocks left-to-right", focus="nodes"),
            VisualBeat(narration=arch_b2, visual_cue="Stream glowing packets along stage arrows", focus="packets"),
        ]

        # Scene 3: Equation Walkthrough with Symbol Intuition Pills
        eq_list = [eq.latex.strip() for eq in paper.equations[:1] if eq.latex.strip()]
        if not eq_list:
            eq_list = [r"y = f_{\theta}(x)"]
        raw_paper_prose = " ".join([paper.sections.get("Methodology", ""), paper.sections.get("Introduction", "")])
        eq_steps = _extract_equation_steps(eq_list[0], raw_paper_prose)
        eq_sent = next(
            (s for s in method_sents if any(tok in s.lower() for tok in ("norm", "project", "rotat", "quant", "comput", "scal", "loss", "equat"))),
            method_sents[0] if method_sents else f"{paper.title} formalizes its core mapping mathematically.",
        )
        eq_b1 = trim_to_sentence_budget(eq_sent, max_words=26)
        sym_summary = ", ".join(f"{st.symbol} captures {st.meaning.lower()}" for st in eq_steps[:2])
        eq_b2 = trim_to_sentence_budget(
            f"Breaking down the key terms: {sym_summary}.",
            max_words=28,
        )
        scene3_beats = [
            VisualBeat(narration=eq_b1, visual_cue="Write core equation cleanly", focus="equation"),
            VisualBeat(narration=eq_b2, visual_cue="Spotlight symbol breakdown cards", focus="steps"),
        ]

        # Scene 4: Real Benchmarks (STRICTLY grounded) OR Matrix Grid / Scaling Curve
        charts = PaperAnalyzer.extract_structured_benchmarks(paper)
        chart_items: list[ChartDatum] = []
        chart_title = ""
        if charts:
            first_chart = charts[0]
            chart_title = _shorten_words(str(first_chart.get("caption", "Benchmark Comparison")), max_words=9, max_chars=75)
            metric_cols = list(first_chart.get("metric_columns", []))  # type: ignore[arg-type]
            if metric_cols:
                m_col = str(metric_cols[0])
                rows = list(first_chart.get("rows", []))  # type: ignore[arg-type]
                for idx, row in enumerate(rows[:5]):
                    if isinstance(row, dict) and m_col in row:
                        chart_items.append(
                            ChartDatum(
                                label=_shorten_words(str(row.get("label", f"Row {idx+1}")), 4, 24) or f"Row {idx+1}",
                                value=float(row[m_col]),
                                highlight=(idx == len(rows[:5]) - 1),
                            )
                        )

        if chart_items:
            best_item = max(chart_items, key=lambda c: c.value)
            first_item = chart_items[0]
            s4_kind: VisualKind = "benchmark_bars"
            s4_beat_type: BeatType = "benchmark"
            s4_title = "Measured Benchmark Results"
            s4_subtitle = chart_title or "Real extracted evaluation metrics"
            s4_beats = [
                VisualBeat(
                    narration=trim_to_sentence_budget(
                        f"Evaluating {chart_title or 'the benchmark results'} shows {best_item.label} reaching {best_item.value:g} compared to {first_item.label} at {first_item.value:g}.",
                        max_words=30,
                    ),
                    visual_cue="Grow comparison bars smoothly",
                    focus="bars",
                ),
                VisualBeat(
                    narration=trim_to_sentence_budget(
                        exp_sents[0] if exp_sents else "Every metric on this chart comes directly from the reported table.",
                        max_words=28,
                    ),
                    visual_cue="Highlight winning margin",
                    focus="highlight",
                ),
            ]
            s4_visual = SceneVisualSpec(
                visual_kind=s4_kind,
                chart_title=chart_title,
                chart_items=chart_items,
            )
        else:
            # No cleanly parsed table -> use dynamic Matrix Grid or Scaling Curve (NEVER fake numbers!)
            matrix_spec = _derive_domain_matrix_spec(paper)
            domain_blob = f"{paper.title} {paper.sections.get('Abstract', '')} {paper.sections.get('Methodology', '')}".lower()
            use_matrix = any(k in domain_blob for k in ("kv", "quantiz", "matrix", "tensor", "attention", "cache", "nvm", "tile", "prune"))
            if use_matrix:
                s4_kind = "matrix_grid"
                s4_beat_type = "ablation"
                s4_title = matrix_spec.title
                s4_subtitle = f"{matrix_spec.row_label} by {matrix_spec.col_label} structural transform"
                s4_beats = [
                    VisualBeat(
                        narration=trim_to_sentence_budget(
                            f"Looking at the two-dimensional representation across {matrix_spec.row_label.lower()} and {matrix_spec.col_label.lower()}, {matrix_spec.before_caption.lower()}.",
                            max_words=28,
                        ),
                        visual_cue="Populate tensor matrix with bottleneck hotspots",
                        focus="before",
                    ),
                    VisualBeat(
                        narration=trim_to_sentence_budget(
                            f"Applying the method transforms those entries so {matrix_spec.after_caption.lower()}.",
                            max_words=26,
                        ),
                        visual_cue="Morph grid into compact uniform cells",
                        focus="after",
                    ),
                ]
                s4_visual = SceneVisualSpec(visual_kind=s4_kind, matrix_grid=matrix_spec)
            else:
                scaling_spec = ScalingCurveSpec(
                    title="Structural Scaling Advantage",
                    x_label="Sequence / Scale",
                    y_label="Resource Cost",
                    series=[
                        CurveSeries(label="Dense Baseline", kind="quadratic", highlight=False),
                        CurveSeries(label="Proposed Method", kind="linear", highlight=True),
                    ],
                )
                s4_kind = "scaling_curve"
                s4_beat_type = "ablation"
                s4_title = "Structural Scaling Advantage"
                s4_subtitle = "How resource growth diverges as context scales"
                s4_beats = [
                    VisualBeat(
                        narration=trim_to_sentence_budget(
                            "As sequence length grows, unconstrained baselines climb steeply and saturate memory bandwidth.",
                            max_words=24,
                        ),
                        visual_cue="Plot steep baseline curve",
                        focus="baseline",
                    ),
                    VisualBeat(
                        narration=trim_to_sentence_budget(
                            exp_sents[0] if exp_sents else "The proposed formulation keeps resource growth bounded cleanly across long contexts.",
                            max_words=26,
                        ),
                        visual_cue="Trace flatter proposed curve",
                        focus="proposed",
                    ),
                ]
                s4_visual = SceneVisualSpec(visual_kind=s4_kind, scaling_curve=scaling_spec)

        # Scene 5: Verdict & Practical Takeaways
        takeaways: list[str] = []
        for s in (concl_sents[:2] or exp_sents[:2] or abs_sents[-2:]):
            short = _shorten_words(s, max_words=11, max_chars=74)
            if short and short not in takeaways:
                takeaways.append(short)
        if len(takeaways) < 2:
            takeaways.append(f"Grounded in {paper.page_count} pages and {len(paper.equations)} extracted equations")

        v_s1 = concl_sents[0] if concl_sents else (exp_sents[0] if exp_sents else f"{paper.title} demonstrates a cleaner structural trade-off.")
        v_s2 = concl_sents[1] if len(concl_sents) > 1 else "Inspect the extracted equations and hardware assumptions before deploying at scale."
        scene5_beats = [
            VisualBeat(narration=trim_to_sentence_budget(v_s1, max_words=26), visual_cue="Reveal key verdict takeaways", focus="cards"),
            VisualBeat(narration=trim_to_sentence_budget(v_s2, max_words=26), visual_cue="Highlight deployment bottom line", focus="callout"),
        ]

        scenes = [
            StoryboardScene(
                scene_id="scene_1",
                beat_type="hook",
                title="Core Problem & Breakthrough",
                subtitle=_shorten_words(paper.title, 10, 78),
                narration=" ".join(b.narration for b in scene1_beats),
                beats=scene1_beats,
                duration_sec=14.0,
                citations=["Abstract"] if "Abstract" in paper.sections else ["Sec. 1"],
                visual=SceneVisualSpec(
                    visual_kind="concept_split",
                    concept_split=concept_split,
                    callout="Shift from memory bottleneck to structured representation.",
                ),
            ),
            StoryboardScene(
                scene_id="scene_2",
                beat_type="architecture",
                title="Pipeline & Dataflow Stages",
                subtitle="How representations move through the system",
                narration=" ".join(b.narration for b in scene2_beats),
                beats=scene2_beats,
                duration_sec=14.0,
                citations=["Methodology"] if "Methodology" in paper.sections else ["Sec. 2"],
                visual=SceneVisualSpec(
                    visual_kind="dataflow_packets",
                    flow_nodes=flow_nodes,
                    flow_edges=flow_edges,
                ),
            ),
            StoryboardScene(
                scene_id="scene_3",
                beat_type="equation",
                title="Mathematical Mechanism",
                subtitle="Step-by-step term intuition",
                narration=" ".join(b.narration for b in scene3_beats),
                beats=scene3_beats,
                duration_sec=14.0,
                citations=[f"Eq. {paper.equations[0].label}"] if paper.equations else ["Methodology"],
                visual=SceneVisualSpec(
                    visual_kind="equation_walkthrough",
                    equations=eq_list,
                    equation_steps=eq_steps,
                ),
            ),
            StoryboardScene(
                scene_id="scene_4",
                beat_type=s4_beat_type,
                title=s4_title,
                subtitle=s4_subtitle,
                narration=" ".join(b.narration for b in s4_beats),
                beats=s4_beats,
                duration_sec=14.0,
                citations=[paper.tables[0].table_id] if paper.tables else ["Evaluation"],
                visual=s4_visual,
            ),
            StoryboardScene(
                scene_id="scene_5",
                beat_type="verdict",
                title="Engineering Verdict",
                subtitle="Key deployment takeaways",
                narration=" ".join(b.narration for b in scene5_beats),
                beats=scene5_beats,
                duration_sec=12.0,
                citations=["Conclusion"] if "Conclusion" in paper.sections else ["Summary"],
                visual=SceneVisualSpec(
                    visual_kind="key_takeaways",
                    bullet_points=takeaways,
                    callout=_shorten_words(v_s2, 14, 110) or "All claims linked directly to parsed sections.",
                ),
            ),
        ]

        sb = VideoStoryboard(
            paper_title=paper.title[:220],
            arxiv_id=paper.arxiv_id,
            style_preset=style_preset,
            target_duration_sec=target_duration_sec,
            generation_mode="heuristic",
            scenes=scenes,
        )
        return _sanitize_storyboard(sb, mode="heuristic")

    @staticmethod
    def build_attention_demo_storyboard(
        style_preset: StylePreset = "3b1b_dark",
    ) -> VideoStoryboard:
        """Canonical 5-scene demo storyboard for Attention Is All You Need (arXiv:1706.03762)."""
        sb = VideoStoryboard(
            paper_title="Attention Is All You Need",
            arxiv_id="1706.03762",
            style_preset=style_preset,
            target_duration_sec=60,
            generation_mode="demo",
            scenes=[
                StoryboardScene(
                    scene_id="scene_1",
                    beat_type="hook",
                    title="Why Recurrence Hits a Wall",
                    subtitle="Sequential dependencies block parallel GPU training",
                    beats=[
                        VisualBeat(
                            narration="Recurrent networks process one token at a time, forcing GPUs to wait across long sequences.",
                            visual_cue="Highlight sequential RNN bottleneck",
                            focus="left",
                        ),
                        VisualBeat(
                            narration="The Transformer drops recurrence completely, linking every token pair in constant parallel depth.",
                            visual_cue="Reveal parallel self-attention",
                            focus="right",
                        ),
                    ],
                    narration=(
                        "Recurrent networks process one token at a time, forcing GPUs to wait across long sequences. "
                        "The Transformer drops recurrence completely, linking every token pair in constant parallel depth."
                    ),
                    duration_sec=11.0,
                    citations=["Sec. 1", "Sec. 2"],
                    visual=SceneVisualSpec(
                        visual_kind="concept_split",
                        concept_split=ConceptSplitSpec(
                            left=SplitSide(
                                heading="Recurrent Nets",
                                badge="Sequential",
                                items=["Order N serial steps", "GPU cores sit idle"],
                            ),
                            right=SplitSide(
                                heading="Self-Attention",
                                badge="Parallel",
                                items=["Constant O(1) path", "Full matrix multiply"],
                            ),
                            transform_label="Drop Recurrence",
                        ),
                        bullet_points=[
                            "RNNs force O(N) sequential steps, starving GPU parallelism",
                            "Self-attention reduces maximum path length to O(1) operations",
                        ],
                        callout="Replace recurrence with parallel attention across all positions.",
                    ),
                ),
                StoryboardScene(
                    scene_id="scene_2",
                    beat_type="equation",
                    title="Scaled Dot-Product Attention",
                    subtitle="Preventing softmax saturation at high dimension",
                    beats=[
                        VisualBeat(
                            narration="Each token projects into Query, Key, and Value vectors for global similarity matching.",
                            visual_cue="Write attention equation",
                            focus="equation",
                        ),
                        VisualBeat(
                            narration="Dividing by the square root of d k stabilizes dot products so gradients never vanish through softmax.",
                            visual_cue="Spotlight scaling factor",
                            focus="steps",
                        ),
                    ],
                    narration=(
                        "Each token projects into Query, Key, and Value vectors for global similarity matching. "
                        "Dividing by the square root of d k stabilizes dot products so gradients never vanish through softmax."
                    ),
                    duration_sec=12.0,
                    citations=["Sec. 3.2.1", "Eq. 1"],
                    visual=SceneVisualSpec(
                        visual_kind="equation_walkthrough",
                        equations=[
                            r"\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V"
                        ],
                        equation_steps=[
                            EquationStep(symbol="QK^T", meaning="Pairwise token alignment scores"),
                            EquationStep(symbol="sqrt(d_k)", meaning="Stabilizes softmax variance"),
                            EquationStep(symbol="V", meaning="Blended output representation"),
                        ],
                    ),
                ),
                StoryboardScene(
                    scene_id="scene_3",
                    beat_type="architecture",
                    title="Multi-Head Attention Pipeline",
                    subtitle="Attending to multiple representation subspaces jointly",
                    beats=[
                        VisualBeat(
                            narration="Rather than one single attention map, embeddings split into h smaller subspace projections.",
                            visual_cue="Build multi-head blocks",
                            focus="nodes",
                        ),
                        VisualBeat(
                            narration="Every head attends in parallel before concatenating back through the output matrix.",
                            visual_cue="Stream packets across stages",
                            focus="packets",
                        ),
                    ],
                    narration=(
                        "Rather than one single attention map, embeddings split into h smaller subspace projections. "
                        "Every head attends in parallel before concatenating back through the output matrix."
                    ),
                    duration_sec=11.5,
                    citations=["Sec. 3.2.2", "Fig. 2"],
                    visual=SceneVisualSpec(
                        visual_kind="dataflow_packets",
                        flow_nodes=[
                            FlowNode(id="qkv", label="Q, K, V Inputs", sublabel="d_model = 512"),
                            FlowNode(id="proj", label="h Linear Proj", sublabel="h = 8 heads"),
                            FlowNode(id="attn", label="Scaled Attention", sublabel="d_k = 64 each"),
                            FlowNode(id="concat", label="Concat + Linear", sublabel="W^O output"),
                        ],
                        flow_edges=[
                            FlowEdge(src="qkv", dst="proj", label="split"),
                            FlowEdge(src="proj", dst="attn", label="parallel"),
                            FlowEdge(src="attn", dst="concat", label="merge"),
                        ],
                    ),
                ),
                StoryboardScene(
                    scene_id="scene_4",
                    beat_type="benchmark",
                    title="WMT14 EN-DE Translation BLEU",
                    subtitle="Higher accuracy at a fraction of training FLOPs",
                    beats=[
                        VisualBeat(
                            narration="On WMT14 English to German, Transformer Big climbs to 28.4 BLEU.",
                            visual_cue="Grow benchmark bars",
                            focus="bars",
                        ),
                        VisualBeat(
                            narration="That beats ConvS2S and ByteNet ensembles while training in just 3.5 days on eight GPUs.",
                            visual_cue="Highlight top Transformer bar",
                            focus="highlight",
                        ),
                    ],
                    narration=(
                        "On WMT14 English to German, Transformer Big climbs to 28.4 BLEU. "
                        "That beats ConvS2S and ByteNet ensembles while training in just 3.5 days on eight GPUs."
                    ),
                    duration_sec=12.0,
                    citations=["Sec. 6.1", "Table 2"],
                    visual=SceneVisualSpec(
                        visual_kind="benchmark_bars",
                        chart_title="WMT14 EN-DE Test BLEU Score",
                        chart_items=[
                            ChartDatum(label="ByteNet", value=23.75, unit="BLEU", highlight=False),
                            ChartDatum(label="GNMT+RL", value=24.6, unit="BLEU", highlight=False),
                            ChartDatum(label="ConvS2S", value=25.16, unit="BLEU", highlight=False),
                            ChartDatum(label="Transformer Base", value=27.3, unit="BLEU", highlight=True),
                            ChartDatum(label="Transformer Big", value=28.4, unit="BLEU", highlight=True),
                        ],
                    ),
                ),
                StoryboardScene(
                    scene_id="scene_5",
                    beat_type="verdict",
                    title="Complexity Catch & Architect Verdict",
                    subtitle="Quadratic memory scales quickly with sequence length",
                    beats=[
                        VisualBeat(
                            narration="The trade-off is quadratic attention memory as contexts stretch longer.",
                            visual_cue="Reveal complexity takeaways",
                            focus="cards",
                        ),
                        VisualBeat(
                            narration="That bottleneck directly inspired modern tiled FlashAttention and compressed KV caches.",
                            visual_cue="Show engineering bottom line",
                            focus="callout",
                        ),
                    ],
                    narration=(
                        "The trade-off is quadratic attention memory as contexts stretch longer. "
                        "That bottleneck directly inspired modern tiled FlashAttention and compressed KV caches."
                    ),
                    duration_sec=10.5,
                    citations=["Sec. 4", "Table 1"],
                    visual=SceneVisualSpec(
                        visual_kind="key_takeaways",
                        bullet_points=[
                            "Constant sequential steps unlock massive GPU parallelism",
                            "Quadratic context memory drives modern KV cache optimization",
                        ],
                        callout="Trade quadratic sequence memory for huge training parallelism.",
                    ),
                ),
            ],
        )
        return _sanitize_storyboard(sb, mode="demo")
