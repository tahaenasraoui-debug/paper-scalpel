"""
paper_scalpel/video/scene_kit.py
Provides the standalone `scalpel_kit.py` ManimCE layout-safe component kit
and deterministic template scene synthesizer from StoryboardScene IR.
"""

from __future__ import annotations

from paper_scalpel.video.schema import StoryboardScene, StylePreset

SCALPEL_KIT_SOURCE = '''"""Standalone layout-safe ManimCE component kit for Paper Scalpel 2.0."""

from __future__ import annotations

import re
import textwrap
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    GrowFromEdge,
    Line,
    MathTex,
    Rectangle,
    RoundedRectangle,
    Scene,
    Text,
    VGroup,
    Write,
)

PALETTES = {
    "arxiv_obsidian": {
        "bg": "#050506",
        "surface": "#111114",
        "border": "#26262C",
        "text": "#F2F2F5",
        "muted": "#8E8E98",
        "primary": "#B31B1B",
        "accent": "#EF4444",
        "bar_muted": "#3F3F46",
        "warn": "#F59E0B",
    },
    "3b1b_dark": {
        "bg": "#0E1512",
        "surface": "#19211D",
        "border": "#2A3A33",
        "text": "#E7F6EF",
        "muted": "#94A89E",
        "primary": "#0A8662",
        "accent": "#30B88B",
        "bar_muted": "#4B6358",
        "warn": "#F59E0B",
    },
    "chalkboard": {
        "bg": "#15201B",
        "surface": "#1F2D27",
        "border": "#33473E",
        "text": "#F2F7F4",
        "muted": "#A3B8AE",
        "primary": "#22A07A",
        "accent": "#5EEAD4",
        "bar_muted": "#52695F",
        "warn": "#FBBF24",
    },
    "paper_light": {
        "bg": "#F4FEFA",
        "surface": "#E6F4EE",
        "border": "#C0D8CD",
        "text": "#131D19",
        "muted": "#496157",
        "primary": "#0A8662",
        "accent": "#00835F",
        "bar_muted": "#7C9B8E",
        "warn": "#B45309",
    },
}


class ScalpelScene(Scene):
    """Layout-safe base scene enforcing non-overlapping zones, math fallback, and duration pacing."""

    STYLE_PRESET = "3b1b_dark"

    def setup(self) -> None:
        self.palette = PALETTES.get(self.STYLE_PRESET, PALETTES["3b1b_dark"])
        self.camera.background_color = self.palette["bg"]
        self._elapsed = 0.0
        self._header_group = None
        self._footer_group = None

    def _step_wait(self, sec: float) -> None:
        if sec > 0.02:
            self.wait(sec)
            self._elapsed += sec

    def _run(self, *anims, run_time: float = 0.8) -> None:
        self.play(*anims, run_time=run_time)
        self._elapsed += run_time

    def add_header(self, title: str, badge: str = "ANALYSIS", subtitle: str = "") -> VGroup:
        p = self.palette
        clean_title = textwrap.shorten(str(title), width=48, placeholder="...")
        title_mob = Text(clean_title, font_size=30, color=p["text"], weight="BOLD")
        if title_mob.width > 9.4:
            title_mob.scale_to_fit_width(9.4)
        title_mob.to_corner(UP + LEFT, buff=0.42)

        badge_text = Text(str(badge).upper()[:18], font_size=16, color=p["accent"], weight="BOLD")
        badge_box = RoundedRectangle(
            corner_radius=0.1,
            width=badge_text.width + 0.36,
            height=0.42,
            stroke_color=p["accent"],
            stroke_width=1.5,
            fill_color=p["surface"],
            fill_opacity=0.95,
        )
        badge_text.move_to(badge_box.get_center())
        badge_grp = VGroup(badge_box, badge_text).to_corner(UP + RIGHT, buff=0.42)

        divider = Line(
            start=[-6.7, 2.66, 0],
            end=[6.7, 2.66, 0],
            color=p["border"],
            stroke_width=1.5,
        )
        items = [title_mob, badge_grp, divider]
        if subtitle:
            sub_mob = Text(
                textwrap.shorten(str(subtitle), width=78, placeholder="..."),
                font_size=18,
                color=p["muted"],
            )
            if sub_mob.width > 12.6:
                sub_mob.scale_to_fit_width(12.6)
            sub_mob.next_to(title_mob, DOWN, buff=0.10, aligned_edge=LEFT)
            items.append(sub_mob)

        grp = VGroup(*items)
        self._header_group = grp
        self._run(FadeIn(grp, shift=DOWN * 0.12), run_time=0.6)
        return grp

    def add_citation_footer(self, citations: list[str]) -> VGroup | None:
        if not citations:
            return None
        p = self.palette
        label = "  |  ".join(str(c) for c in citations[:4])
        txt = Text(f"Grounded: {label}", font_size=16, color=p["muted"])
        if txt.width > 12.2:
            txt.scale_to_fit_width(12.2)
        box = RoundedRectangle(
            corner_radius=0.08,
            width=txt.width + 0.36,
            height=0.38,
            stroke_color=p["border"],
            stroke_width=1.0,
            fill_color=p["surface"],
            fill_opacity=0.92,
        )
        txt.move_to(box.get_center())
        grp = VGroup(box, txt).to_corner(DOWN + RIGHT, buff=0.28)
        self._footer_group = grp
        self._run(FadeIn(grp), run_time=0.35)
        return grp

    def safe_math(self, latex_expr: str, font_size: int = 38, max_width: float = 11.8):
        p = self.palette
        expr = str(latex_expr or "").strip().strip("$")
        expr = re.sub(r"\\\\label\\{[^}]*\\}", "", expr).strip()
        try:
            mob = MathTex(expr, font_size=font_size, color=p["text"])
        except Exception:
            readable = expr.replace("\\\\", "").replace("{", "(").replace("}", ")")
            mob = Text(textwrap.shorten(readable, width=72, placeholder="..."), font_size=26, color=p["text"])
        if mob.width > max_width:
            mob.scale_to_fit_width(max_width)
        if mob.height > 2.3:
            mob.scale_to_fit_height(2.3)
        return mob

    def animate_bullets(
        self,
        points: list[str],
        y_top: float = 2.0,
        max_height: float = 3.8,
        run_each: float = 0.65,
    ) -> VGroup | None:
        if not points:
            return None
        p = self.palette
        rows = []
        for idx, pt in enumerate(points[:4], start=1):
            wrapped = textwrap.fill(str(pt).strip(), width=58)
            bullet_dot = Text(f"0{idx}", font_size=18, color=p["accent"], weight="BOLD")
            body = Text(wrapped, font_size=22, color=p["text"], line_spacing=1.15)
            body.next_to(bullet_dot, RIGHT, buff=0.24, aligned_edge=UP)
            row = VGroup(bullet_dot, body)
            rows.append(row)

        grp = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=0.34)
        if grp.width > 12.0:
            grp.scale_to_fit_width(12.0)
        if grp.height > max_height:
            grp.scale_to_fit_height(max_height)
        grp.move_to([0.0, y_top - grp.height / 2.0, 0.0])

        for row in rows:
            self._run(FadeIn(row, shift=RIGHT * 0.2), run_time=run_each)
        return grp

    def animate_equations(self, equations: list[str], y_center: float = 0.7) -> VGroup | None:
        if not equations:
            return None
        p = self.palette
        eq_mobs = [self.safe_math(eq, font_size=38, max_width=11.0) for eq in equations[:2]]
        stack = VGroup(*eq_mobs).arrange(DOWN, buff=0.45)
        frame = RoundedRectangle(
            corner_radius=0.14,
            width=min(12.4, stack.width + 0.9),
            height=min(3.1, stack.height + 0.7),
            stroke_color=p["accent"],
            stroke_width=2.0,
            fill_color=p["surface"],
            fill_opacity=0.95,
        )
        stack.move_to(frame.get_center())
        box_group = VGroup(frame, stack).move_to([0.0, y_center, 0.0])
        self._run(FadeIn(frame), run_time=0.4)
        for eq_m in eq_mobs:
            self._run(Write(eq_m), run_time=1.0)
        return box_group

    def animate_flow_diagram(
        self,
        nodes: list[dict],
        edges: list[dict],
        y_center: float = 0.25,
    ) -> VGroup | None:
        if not nodes:
            return None
        p = self.palette
        capped = nodes[:4]
        node_mobs = {}
        cards = []
        for idx, nd in enumerate(capped):
            lbl = textwrap.shorten(str(nd.get("label", "Stage")), width=22, placeholder="..")
            sub = textwrap.shorten(str(nd.get("sublabel", "")), width=26, placeholder="..")
            t_lbl = Text(lbl, font_size=20, color=p["text"], weight="BOLD")
            if sub:
                t_sub = Text(sub, font_size=15, color=p["muted"])
                inner = VGroup(t_lbl, t_sub).arrange(DOWN, buff=0.12)
            else:
                inner = VGroup(t_lbl)
            box = RoundedRectangle(
                corner_radius=0.12,
                width=max(2.35, inner.width + 0.45),
                height=max(1.25, inner.height + 0.42),
                stroke_color=p["accent"] if idx == len(capped) // 2 else p["border"],
                stroke_width=2.0,
                fill_color=p["surface"],
                fill_opacity=0.96,
            )
            inner.move_to(box.get_center())
            card = VGroup(box, inner)
            cards.append(card)
            node_mobs[str(nd.get("id", idx))] = card

        row_group = VGroup(*cards).arrange(RIGHT, buff=0.65)
        if row_group.width > 12.4:
            row_group.scale_to_fit_width(12.4)
        row_group.move_to([0.0, y_center, 0.0])

        for card in cards:
            self._run(FadeIn(card, shift=UP * 0.12), run_time=0.45)

        arrows = []
        for edge in edges[:6]:
            src = node_mobs.get(str(edge.get("src", "")))
            dst = node_mobs.get(str(edge.get("dst", "")))
            if src is None or dst is None or src is dst:
                continue
            arr = Arrow(
                src.get_right(),
                dst.get_left(),
                buff=0.08,
                color=p["accent"],
                stroke_width=3.0,
                max_tip_length_to_length_ratio=0.18,
            )
            arrows.append(arr)
        if arrows:
            self._run(*[Create(a) for a in arrows], run_time=0.65)
        return VGroup(row_group, *arrows)

    def animate_bar_chart(
        self,
        items: list[dict],
        chart_title: str = "",
        y_center: float = 0.05,
    ) -> VGroup | None:
        if not items:
            return None
        p = self.palette
        capped = items[:6]
        max_val = max((abs(float(it.get("value", 0.0))) for it in capped), default=1.0)
        if max_val <= 0:
            max_val = 1.0

        title_mob = None
        if chart_title:
            title_mob = Text(
                textwrap.shorten(chart_title, width=60, placeholder="..."),
                font_size=22,
                color=p["muted"],
            ).move_to([0.0, 2.25, 0.0])
            self._run(FadeIn(title_mob), run_time=0.35)

        bar_rows = []
        bar_anims = []
        max_bar_width = 6.2
        for it in capped:
            lbl = textwrap.shorten(str(it.get("label", "Method")), width=20, placeholder="..")
            val = float(it.get("value", 0.0))
            unit = str(it.get("unit", ""))
            is_hi = bool(it.get("highlight", False))
            bar_color = p["accent"] if is_hi else p["bar_muted"]
            bar_w = max(0.25, (abs(val) / max_val) * max_bar_width)

            lbl_mob = Text(lbl, font_size=20, color=p["text"] if is_hi else p["muted"], weight="BOLD" if is_hi else "NORMAL")
            lbl_box = RoundedRectangle(width=3.2, height=0.45, stroke_opacity=0, fill_opacity=0)
            lbl_mob.move_to(lbl_box.get_right(), aligned_edge=RIGHT)

            bar = Rectangle(
                width=bar_w,
                height=0.42,
                stroke_width=0,
                fill_color=bar_color,
                fill_opacity=0.95,
            )
            bar.next_to(lbl_box, RIGHT, buff=0.28)

            val_str = f"{val:g}{(' ' + unit) if unit else ''}"
            val_mob = Text(val_str, font_size=18, color=p["text"], weight="BOLD" if is_hi else "NORMAL")
            val_mob.next_to(bar, RIGHT, buff=0.18)

            row = VGroup(lbl_box, lbl_mob, bar, val_mob)
            bar_rows.append((row, lbl_mob, bar, val_mob))

        chart_grp = VGroup(*[r[0] for r in bar_rows]).arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        if chart_grp.width > 12.2:
            chart_grp.scale_to_fit_width(12.2)
        if chart_grp.height > 4.2:
            chart_grp.scale_to_fit_height(4.2)
        chart_grp.move_to([0.0, y_center, 0.0])

        for _, lbl_mob, bar, val_mob in bar_rows:
            self._run(
                FadeIn(lbl_mob),
                GrowFromEdge(bar, LEFT),
                FadeIn(val_mob),
                run_time=0.55,
            )
        return chart_grp

    def animate_callout(self, text: str, y_pos: float = -2.05) -> VGroup | None:
        if not text:
            return None
        p = self.palette
        wrapped = textwrap.fill(str(text).strip(), width=74)
        txt = Text(wrapped, font_size=19, color=p["text"])
        if txt.width > 11.4:
            txt.scale_to_fit_width(11.4)
        box = RoundedRectangle(
            corner_radius=0.10,
            width=min(12.2, txt.width + 0.65),
            height=txt.height + 0.38,
            stroke_color=p["primary"],
            stroke_width=1.8,
            fill_color=p["surface"],
            fill_opacity=0.94,
        )
        txt.move_to(box.get_center())
        grp = VGroup(box, txt).move_to([0.0, y_pos, 0.0])
        self._run(FadeIn(grp, shift=UP * 0.1), run_time=0.45)
        return grp

    def pad_to_duration(self, target_sec: float) -> None:
        remaining = max(0.3, float(target_sec) - self._elapsed)
        self._step_wait(remaining)
'''


def build_scene_class_name(scene_id: str) -> str:
    parts = [p.capitalize() for p in scene_id.replace("-", "_").split("_") if p]
    name = "Scalpel" + "".join(parts)
    if not name.isidentifier():
        return "ScalpelSceneClip"
    return name


def synthesize_template_scene_code(
    scene: StoryboardScene,
    style_preset: StylePreset = "3b1b_dark",
    target_duration_sec: float | None = None,
) -> str:
    """
    Generates clean, AST-valid, non-overlapping ManimCE Python code backed by `ScalpelScene`
    for any `StoryboardScene`. Used both as LLM few-shot reference and deterministic fallback.
    """
    class_name = build_scene_class_name(scene.scene_id)
    duration = float(target_duration_sec or scene.duration_sec)

    nodes_payload = [n.model_dump() for n in scene.visual.flow_nodes]
    edges_payload = [e.model_dump() for e in scene.visual.flow_edges]
    chart_payload = [c.model_dump() for c in scene.visual.chart_items]

    lines = [
        "from __future__ import annotations",
        "",
        "from scalpel_kit import ScalpelScene",
        "",
        "",
        f"class {class_name}(ScalpelScene):",
        f"    STYLE_PRESET = {repr(style_preset)}",
        "",
        "    def construct(self) -> None:",
        f"        self.add_header({repr(scene.title)}, badge={repr(scene.beat_type.upper())}, subtitle={repr(scene.subtitle)})",
        f"        self.add_citation_footer({repr(list(scene.citations))})",
    ]

    has_eq = bool(scene.visual.equations)
    has_flow = bool(nodes_payload)
    has_chart = bool(chart_payload)
    has_bullets = bool(scene.visual.bullet_points)

    if has_eq:
        eq_y = 0.95 if has_bullets else 0.35
        lines.append(
            f"        self.animate_equations({repr(list(scene.visual.equations))}, y_center={eq_y})"
        )
        if has_bullets:
            lines.append(
                f"        self.animate_bullets({repr(list(scene.visual.bullet_points))}, y_top=-0.55, max_height=1.7)"
            )
    elif has_flow:
        flow_y = 0.65 if has_bullets else 0.15
        lines.append(
            f"        self.animate_flow_diagram({repr(nodes_payload)}, {repr(edges_payload)}, y_center={flow_y})"
        )
        if has_bullets:
            lines.append(
                f"        self.animate_bullets({repr(list(scene.visual.bullet_points))}, y_top=-0.55, max_height=1.7)"
            )
    elif has_chart:
        lines.append(
            f"        self.animate_bar_chart({repr(chart_payload)}, chart_title={repr(scene.visual.chart_title)}, y_center=0.05)"
        )
    elif has_bullets:
        y_top = 1.85 if scene.visual.callout else 1.75
        max_h = 3.2 if scene.visual.callout else 4.0
        lines.append(
            f"        self.animate_bullets({repr(list(scene.visual.bullet_points))}, y_top={y_top}, max_height={max_h})"
        )

    if scene.visual.callout and not (has_eq and has_bullets) and not (has_flow and has_bullets):
        lines.append(
            f"        self.animate_callout({repr(scene.visual.callout)}, y_pos=-2.05)"
        )

    lines.append(f"        self.pad_to_duration({duration:.2f})")
    lines.append("")
    return "\n".join(lines)
