"""
paper_scalpel/video/scene_kit.py
Provides the standalone `scalpel_kit.py` ManimCE layout-safe 3B1B choreography kit
and deterministic template scene synthesizer from StoryboardScene IR.
"""

from __future__ import annotations

from paper_scalpel.video.schema import StoryboardScene, StylePreset

SCALPEL_KIT_SOURCE = r'''"""Standalone layout-safe 3Blue1Brown ManimCE component kit for Paper Scalpel 2.0."""

from __future__ import annotations

import math
import re
import textwrap
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Circle,
    Circumscribe,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    MoveAlongPath,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Square,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
    Write,
    smooth,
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
        "cool": "#38BDF8",
        "good": "#22C55E",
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
        "cool": "#38BDF8",
        "good": "#34D399",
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
        "cool": "#7DD3FC",
        "good": "#4ADE80",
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
        "cool": "#0284C7",
        "good": "#16A34A",
        "bar_muted": "#7C9B8E",
        "warn": "#B45309",
    },
}


class ScalpelScene(Scene):
    """Layout-safe base scene enforcing clean 16:9 zones, math fallback, and beat pacing."""

    STYLE_PRESET = "arxiv_obsidian"

    def setup(self) -> None:
        self.palette = PALETTES.get(self.STYLE_PRESET, PALETTES["arxiv_obsidian"])
        self.camera.background_color = self.palette["bg"]
        self._elapsed = 0.0
        self._header_group = None
        self._footer_group = None
        self._caption_mob = None
        self._add_subtle_grid()

    def _add_subtle_grid(self) -> None:
        p = self.palette
        grid_lines = []
        for gx in range(-6, 7, 2):
            grid_lines.append(
                Line(
                    [gx, -3.5, 0],
                    [gx, 2.5, 0],
                    color=p["border"],
                    stroke_width=0.75,
                    stroke_opacity=0.22,
                )
            )
        for gy in (-2.0, -0.5, 1.0, 2.5):
            grid_lines.append(
                Line(
                    [-6.7, gy, 0],
                    [6.7, gy, 0],
                    color=p["border"],
                    stroke_width=0.75,
                    stroke_opacity=0.22,
                )
            )
        self.add(VGroup(*grid_lines))

    def _step_wait(self, sec: float) -> None:
        if sec > 0.03:
            self.wait(sec)
            self._elapsed += sec

    def _run(self, *anims, run_time: float = 0.75) -> None:
        rt = max(0.15, float(run_time))
        self.play(*anims, run_time=rt)
        self._elapsed += rt

    def _hold_beat_until(
        self,
        beat_idx: int,
        beat_durations: list[float] | None,
        idle_target=None,
    ) -> None:
        """Aligns animation elapsed clock cleanly to exact beat audio boundary."""
        if not beat_durations or beat_idx >= len(beat_durations):
            return
        target_end = sum(beat_durations[: beat_idx + 1])
        remaining = target_end - self._elapsed
        if remaining <= 0.08:
            return
        # Break long speech waits with a subtle visual pulse so the screen stays alive
        if idle_target is not None and remaining > 1.8:
            pre = min(1.0, (remaining - 0.8) * 0.45)
            self._step_wait(pre)
            self._run(Indicate(idle_target, color=self.palette["accent"], scale_factor=1.03), run_time=0.75)
            rem2 = target_end - self._elapsed
            if rem2 > 0.05:
                self._step_wait(rem2)
        else:
            self._step_wait(remaining)

    def show_beat_caption(self, text: str) -> None:
        """Displays a short crisp lower-third caption without colliding with the footer."""
        clean = " ".join(str(text or "").split())
        if not clean:
            return
        wrapped = textwrap.shorten(clean, width=78, placeholder="...")
        p = self.palette
        txt = Text(wrapped, font_size=17, color=p["muted"])
        if txt.width > 8.6:
            txt.scale_to_fit_width(8.6)
        box = RoundedRectangle(
            corner_radius=0.08,
            width=txt.width + 0.34,
            height=0.42,
            stroke_color=p["border"],
            stroke_width=1.0,
            fill_color=p["surface"],
            fill_opacity=0.88,
        )
        txt.move_to(box.get_center())
        new_cap = VGroup(box, txt).move_to([-1.65, -3.32, 0.0])
        if self._caption_mob is None:
            self._caption_mob = new_cap
            self._run(FadeIn(new_cap, shift=UP * 0.06), run_time=0.3)
        else:
            self._run(ReplacementTransform(self._caption_mob, new_cap), run_time=0.32)
            self._caption_mob = new_cap

    def add_header(self, title: str, badge: str = "ANALYSIS", subtitle: str = "") -> VGroup:
        p = self.palette
        clean_title = textwrap.shorten(str(title), width=48, placeholder="...")
        title_mob = Text(clean_title, font_size=28, color=p["text"], weight="BOLD")
        if title_mob.width > 9.4:
            title_mob.scale_to_fit_width(9.4)
        title_mob.to_corner(UP + LEFT, buff=0.38)

        badge_text = Text(str(badge).upper()[:18], font_size=15, color=p["accent"], weight="BOLD")
        badge_box = RoundedRectangle(
            corner_radius=0.09,
            width=badge_text.width + 0.34,
            height=0.38,
            stroke_color=p["accent"],
            stroke_width=1.4,
            fill_color=p["surface"],
            fill_opacity=0.95,
        )
        badge_text.move_to(badge_box.get_center())
        badge_grp = VGroup(badge_box, badge_text).to_corner(UP + RIGHT, buff=0.38)

        divider = Line(
            start=[-6.7, 2.58, 0],
            end=[6.7, 2.58, 0],
            color=p["border"],
            stroke_width=1.2,
        )
        accent_bar = Line(
            start=[-6.7, 2.58, 0],
            end=[-4.2, 2.58, 0],
            color=p["accent"],
            stroke_width=2.6,
        )
        items = [title_mob, badge_grp, divider, accent_bar]
        if subtitle:
            sub_mob = Text(
                textwrap.shorten(str(subtitle), width=76, placeholder="..."),
                font_size=17,
                color=p["muted"],
            )
            if sub_mob.width > 12.2:
                sub_mob.scale_to_fit_width(12.2)
            sub_mob.next_to(title_mob, DOWN, buff=0.08, aligned_edge=LEFT)
            items.append(sub_mob)

        grp = VGroup(*items)
        self._header_group = grp
        self._run(FadeIn(grp, shift=DOWN * 0.10), run_time=0.55)
        return grp

    def add_citation_footer(self, citations: list[str]) -> VGroup | None:
        if not citations:
            return None
        p = self.palette
        label = "  |  ".join(str(c) for c in citations[:3])
        txt = Text(f"Src: {label}", font_size=14, color=p["muted"])
        if txt.width > 3.5:
            txt.scale_to_fit_width(3.5)
        box = RoundedRectangle(
            corner_radius=0.08,
            width=txt.width + 0.30,
            height=0.36,
            stroke_color=p["border"],
            stroke_width=1.0,
            fill_color=p["surface"],
            fill_opacity=0.92,
        )
        txt.move_to(box.get_center())
        grp = VGroup(box, txt).to_corner(DOWN + RIGHT, buff=0.26)
        self._footer_group = grp
        self._run(FadeIn(grp), run_time=0.28)
        return grp

    def safe_math(self, latex_expr: str, font_size: int = 36, max_width: float = 11.4):
        p = self.palette
        expr = str(latex_expr or "").strip().strip("$")
        expr = re.sub(r"\\label\{[^}]*\}", "", expr).strip().rstrip(".,;")
        try:
            mob = MathTex(expr, font_size=font_size, color=p["text"])
        except Exception:
            readable = re.sub(r"\\[a-zA-Z]+\*?", " ", expr)
            readable = re.sub(r"[\\{}$^]", " ", readable)
            readable = re.sub(r"\s+", " ", readable).strip()
            mob = Text(textwrap.shorten(readable or "y = f(x)", width=64, placeholder="..."), font_size=24, color=p["text"])
        if mob.width > max_width:
            mob.scale_to_fit_width(max_width)
        if mob.height > 2.1:
            mob.scale_to_fit_height(2.1)
        return mob

    def animate_concept_split(
        self,
        left: dict,
        right: dict,
        transform_label: str = "Core Shift",
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
    ) -> VGroup:
        """Left Bottleneck vs Right Breakthrough animated split comparison."""
        p = self.palette

        def _make_panel(spec: dict, x_pos: float, border_col: str, badge_col: str):
            w = 4.65
            h = 3.25
            card = RoundedRectangle(
                corner_radius=0.14,
                width=w,
                height=h,
                stroke_color=border_col,
                stroke_width=2.2,
                fill_color=p["surface"],
                fill_opacity=0.96,
            ).move_to([x_pos, 0.10, 0.0])

            b_txt = str(spec.get("badge") or "State")[:16].upper()
            badge_t = Text(b_txt, font_size=14, color=badge_col, weight="BOLD")
            badge_b = RoundedRectangle(
                corner_radius=0.07,
                width=badge_t.width + 0.28,
                height=0.32,
                stroke_color=badge_col,
                stroke_width=1.2,
                fill_color=p["bg"],
                fill_opacity=0.95,
            )
            badge_t.move_to(badge_b.get_center())
            badge_g = VGroup(badge_b, badge_t).move_to(card.get_top() + DOWN * 0.36)

            head = Text(
                textwrap.shorten(str(spec.get("heading", "Approach")), width=24, placeholder=".."),
                font_size=23,
                color=p["text"],
                weight="BOLD",
            )
            if head.width > w - 0.55:
                head.scale_to_fit_width(w - 0.55)
            head.next_to(badge_g, DOWN, buff=0.22)

            item_rows = []
            for raw_it in (spec.get("items") or [])[:3]:
                wrapped = textwrap.fill(str(raw_it).strip(), width=28)
                t_it = Text(f"- {wrapped}", font_size=17, color=p["muted"], line_spacing=1.12)
                if t_it.width > w - 0.65:
                    t_it.scale_to_fit_width(w - 0.65)
                item_rows.append(t_it)

            items_grp = VGroup(*item_rows).arrange(DOWN, aligned_edge=LEFT, buff=0.20) if item_rows else VGroup()
            if items_grp.height > 1.75:
                items_grp.scale_to_fit_height(1.75)
            if len(items_grp) > 0:
                items_grp.next_to(head, DOWN, buff=0.26)
                items_grp.set_x(x_pos)

            return VGroup(card, badge_g, head, items_grp), card

        left_grp, left_card = _make_panel(left or {}, -3.55, p["warn"], p["warn"])
        right_grp, right_card = _make_panel(right or {}, 3.55, p["accent"], p["good"])

        bridge_arrow = Arrow(
            start=[-1.05, 0.10, 0.0],
            end=[1.05, 0.10, 0.0],
            buff=0.06,
            color=p["accent"],
            stroke_width=3.5,
            max_tip_length_to_length_ratio=0.22,
        )
        t_lbl = Text(
            textwrap.shorten(transform_label or "Shift", width=18, placeholder=".."),
            font_size=16,
            color=p["accent"],
            weight="BOLD",
        )
        if t_lbl.width > 1.95:
            t_lbl.scale_to_fit_width(1.95)
        t_lbl.next_to(bridge_arrow, UP, buff=0.14)

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        self._run(FadeIn(left_grp, shift=RIGHT * 0.25), run_time=0.85)
        self._run(Indicate(left_card, color=p["warn"], scale_factor=1.03), run_time=0.7)
        self._hold_beat_until(0, beat_durations, idle_target=left_card)

        if beats and len(beats) > 1:
            self.show_beat_caption(beats[1])
        self._run(Create(bridge_arrow), FadeIn(t_lbl, shift=DOWN * 0.1), run_time=0.65)
        self._run(FadeIn(right_grp, shift=RIGHT * 0.25), run_time=0.85)
        self._run(Circumscribe(right_card, color=p["good"], buff=0.06), run_time=0.9)
        self._hold_beat_until(1, beat_durations, idle_target=right_card)

        if beats and len(beats) > 2:
            self.show_beat_caption(beats[2])
            self._run(Indicate(right_grp, color=p["good"], scale_factor=1.03), run_time=0.75)
            self._hold_beat_until(2, beat_durations, idle_target=right_card)

        return VGroup(left_grp, bridge_arrow, t_lbl, right_grp)

    def animate_dataflow_packets(
        self,
        nodes: list[dict],
        edges: list[dict],
        y_center: float = 0.20,
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
    ) -> VGroup | None:
        """Builds stage blocks + animates glowing data packets gliding along edges."""
        if not nodes:
            return None
        p = self.palette
        capped = nodes[:4]
        node_mobs = {}
        cards = []
        boxes = []

        for idx, nd in enumerate(capped):
            lbl = textwrap.shorten(str(nd.get("label", "Stage")), width=18, placeholder="..")
            sub = textwrap.shorten(str(nd.get("sublabel", "")), width=22, placeholder="..")
            t_lbl = Text(lbl, font_size=19, color=p["text"], weight="BOLD")
            if sub:
                t_sub = Text(sub, font_size=14, color=p["muted"])
                inner = VGroup(t_lbl, t_sub).arrange(DOWN, buff=0.10)
            else:
                inner = VGroup(t_lbl)
            box = RoundedRectangle(
                corner_radius=0.12,
                width=max(2.25, inner.width + 0.40),
                height=max(1.30, inner.height + 0.42),
                stroke_color=p["border"],
                stroke_width=2.0,
                fill_color=p["surface"],
                fill_opacity=0.96,
            )
            inner.move_to(box.get_center())
            card = VGroup(box, inner)
            cards.append(card)
            boxes.append(box)
            node_mobs[str(nd.get("id", idx))] = card

        row_group = VGroup(*cards).arrange(RIGHT, buff=0.82)
        if row_group.width > 12.2:
            row_group.scale_to_fit_width(12.2)
        row_group.move_to([0.0, y_center, 0.0])

        arrows = []
        edge_paths = []
        edge_labels = []
        edge_targets = []
        for idx, edge in enumerate(edges[:6]):
            src = node_mobs.get(str(edge.get("src", "")))
            dst = node_mobs.get(str(edge.get("dst", "")))
            if src is None or dst is None or src is dst:
                continue
            start_pt = src.get_right() + RIGHT * 0.05
            end_pt = dst.get_left() + LEFT * 0.05
            arr = Arrow(
                start_pt,
                end_pt,
                buff=0.02,
                color=p["accent"],
                stroke_width=2.8,
                max_tip_length_to_length_ratio=0.22,
            )
            arrows.append(arr)
            edge_paths.append(Line(start_pt, end_pt))
            edge_targets.append(dst)
            e_txt = str(edge.get("label", "")).strip()
            if e_txt:
                elbl = Text(e_txt[:14], font_size=13, color=p["cool"], weight="BOLD")
                elbl.next_to(arr, UP, buff=0.10)
                edge_labels.append(elbl)

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        self._run(LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in cards], lag_ratio=0.16), run_time=1.05)
        if arrows:
            anims = [Create(a) for a in arrows] + [FadeIn(lb) for lb in edge_labels]
            self._run(*anims, run_time=0.6)
        self._hold_beat_until(0, beat_durations, idle_target=boxes[0] if boxes else None)

        # Beat 1+: animate bright glowing data packet traveling edge-by-edge
        if beats and len(beats) > 1:
            self.show_beat_caption(beats[1])
        if edge_paths:
            packet_core = Dot(point=edge_paths[0].get_start(), radius=0.09, color=p["text"])
            packet_halo = Circle(radius=0.17, color=p["accent"], stroke_width=2.2, fill_color=p["accent"], fill_opacity=0.28)
            packet_halo.move_to(packet_core.get_center())
            packet = VGroup(packet_halo, packet_core)
            self._run(FadeIn(packet, scale=0.6), run_time=0.25)
            for idx, (path, dst_card) in enumerate(zip(edge_paths, edge_targets)):
                if idx > 0:
                    self._run(packet.animate.move_to(path.get_start()), run_time=0.18)
                self._run(MoveAlongPath(packet, path, rate_func=smooth), run_time=0.58)
                self._run(Indicate(dst_card, color=p["accent"], scale_factor=1.05), run_time=0.45)
            self._run(FadeOut(packet), run_time=0.25)
        self._hold_beat_until(1, beat_durations, idle_target=boxes[-1] if boxes else None)

        if beats and len(beats) > 2:
            self.show_beat_caption(beats[2])
            self._run(LaggedStart(*[Indicate(b, color=p["cool"], scale_factor=1.04) for b in boxes], lag_ratio=0.15), run_time=1.0)
            self._hold_beat_until(2, beat_durations, idle_target=boxes[-1] if boxes else None)

        return VGroup(row_group, *arrows, *edge_labels)

    def animate_equation_walkthrough(
        self,
        equations: list[str],
        steps: list[dict] | None = None,
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
    ) -> VGroup | None:
        """Writes main MathTex expression then progressively spotlights symbol cards."""
        if not equations:
            return None
        p = self.palette
        eq_mobs = [self.safe_math(eq, font_size=38, max_width=11.0) for eq in equations[:2]]
        stack = VGroup(*eq_mobs).arrange(DOWN, buff=0.35)
        frame = RoundedRectangle(
            corner_radius=0.14,
            width=min(12.2, max(6.4, stack.width + 0.9)),
            height=min(2.6, stack.height + 0.65),
            stroke_color=p["accent"],
            stroke_width=2.0,
            fill_color=p["surface"],
            fill_opacity=0.95,
        )
        stack.move_to(frame.get_center())
        eq_box = VGroup(frame, stack).move_to([0.0, 0.85 if steps else 0.20, 0.0])

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        self._run(FadeIn(frame, scale=0.96), run_time=0.4)
        for eq_m in eq_mobs:
            self._run(Write(eq_m), run_time=1.15)
        self._run(Circumscribe(eq_box, color=p["accent"], buff=0.05), run_time=0.75)
        self._hold_beat_until(0, beat_durations, idle_target=frame)

        step_cards = []
        if steps:
            for st in steps[:3]:
                sym = str(st.get("symbol", "x"))[:22]
                meaning = textwrap.fill(str(st.get("meaning", ""))[:110], width=24)
                t_sym = Text(sym, font_size=21, color=p["accent"], weight="BOLD")
                t_mean = Text(meaning, font_size=16, color=p["text"], line_spacing=1.12)
                inner = VGroup(t_sym, t_mean).arrange(DOWN, buff=0.12)
                cbox = RoundedRectangle(
                    corner_radius=0.10,
                    width=max(3.1, inner.width + 0.46),
                    height=max(1.25, inner.height + 0.36),
                    stroke_color=p["border"],
                    stroke_width=1.6,
                    fill_color=p["surface"],
                    fill_opacity=0.94,
                )
                inner.move_to(cbox.get_center())
                step_cards.append(VGroup(cbox, inner))

            row = VGroup(*step_cards).arrange(RIGHT, buff=0.38)
            if row.width > 12.2:
                row.scale_to_fit_width(12.2)
            row.move_to([0.0, -1.30, 0.0])

            if beats and len(beats) > 1:
                self.show_beat_caption(beats[1])
            for card in step_cards:
                self._run(FadeIn(card, shift=UP * 0.14), run_time=0.5)
                self._run(Indicate(card, color=p["cool"], scale_factor=1.04), run_time=0.45)
            self._hold_beat_until(1, beat_durations, idle_target=step_cards[-1] if step_cards else frame)

        if beats and len(beats) > 2:
            self.show_beat_caption(beats[2])
            self._run(Indicate(eq_box, color=p["good"], scale_factor=1.03), run_time=0.8)
            self._hold_beat_until(2, beat_durations, idle_target=frame)

        return VGroup(eq_box, *step_cards)

    def animate_matrix_grid(
        self,
        spec: dict,
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
    ) -> VGroup:
        """2D tensor/cache matrix grid animating outlier compression, pruning, or SRAM tiling."""
        p = self.palette
        rows = max(3, min(6, int(spec.get("rows", 4))))
        cols = max(4, min(8, int(spec.get("cols", 6))))
        mode = str(spec.get("mode", "quantize")).lower()
        row_label = str(spec.get("row_label", "Tokens"))[:20]
        col_label = str(spec.get("col_label", "Channels"))[:24]
        before_cap = str(spec.get("before_caption") or "Unstructured outliers inflate range")[:72]
        after_cap = str(spec.get("after_caption") or "Uniform compact on-chip representation")[:72]

        cells = []
        hot_indices = {(0, 1), (1, 4), (2, 1), (3, 4), (1, 1)}
        pruned_indices = {(r, c) for r in range(rows) for c in range(cols) if (r + c) % 3 == 0}

        cell_size = 0.48
        gap = 0.08
        for r in range(rows):
            for c in range(cols):
                is_hot = (r, c) in hot_indices
                fill_col = p["accent"] if (mode == "quantize" and is_hot) else (
                    p["cool"] if (mode in ("tile", "attention") and (r == c or c == r + 1)) else p["bar_muted"]
                )
                sq = Square(
                    side_length=cell_size,
                    stroke_color=p["accent"] if is_hot and mode == "quantize" else p["border"],
                    stroke_width=1.6,
                    fill_color=fill_col,
                    fill_opacity=0.88 if is_hot else 0.55,
                )
                x = (c - (cols - 1) / 2.0) * (cell_size + gap)
                y = ((rows - 1) / 2.0 - r) * (cell_size + gap) + 0.35
                sq.move_to([x, y, 0.0])
                cells.append((r, c, sq))

        grid_mob = VGroup(*[c[2] for c in cells])
        r_lbl = Text(row_label, font_size=16, color=p["muted"]).rotate(math.pi / 2).next_to(grid_mob, LEFT, buff=0.28)
        c_lbl = Text(col_label, font_size=16, color=p["muted"]).next_to(grid_mob, DOWN, buff=0.22)

        def _status_pill(msg: str, col: str) -> VGroup:
            t = Text(textwrap.shorten(msg, width=64, placeholder=".."), font_size=17, color=p["text"])
            if t.width > 9.8:
                t.scale_to_fit_width(9.8)
            b = RoundedRectangle(
                corner_radius=0.09,
                width=t.width + 0.44,
                height=0.44,
                stroke_color=col,
                stroke_width=1.6,
                fill_color=p["surface"],
                fill_opacity=0.95,
            )
            t.move_to(b.get_center())
            return VGroup(b, t).move_to([0.0, -1.78, 0.0])

        status_before = _status_pill(before_cap, p["warn"])
        status_after = _status_pill(after_cap, p["good"])

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        self._run(
            LaggedStart(*[FadeIn(sq, scale=0.82) for _, _, sq in cells], lag_ratio=0.025),
            FadeIn(r_lbl),
            FadeIn(c_lbl),
            run_time=1.05,
        )
        self._run(FadeIn(status_before, shift=UP * 0.1), run_time=0.4)
        hot_squares = [sq for r, c, sq in cells if (r, c) in hot_indices]
        if hot_squares:
            self._run(*[Indicate(sq, color=p["warn"], scale_factor=1.15) for sq in hot_squares[:4]], run_time=0.65)
        self._hold_beat_until(0, beat_durations, idle_target=grid_mob)

        if beats and len(beats) > 1:
            self.show_beat_caption(beats[1])

        if mode == "tile":
            tile_win = SurroundingRectangle(
                VGroup(*[sq for r, c, sq in cells if r < 2 and c < 3]),
                color=p["good"],
                stroke_width=3.2,
                buff=0.06,
            )
            self._run(Create(tile_win), ReplacementTransform(status_before, status_after), run_time=0.7)
            for shift_vec in (RIGHT * 1.68, DOWN * 1.12, LEFT * 1.68):
                self._run(tile_win.animate.shift(shift_vec), run_time=0.55)
            extra = tile_win
        elif mode == "prune":
            prune_anims = []
            for r, c, sq in cells:
                if (r, c) in pruned_indices:
                    prune_anims.append(sq.animate.set_fill(opacity=0.10).scale(0.55))
                else:
                    prune_anims.append(sq.animate.set_fill(p["good"], opacity=0.90).set_stroke(p["good"]))
            self._run(*prune_anims, ReplacementTransform(status_before, status_after), run_time=1.0)
            extra = VGroup()
        else:
            # Quantize / Attention normalization morph: bright uniform packed cells
            norm_anims = []
            for r, c, sq in cells:
                target_col = p["good"] if mode == "quantize" else (p["accent"] if abs(r - c) <= 1 else p["cool"])
                norm_anims.append(sq.animate.set_fill(target_col, opacity=0.86).set_stroke(p["good"], width=1.8))
            self._run(*norm_anims, ReplacementTransform(status_before, status_after), run_time=1.05)
            extra = VGroup()

        self._hold_beat_until(1, beat_durations, idle_target=status_after)
        if beats and len(beats) > 2:
            self.show_beat_caption(beats[2])
            self._run(Circumscribe(grid_mob, color=p["good"], buff=0.10), run_time=0.8)
            self._hold_beat_until(2, beat_durations, idle_target=grid_mob)

        return VGroup(grid_mob, r_lbl, c_lbl, status_after, extra)

    def animate_scaling_curve(
        self,
        spec: dict,
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
    ) -> VGroup:
        """Plots mathematical scaling curves on Axes with gliding trace dots."""
        p = self.palette
        x_label = str(spec.get("x_label", "Context Length"))[:28]
        y_label = str(spec.get("y_label", "Cost"))[:24]
        raw_series = list(spec.get("series") or [])
        if not raw_series:
            raw_series = [
                {"label": "Baseline", "kind": "quadratic", "highlight": False},
                {"label": "Proposed", "kind": "linear", "highlight": True},
            ]

        axes = Axes(
            x_range=[0, 10, 2],
            y_range=[0, 10, 2],
            x_length=7.4,
            y_length=3.35,
            axis_config={"include_numbers": False, "include_tip": True, "color": p["muted"]},
        ).move_to([0.0, -0.05, 0.0])

        x_lbl_m = Text(x_label, font_size=17, color=p["muted"]).next_to(axes, DOWN, buff=0.18)
        y_lbl_m = Text(y_label, font_size=17, color=p["muted"]).next_to(axes.get_corner(UP + LEFT), UP, buff=0.12)

        def _curve_fn(kind: str):
            k = (kind or "linear").lower()
            if k == "quadratic":
                return lambda x: min(9.8, 0.098 * (x ** 2))
            if k == "log":
                return lambda x: min(9.8, 1.85 * math.log1p(x))
            if k == "sqrt":
                return lambda x: min(9.8, 2.2 * math.sqrt(max(0.0, x)))
            if k == "sublinear":
                return lambda x: min(9.8, 1.15 * (max(0.0, x) ** 0.65))
            return lambda x: min(9.8, 0.45 * x + 0.35)

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        self._run(Create(axes), FadeIn(x_lbl_m), FadeIn(y_lbl_m), run_time=0.8)

        drawn = [axes, x_lbl_m, y_lbl_m]
        legend_items = []
        dots = []
        for idx, ser in enumerate(raw_series[:3]):
            is_hi = bool(ser.get("highlight", idx > 0))
            col = p["good"] if is_hi else p["accent"]
            graph = axes.plot(_curve_fn(str(ser.get("kind", "linear"))), x_range=[0.2, 9.6], color=col, stroke_width=4.0 if is_hi else 3.0)
            lbl = Text(str(ser.get("label", f"Series {idx+1}"))[:22], font_size=16, color=col, weight="BOLD" if is_hi else "NORMAL")
            dot = Dot(point=graph.get_start(), radius=0.08, color=col)
            legend_items.append(lbl)
            dots.append(dot)
            drawn.extend([graph, lbl, dot])

            if idx == 1 and beats and len(beats) > 1:
                self._hold_beat_until(0, beat_durations, idle_target=axes)
                self.show_beat_caption(beats[1])

            lbl.move_to([3.8, 1.45 - idx * 0.42, 0.0])
            self._run(Create(graph), FadeIn(lbl), FadeIn(dot), run_time=0.85)
            self._run(MoveAlongPath(dot, graph, rate_func=smooth), run_time=0.75)

        if len(dots) >= 2:
            gap_line = DashedLine(dots[0].get_center(), dots[1].get_center(), color=p["warn"], stroke_width=2.5)
            self._run(Create(gap_line), run_time=0.45)
            drawn.append(gap_line)

        self._hold_beat_until(max(0, min(1, len(beats or []) - 1)), beat_durations, idle_target=legend_items[-1] if legend_items else axes)
        if beats and len(beats) > 2:
            self.show_beat_caption(beats[2])
            self._run(Indicate(legend_items[-1], color=p["good"], scale_factor=1.08), run_time=0.7)
            self._hold_beat_until(2, beat_durations, idle_target=axes)

        return VGroup(*drawn)

    def animate_key_takeaways(
        self,
        points: list[str],
        callout: str = "",
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
    ) -> VGroup:
        """Sleek spotlighted verdict cards + final bottom-line banner."""
        p = self.palette
        cards = []
        for idx, pt in enumerate((points or [])[:3], start=1):
            num = Text(f"0{idx}", font_size=20, color=p["accent"], weight="BOLD")
            txt = Text(textwrap.fill(str(pt).strip(), width=54), font_size=19, color=p["text"], line_spacing=1.15)
            if txt.width > 10.0:
                txt.scale_to_fit_width(10.0)
            txt.next_to(num, RIGHT, buff=0.30)
            inner = VGroup(num, txt)
            box = RoundedRectangle(
                corner_radius=0.10,
                width=11.6,
                height=max(0.76, inner.height + 0.30),
                stroke_color=p["border"],
                stroke_width=1.6,
                fill_color=p["surface"],
                fill_opacity=0.94,
            )
            inner.move_to(box.get_center(), aligned_edge=LEFT).shift(RIGHT * 0.32)
            cards.append(VGroup(box, inner))

        stack = VGroup(*cards).arrange(DOWN, buff=0.22)
        if stack.height > 2.9:
            stack.scale_to_fit_height(2.9)
        stack.move_to([0.0, 0.45 if callout else 0.15, 0.0])

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        for card in cards:
            self._run(FadeIn(card, shift=RIGHT * 0.2), run_time=0.55)
            self._run(Indicate(card, color=p["accent"], scale_factor=1.02), run_time=0.35)
        self._hold_beat_until(0, beat_durations, idle_target=cards[-1] if cards else None)

        banner = None
        if callout:
            if beats and len(beats) > 1:
                self.show_beat_caption(beats[1])
            banner = self.animate_callout(callout, y_pos=-1.82)
            if banner is not None:
                self._run(Circumscribe(banner, color=p["good"], buff=0.05), run_time=0.75)
        self._hold_beat_until(1, beat_durations, idle_target=banner or (cards[-1] if cards else None))
        return VGroup(stack, banner) if banner is not None else stack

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
            rows.append(VGroup(bullet_dot, body))

        grp = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        if grp.width > 12.0:
            grp.scale_to_fit_width(12.0)
        if grp.height > max_height:
            grp.scale_to_fit_height(max_height)
        grp.move_to([0.0, y_top - grp.height / 2.0, 0.0])

        for row in rows:
            self._run(FadeIn(row, shift=RIGHT * 0.2), run_time=run_each)
        return grp

    def animate_equations(self, equations: list[str], y_center: float = 0.7) -> VGroup | None:
        return self.animate_equation_walkthrough(equations, steps=None)

    def animate_flow_diagram(
        self,
        nodes: list[dict],
        edges: list[dict],
        y_center: float = 0.25,
    ) -> VGroup | None:
        return self.animate_dataflow_packets(nodes, edges, y_center=y_center)

    def animate_bar_chart(
        self,
        items: list[dict],
        chart_title: str = "",
        y_center: float = 0.05,
        beats: list[str] | None = None,
        beat_durations: list[float] | None = None,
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
                font_size=20,
                color=p["muted"],
            ).move_to([0.0, 2.15, 0.0])
            self._run(FadeIn(title_mob), run_time=0.3)

        bar_rows = []
        max_bar_width = 6.0
        for it in capped:
            lbl = textwrap.shorten(str(it.get("label", "Method")), width=20, placeholder="..")
            val = float(it.get("value", 0.0))
            unit = str(it.get("unit", ""))
            is_hi = bool(it.get("highlight", False))
            bar_color = p["good"] if is_hi else p["bar_muted"]
            bar_w = max(0.25, (abs(val) / max_val) * max_bar_width)

            lbl_mob = Text(lbl, font_size=19, color=p["text"] if is_hi else p["muted"], weight="BOLD" if is_hi else "NORMAL")
            lbl_box = RoundedRectangle(width=3.2, height=0.42, stroke_opacity=0, fill_opacity=0)
            lbl_mob.move_to(lbl_box.get_right(), aligned_edge=RIGHT)

            bar = Rectangle(
                width=bar_w,
                height=0.38,
                stroke_width=0,
                fill_color=bar_color,
                fill_opacity=0.95,
            )
            bar.next_to(lbl_box, RIGHT, buff=0.26)

            val_str = f"{val:g}{(' ' + unit) if unit else ''}"
            val_mob = Text(val_str, font_size=17, color=p["text"], weight="BOLD" if is_hi else "NORMAL")
            val_mob.next_to(bar, RIGHT, buff=0.18)

            row = VGroup(lbl_box, lbl_mob, bar, val_mob)
            bar_rows.append((row, lbl_mob, bar, val_mob, is_hi))

        chart_grp = VGroup(*[r[0] for r in bar_rows]).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        if chart_grp.width > 12.0:
            chart_grp.scale_to_fit_width(12.0)
        if chart_grp.height > 3.4:
            chart_grp.scale_to_fit_height(3.4)
        chart_grp.move_to([0.0, y_center + 0.15, 0.0])

        if beats and len(beats) > 0:
            self.show_beat_caption(beats[0])
        hi_bar = None
        for row, lbl_mob, bar, val_mob, is_hi in bar_rows:
            self._run(
                FadeIn(lbl_mob),
                GrowFromEdge(bar, LEFT),
                FadeIn(val_mob),
                run_time=0.48,
            )
            if is_hi:
                hi_bar = row
        self._hold_beat_until(0, beat_durations, idle_target=hi_bar or chart_grp)

        if beats and len(beats) > 1:
            self.show_beat_caption(beats[1])
        if hi_bar is not None:
            self._run(Circumscribe(hi_bar, color=p["good"], buff=0.05), run_time=0.75)
        self._hold_beat_until(1, beat_durations, idle_target=hi_bar or chart_grp)
        return VGroup(chart_grp, title_mob) if title_mob is not None else chart_grp

    def animate_callout(self, text: str, y_pos: float = -1.90) -> VGroup | None:
        if not text:
            return None
        p = self.palette
        wrapped = textwrap.fill(str(text).strip(), width=72)
        txt = Text(wrapped, font_size=18, color=p["text"])
        if txt.width > 11.2:
            txt.scale_to_fit_width(11.2)
        box = RoundedRectangle(
            corner_radius=0.10,
            width=min(12.0, txt.width + 0.65),
            height=txt.height + 0.34,
            stroke_color=p["accent"],
            stroke_width=1.8,
            fill_color=p["surface"],
            fill_opacity=0.94,
        )
        txt.move_to(box.get_center())
        grp = VGroup(box, txt).move_to([0.0, y_pos, 0.0])
        self._run(FadeIn(grp, shift=UP * 0.1), run_time=0.45)
        return grp

    def pad_to_duration(self, target_sec: float) -> None:
        remaining = max(0.25, float(target_sec) - self._elapsed)
        self._step_wait(remaining)
'''


def build_scene_class_name(scene_id: str) -> str:
    parts = [p.capitalize() for p in scene_id.replace("-", "_").split("_") if p]
    name = "Scalpel" + "".join(parts)
    if not name.isidentifier():
        return "ScalpelSceneClip"
    return name


def _resolve_visual_kind(scene: StoryboardScene) -> str:
    vk = getattr(scene.visual, "visual_kind", "auto") or "auto"
    if vk != "auto":
        return vk
    v = scene.visual
    if v.concept_split is not None:
        return "concept_split"
    if v.matrix_grid is not None:
        return "matrix_grid"
    if v.scaling_curve is not None:
        return "scaling_curve"
    if v.equations:
        return "equation_walkthrough"
    if v.flow_nodes:
        return "dataflow_packets"
    if v.chart_items:
        return "benchmark_bars"
    return "key_takeaways"


def synthesize_template_scene_code(
    scene: StoryboardScene,
    style_preset: StylePreset = "arxiv_obsidian",
    target_duration_sec: float | None = None,
    beat_durations: list[float] | None = None,
) -> str:
    """
    Generates AST-valid, continuously animated ManimCE Python code backed by `ScalpelScene`
    for any `StoryboardScene`, dispatching to the scene's 3Blue1Brown visual choreography.
    """
    class_name = build_scene_class_name(scene.scene_id)
    duration = float(target_duration_sec or scene.duration_sec)
    kind = _resolve_visual_kind(scene)
    beat_texts = [b.narration for b in getattr(scene, "beats", []) if b.narration.strip()]
    b_durs = list(beat_durations) if beat_durations else None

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

    v = scene.visual
    if kind == "concept_split" and v.concept_split is not None:
        left_d = v.concept_split.left.model_dump()
        right_d = v.concept_split.right.model_dump()
        t_lbl = v.concept_split.transform_label or "Core Shift"
        lines.append(
            f"        self.animate_concept_split({repr(left_d)}, {repr(right_d)}, transform_label={repr(t_lbl)}, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )
    elif kind == "dataflow_packets" and v.flow_nodes:
        nodes_payload = [n.model_dump() for n in v.flow_nodes]
        edges_payload = [e.model_dump() for e in v.flow_edges]
        lines.append(
            f"        self.animate_dataflow_packets({repr(nodes_payload)}, {repr(edges_payload)}, y_center=0.20, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )
    elif kind == "equation_walkthrough" and v.equations:
        steps_payload = [s.model_dump() for s in v.equation_steps]
        lines.append(
            f"        self.animate_equation_walkthrough({repr(list(v.equations))}, steps={repr(steps_payload)}, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )
    elif kind == "matrix_grid" and v.matrix_grid is not None:
        lines.append(
            f"        self.animate_matrix_grid({repr(v.matrix_grid.model_dump())}, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )
    elif kind == "scaling_curve" and v.scaling_curve is not None:
        lines.append(
            f"        self.animate_scaling_curve({repr(v.scaling_curve.model_dump())}, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )
    elif kind == "benchmark_bars" and v.chart_items:
        chart_payload = [c.model_dump() for c in v.chart_items]
        lines.append(
            f"        self.animate_bar_chart({repr(chart_payload)}, chart_title={repr(v.chart_title)}, y_center=0.05, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )
    else:
        pts = list(v.bullet_points) or [scene.subtitle or scene.title]
        lines.append(
            f"        self.animate_key_takeaways({repr(pts)}, callout={repr(v.callout)}, beats={repr(beat_texts)}, beat_durations={repr(b_durs)})"
        )

    lines.append(f"        self.pad_to_duration({duration:.2f})")
    lines.append("")
    return "\n".join(lines)
