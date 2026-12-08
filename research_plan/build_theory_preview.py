"""Build the v2 research preview and hand-derivation sheet from saved results.

Only reportlab and the standard library are required. Run the study modules
first to refresh their JSON/CSV inputs; this renderer never runs simulations.
"""

import argparse
import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle

try:
    from .build_preview import Preview, use_fonts, LEFT, CONTENT_WIDTH, PAGE_WIDTH, INK, ACCENT, MUTED, LINE, PANEL
except ImportError:
    from build_preview import Preview, use_fonts, LEFT, CONTENT_WIDTH, PAGE_WIDTH, INK, ACCENT, MUTED, LINE, PANEL


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIEW_NAME = "Neuro_Research_Preview_v2_2026-12-07.pdf"
RULES_NAME = "Neuro_Design_Rules_2026-12-07.pdf"


def load_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def load_csv(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class TheoryPreview(Preview):
    def __init__(self, destination, fonts, title, pages):
        super().__init__(destination, fonts)
        self.page.setTitle(title)
        self.page.setSubject("Conditional design rules and numerical verification; December 2026")
        self.pages = pages

    def text(self, value, *args, **kwargs):
        # Arial lacks several Unicode sub/superscript glyphs. Use ReportLab's
        # actual baseline shifts instead of depending on a viewer fallback.
        for old, new in (("d₀", "d<sub>0</sub>"), ("m₀", "m<sub>0</sub>"),
                         ("∫₀ᴸ", "∫<sub>0</sub><super>L</super>"),
                         ("∫₀ʳ", "∫<sub>0</sub><super>r</super>"),
                         ("⇒", "then")):
            value = value.replace(old, new)
        return super().text(value, *args, **kwargs)

    def footer(self, number):
        self.rule(43)
        self.label("NEURO  /  THEORY AND SIMULATION  /  07 DEC 2026", 27, color=MUTED, size=7.2)
        self.page.setFont(self.bold_font, 8)
        self.page.drawRightString(PAGE_WIDTH - LEFT, 27, f"{number} / {self.pages}")
        self.page.showPage()

    def heading(self, text, y, size=25):
        self.page.setFillColor(INK)
        self.page.setFont(self.title_font, size)
        self.page.drawString(LEFT, y, text)

    def table(self, rows, widths, y, size=8.6, row_height=None):
        style = ParagraphStyle("cell", fontName=self.text_font, fontSize=size,
                               leading=size+3, textColor=INK)
        values = [[Paragraph(str(value), style) for value in row] for row in rows]
        table = Table(values, colWidths=widths, rowHeights=row_height)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PANEL),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LINEBELOW", (0, 0), (-1, 0), .6, LINE),
            ("LINEBELOW", (0, 1), (-1, -1), .3, LINE),
        ]))
        _, height = table.wrap(CONTENT_WIDTH, 800)
        table.drawOn(self.page, LEFT, y-height)
        return y-height

    def panel(self, title, body, top, *, size=9., leading=12.):
        style = ParagraphStyle("panel", fontName=self.text_font, fontSize=size,
                               leading=leading, textColor=INK)
        paragraph = Paragraph(body, style)
        _, height = paragraph.wrap(CONTENT_WIDTH-24, 800)
        total = height+39
        bottom = top-total
        if bottom < 51:
            raise ValueError(f"Panel exceeds page: {title}, bottom={bottom:.1f}")
        self.page.setFillColor(PANEL)
        self.page.roundRect(LEFT, bottom, CONTENT_WIDTH, total, 6, fill=1, stroke=0)
        self.label(title, top-16, size=8.2, x=LEFT+12)
        paragraph.drawOn(self.page, LEFT+12, top-26-height)
        return bottom


def sig(value, digits=2):
    """Round to significant figures for prose; tables keep the same rule."""
    return f"{value:.{digits}g}" if abs(value) < 10**digits else f"{value:.0f}"


def build_preview(destination, fonts, setback, screen, benchmark, multi, author=""):
    p = TheoryPreview(destination, fonts, "Setback and shape control for soft neural interfaces", 2)
    window = setback["all_40_nominal_open_interval"]
    weakest = setback["all_40_maximin"]
    zero = setback["zero_setback_tips"]
    gaussian90 = next(r for r in setback["gaussian_tolerance_optima"]
                      if r["marginal_level"] == .9 and r["offset_sd_um"] == 0.)
    gaussian95 = next(r for r in setback["gaussian_tolerance_optima"]
                      if r["marginal_level"] == .95 and r["offset_sd_um"] == 0.)
    limits = {(r["free_axis"], r["fixed_yaw_bound_deg"], r["fixed_roll_bound_deg"]): r
              for r in setback["pose_tolerance_limits"]}
    offset_alone = limits[("offset", 0., 0.)]
    yaw_alone = limits[("yaw", None, 0.)]
    roll_alone = limits[("roll", 0., None)]
    offset_combined = limits[("offset", .1, 10.)]

    p.label("COMPUTATIONAL RESEARCH PREVIEW  /  VERSION 2", 758)
    p.heading("Setback and shape control", 721, 29)
    p.heading("for soft neural interfaces", 687, 29)
    p.label("Design rules for precurved endovascular probes, from geometry and mechanics", 662, color=MUTED, size=10)
    top = 642
    if author:
        p.label(author, 646, color=INK, size=9.5)
        top = 628
    y = p.text(
        f"Precurvature can only sort probes if the catheter stops at the right distance before the fork. "
        f"With the outlet at the fork, the tips of the two published designs (T, M) differ by only "
        f"{abs(zero['T_minus_M_um']):.1g} µm at the splitter. One closed form, D* = √[a(2R − a)] − d₀, says where "
        f"they separate. Applied to 40 re-digitized free shapes from Zhang et al. [1] in a stylized planar fork "
        f"(a = 50 µm, d₀ = 0.162 mm; not anatomical measurements), it gives the requirements below.",
        top, size=9.5, leading=13.)
    p.rule(y-10)
    p.section("01", f"A {window['upper_D_mm']-window['lower_D_mm']:.2f} mm setback window with a sub-degree pose budget", y-33)
    y = p.text(
        f"All 40 profiles separate (T above, M below the splitter) only for {window['lower_D_mm']:.2f} &lt; D &lt; "
        f"{window['upper_D_mm']:.2f} mm, and nowhere in that window does the worst profile clear the splitter by "
        f"more than {weakest['minimum_margin_um']:.1f} µm. The exit pose therefore sets the design: with every profile "
        f"required to pass, the outlet offset may err by ±{offset_alone['limit']:.1f} µm or the exit yaw by "
        f"±{yaw_alone['limit']:.2f}°. Treating scatter as Gaussian instead, each design keeps a 90% margin while the "
        f"yaw SD stays below {gaussian90['max_yaw_sd_deg']:.2f}° ({gaussian95['max_yaw_sd_deg']:.2f}° for 95% each).",
        y-47, size=9.3, leading=12.6)
    y = p.figure("setback_design/results/pose_tolerances.png", y-8, 182)
    y = p.text(
        "Left: exact free-arc margins (solid, mean curvature; dashed, limiting specimen). Right: largest common yaw SD "
        "for each design's Gaussian margin requirement.",
        y-4, size=7.9, leading=10.2, color=MUTED)
    y = p.table([
        ["Largest pose error that leaves a common window (all 40 profiles)", "Limit", "Window closes at"],
        ["Outlet offset alone", f"±{offset_alone['limit']:.1f} µm", f"D = {offset_alone['collapse_D_mm']:.2f} mm"],
        ["Exit yaw alone", f"±{yaw_alone['limit']:.2f}°", f"D = {yaw_alone['collapse_D_mm']:.2f} mm"],
        ["Roll alone (planar projection)", f"±{roll_alone['limit']:.0f}°", f"D = {roll_alone['collapse_D_mm']:.2f} mm"],
        ["Offset, with yaw ±0.1° and roll ±10°", f"±{offset_combined['limit']:.1f} µm",
         f"D = {offset_combined['collapse_D_mm']:.2f} mm"],
    ], [300, 100, CONTENT_WIDTH-400], y-8, size=8.4)
    p.panel("ASSUMPTIONS",
        "Planar, static, unloaded circular arcs up to the splitter station; roll enters only as a projected curvature. "
        "Curvature scatter is the S6 sample spread. Gaussian limits assume independent errors; two 90% margins only "
        "guarantee 80% jointly (two 95% margins guarantee 90%). These are requirements, not measured success rates, "
        "and no implantation count was used to fit any parameter.",
        y-12, size=8.4, leading=11.2)
    p.footer(1)

    mins = screen["magnetic_minimum_on_grid"]
    same = screen["magnetic_same_setback"]
    p.label("MECHANISM SCREENING", 758)
    p.heading("Magnetic steering and multi-stage routes", 727, 25)
    p.section("02", "Magnetic steering: match the curvature to the setback", 694)
    y = p.text(
        "A two-way command must cancel the passive bias and beat scatter: B = (|m₀| + zσ)/g, with g the tip "
        "displacement per mT of a 1 mm distal magnetic layer. The bias vanishes when the probe is precurved to its "
        "setback, R = Rmax(D) = (L² + a²)/2a, the inverse of the setback rule. Such a matched probe needs the least "
        f"field at every setback (a). At D = {same['setback_D_mm']:.2f} mm, passive precurvature alone sorts T from M "
        f"while yaw SD ≤ {same['passive_yaw_sd_limit_deg']:.2f}°; at that scatter a matched probe needs "
        f"{same['field_mT_at_passive_limit']['matched']:.0f} mT to go either way on command, against "
        f"{same['field_mT_at_passive_limit']['M']:.0f}–{same['field_mT_at_passive_limit']['straight']:.0f} mT for M, T "
        "or a straight probe (b).",
        680, size=9.0, leading=12.)
    y = p.figure("design_screening/results/magnetic_design.png", y-6, 186)
    rows = [["Design (E = 2 GPa, 90% per command)", "Least field (setback)",
             f"At D = {same['setback_D_mm']:.2f} mm, yaw SD {same['passive_yaw_sd_limit_deg']:.2f}°"]]
    for name, label in (("matched", "Matched, R = Rmax(D)"), ("T", "T"), ("M", "M"), ("straight", "Straight")):
        best = mins[f"{name}_2GPa"]
        note = "*" if best["minimum_limited_by"] else ""
        rows.append([label, f"{sig(best['symmetric_command_field_mT'])} mT ({best['setback_D_mm']:.2f} mm{note})",
                     f"{sig(same['field_mT_at_passive_limit'][name])} mT"])
    y = p.table(rows, [200, 160, CONTENT_WIDTH-360], y-6, size=8.2)
    y = p.text("Least-field column uses offset SD 10 µm and yaw SD 1.1° (uncalibrated). * Bounded by the nominal "
               "parent-wall check of this straight-channel geometry; real vessels set their own limit.",
               y-4, size=7.6, leading=9.8, color=MUTED)
    p.rule(y-9)
    p.section("03", "Multiple branch points with local clamp resets", y-31)
    alternate = multi["designs"]["alternate_3"]
    robust_um = alternate["robust"]["worst_margin_mm"]*1000
    nominal_um = alternate["nominal"]["worst_margin_mm"]*1000
    guard = multi["guard_noise_limits"]["alternate_3"]["robust"]
    same_dir = multi["guard_noise_limits"]["same_3"]["robust"]
    y = p.text(
        f"A linear program over piecewise curvature finds alternating three- and four-stage designs with a "
        f"{nominal_um:.0f} µm worst nominal margin. They keep a {multi['guard_mm']*1000:g} µm guard for common errors up "
        f"to ±{guard['curvature_scale_halfwidth']*100:.1f}% curvature, ±{guard['offset_halfwidth_um']:.1f} µm offset and "
        f"±{guard['yaw_halfwidth_deg']:.2f}° yaw (robust margin {robust_um:.1f} µm at ±10%, ±5 µm, ±0.5°); "
        f"same-direction routes tolerate {same_dir['scale']:.1f} times that box. Each stage resets the clamp, "
        "so feeding history and contact are not propagated.",
        y-45, size=8.9, leading=11.8)
    p.rule(y-9)
    p.section("04", "Swelling compensation and published-theory checks", y-31)
    y = p.text(
        "Once its stiffening is counted, a salt-swelling layer undoes a 7–19% curvature loss only in a narrow band: "
        "about 1–6 µm of a 1 MPa gel or 2.5–15 µm at 0.3 MPa. Thinner layers undershoot, thicker ones overshoot, and a "
        "10 MPa gel overshoots even at 1 µm. The loss range comes from a viscoelastic model with literature SU-8 "
        "relaxation, not a measurement. "
        f"Implementation checks: hard-magnetic elastica [2] (204 points, {benchmark['wang']['max_bvp_quadrature_y_difference']:.0e}), "
        f"Timoshenko bilayer [3] ({benchmark['timoshenko']['cases']} cases, {benchmark['timoshenko']['max_relative_difference']:.0e}), "
        f"free swelling [4] (λ = {benchmark['free_swelling']['stretch']:.4f} vs 3.215).",
        y-45, size=8.9, leading=11.8)
    if y < 106:
        raise ValueError(f"Second preview page overflows references: {y:.1f}")
    p.rule(99)
    p.text(
        '<link href="https://doi.org/10.1126/science.adh3916">[1] Zhang et al., Science (2023), SM pp. 2-3, 6-7, Fig. S6.</link><br/>'
        '<link href="https://doi.org/10.1016/j.jmps.2020.104045">[2] Wang et al., JMPS 142, 104045 (2020), Eqs. 33, 45-46; Fig. 7.</link><br/>'
        '<link href="https://doi.org/10.1364/JOSA.11.000233">[3] Timoshenko, JOSA 11, 233-255 (1925), Sec. 1.</link>  '
        '<link href="https://doi.org/10.1016/j.jmps.2007.11.010">[4] Hong et al., JMPS 56, 1779-1793 (2008), Eq. 32.</link>',
        89, size=7.3, leading=10.5, color=MUTED)
    p.footer(2)
    p.page.save()


def build_rules(destination, fonts, setback, author=""):
    p = TheoryPreview(destination, fonts, "Hand derivation: setback and uncertainty design rules", 1)
    p.label("ONE-PAGE DERIVATION  /  CONDITIONAL PLANAR DESIGN RULES", 758)
    if author:
        p.page.setFont(p.text_font, 8.5)
        p.page.setFillColor(MUTED)
        p.page.drawRightString(PAGE_WIDTH - LEFT, 758, author)
    p.heading("From a circular arc to a design window", 724, 25)
    y = p.text("Use consistent length units. Let L = D + d₀ be the axial outlet-to-splitter distance, "
               "a > 0 the splitter height, R = 1/κ the positive natural radius, and w the parent-channel half-width. "
               "The formulas describe an unloaded centerline before contact; a tip exactly at height a is assigned to neither branch.",
               704, size=9.2, leading=12.5)
    p.rule(y-10)
    p.section("01", "Solve the crossing without a small-slope approximation", y-32)
    y = p.text("For a centered, aligned outlet: y(L) = R - √(R² - L²). Setting y = a gives<br/>"
               "R² - L² = (R - a)²  ⇒  L² = a(2R - a)  ⇒  D* = √[a(2R - a)] - d₀.<br/>"
               "Require 0 &lt; a &lt; R, D ≥ 0 and L &lt; R. On this first-forward arc, y &gt; a iff D &gt; D*. "
               "A negative D* does not authorize negative physical setback.",
               y-46, size=9.4, leading=13.2)
    p.rule(y-9)
    p.section("02", "Invert the radius and retain the forward-domain bound", y-30)
    y = p.text("Rmax(D) = (L² + a²) / (2a). For L &gt; a &gt; 0, the upper-side interval is<br/>"
               "L &lt; R &lt; Rmax, not simply R &lt; Rmax. A tighter arc may turn before reaching x = L.<br/>"
               "Precurving to R = Rmax(D) zeroes the passive bias m₀, so a two-way magnetic command only has to beat "
               "scatter: B = zσ/g instead of (|m₀| + zσ)/g.<br/>"
               "For a = 0.050 mm and d₀ = 0.162 mm, Rmax at D = 0 / 0.5 / 1.0 mm is "
               "0.287 / 4.41 / 13.5 mm.",
               y-44, size=9.3, leading=12.9)
    p.rule(y-9)
    p.section("03", "Check the complete arc against the walls", y-30)
    y = p.text("For this repository's zero-pose linear transition walls and R &gt; w + a,<br/>"
               "Dwall = min{√(2Rw - w²), √[2R(w + a) - (w + a)²] - d₀}.<br/>"
               "Require D &lt; Dwall independently of the splitter condition. With pose errors, check the full "
               "upper and lower profiles, including wall corners and any interior extrema. A splitter/forward "
               "interval alone is not a wall-clearance certificate. Projected roll κ cosφ is a planar approximation.",
               y-44, size=9.3, leading=12.9)
    p.rule(y-9)
    p.section("04", "Use the first curvature moment for programmable shapes", y-30)
    y = p.text("Measure r backward from the tip. For small slopes at a fixed axial plane,<br/>"
               "y(L) ≈ e + L tanψ + ∫₀ᴸ r κeff(r) dr + ∫₀ᴸ r Mb(r)/EI(r) dr,   Mb(r) = ∫₀ʳ q(u) du.<br/>"
               "Uniform curvature contributes Mκ = κL²/2. Axial length replaces arc length only in this "
               "approximation. For multiple reset stages, each row has its own L, offset and target sign; "
               "no universal number-of-sign-changes rule follows.",
               y-44, size=9.2, leading=12.8)
    p.rule(y-9)
    p.section("05", "State the noise model before assigning a probability", y-30)
    y = p.text("Exact equal-margin point: m* = a(R<sub>M</sub> - R<sub>T</sub>)/(R<sub>M</sub> + R<sub>T</sub> - 2a); "
               "it does not depend on d₀.<br/>"
               "With zero roll and independent, linearized offset/yaw/curvature scatter,<br/>"
               "σy² = σe² + L²σψ² + (Mκ CVκ)², with yaw SD in radians.<br/>"
               "mT = κ̄T L²/2 - a;  mM = a - κ̄M L²/2. Require mi ≥ zp σy,i for each target. "
               "Without cross-design independence, P(T and M) ≥ 2p - 1: each 90% gives only an 80% lower "
               "bound; each 95% gives 90%. Gaussian assumptions and S6 sample SDs do not establish measured rates.",
               y-40, size=9.2, leading=12.8)
    window = setback["all_40_nominal_open_interval"]
    margin = setback["all_40_maximin"]["minimum_margin_um"]
    p.panel("A CHECKABLE RESULT, NOT A UNIVERSAL TOLERANCE",
            f"At a = 50 µm, all 40 included S6 profiles separate at zero pose error for "
            f"{window['lower_D_mm']:.3f} &lt; D &lt; {window['upper_D_mm']:.3f} mm. "
            f"The best worst-specimen margin is {margin:.2f} µm. Geometry, pose distribution, retained curvature "
            "and contact must be measured before applying this requirement to a device.", y-8,
            size=8.7, leading=11.4)
    p.footer(1)
    p.page.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--author", default="",
                        help='Optional byline for the copy you attach, e.g. "Name, University"; '
                             'the committed PDFs carry none')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setback = load_json("setback_design/results/summary.json")
    screen = load_json("design_screening/results/summary.json")
    benchmark = load_json("mechanics_benchmarks/results/benchmark_summary.json")
    multi = load_json("inverse_design/results/multistage_metrics.json")
    fonts = use_fonts(args.fonts)
    build_preview(args.output_dir / PREVIEW_NAME, fonts, setback, screen, benchmark, multi, args.author)
    build_rules(args.output_dir / RULES_NAME, fonts, setback, args.author)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()),
                      "outputs": {PREVIEW_NAME: 2, RULES_NAME: 1}}, indent=2))


if __name__ == "__main__":
    main()
