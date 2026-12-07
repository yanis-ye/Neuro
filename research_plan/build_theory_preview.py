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


def build_preview(destination, fonts, setback, screen, benchmark, multi):
    p = TheoryPreview(destination, fonts, "Setback and shape control for soft neural interfaces", 2)
    window = setback["all_40_nominal_open_interval"]
    weakest = setback["all_40_maximin"]
    representative = setback["conventions"]["radius_of_mean_curvature_mm_a0.05"]["exact"]
    bounded = load_csv("setback_design/results/bounded_pose_intervals.csv")
    selected_box = next(r for r in bounded if float(r["offset_bound_um"]) == 2.)
    gaussian90 = next(r for r in setback["gaussian_tolerance_optima"]
                      if r["marginal_level"] == .9 and r["offset_sd_um"] == 0.)
    gaussian95 = next(r for r in setback["gaussian_tolerance_optima"]
                      if r["marginal_level"] == .95 and r["offset_sd_um"] == 0.)

    p.label("COMPUTATIONAL RESEARCH PREVIEW  /  VERSION 2", 758)
    p.heading("Setback and shape control", 721, 29)
    p.heading("for soft neural interfaces", 687, 29)
    p.label("Design requirements from geometry, mechanics and explicit uncertainty", 662, color=MUTED, size=10)
    y = p.text(
        "This study reuses 40 digitized free-shape profiles from Zhang et al. [1] to ask how outlet position "
        "and curvature can separate two planar targets. The offset a = 50 µm and axial fork distance d₀ = 0.162 mm "
        "define a stylized geometry. They are not measured anatomical offsets, and implantation counts are not used to fit them.",
        642, size=9.5, leading=13.)
    p.rule(y-11)
    p.section("01", "Setback windows under pose uncertainty", y-34)
    y = p.text(
        f"Using mean curvature, equal target margins occur at D = {representative['setback_mm']:.6f} mm "
        f"with a {representative['minimum_margin_um']:.2f} µm minimum margin. Requiring every included T profile "
        f"above and every M profile below the splitter narrows the nominal interval to "
        f"({window['lower_D_mm']:.6f}, {window['upper_D_mm']:.6f}) mm. Its best worst-specimen margin is only "
        f"{weakest['minimum_margin_um']:.3f} µm at D = {weakest['setback_mm']:.6f} mm.",
        y-48, size=9.3, leading=12.6)
    y = p.figure("setback_design/results/pose_tolerances.png", y-8, 191)
    y = p.text(
        "Exact free-arc margins and separate conditional Gaussian requirements. Dashed margin curves use the limiting "
        "included specimens. The Gaussian calculation assumes independent offset, yaw and curvature errors, with zero roll.",
        y-5, size=8., leading=10.5, color=MUTED)
    y = p.table([
        ["Deterministic pose box (all 40 specimens)", "Permitted D (mm)"],
        ["Zero offset, yaw and roll", f"({window['lower_D_mm']:.6f}, {window['upper_D_mm']:.6f})"],
        ["Offset ±2 µm; yaw ±0.1°; roll ±10°",
         f"({float(selected_box['lower_D_mm']):.6f}, {float(selected_box['upper_D_mm']):.6f})"],
        ["Offset ±5 µm; yaw ±0.1°; roll ±10°", "Empty: no common guarantee"],
    ], [340, CONTENT_WIDTH-340], y-10, size=8.5)
    p.panel("HOW TO READ THESE TOLERANCES",
        f"With zero offset SD, the largest common yaw SD is {gaussian90['max_yaw_sd_deg']:.3f}° for each design's "
        f"90% linear margin requirement, or {gaussian95['max_yaw_sd_deg']:.3f}° for each 95% requirement. "
        "The latter gives a joint lower bound of 90% by Bonferroni, conditional on the assumed model. "
        "These are requirements, not measured success rates or a population guarantee for future probes.",
        y-13, size=8.8, leading=11.7)
    p.footer(1)

    p.label("MECHANISM SCREENING AND VERIFICATION", 758)
    p.heading("Mechanisms and numerical verification", 727, 25)
    p.section("02", "Magnetic commands and swelling compensation", 694)
    y = p.text("A symmetric field must overcome both passive bias and scatter: B = (|m₀| + zσ) / g. "
               "Here g is a first-order displacement gain, with a 1 mm distal magnetic coating. "
               "The grid minima below target each command's conditional 90% margin, with nominal wall and 20° checks.",
               680, size=9.0, leading=12.)
    rows = [["Profile", "Setback D", "Field, E = 2 GPa", "Field, E = 3 GPa"]]
    for name in ("T", "M"):
        a = screen["magnetic_minimum_on_grid"][f"{name}_2GPa"]
        b = screen["magnetic_minimum_on_grid"][f"{name}_3GPa"]
        rows.append([name, f"{a['setback_D_mm']:.2f} mm",
                     f"±{a['symmetric_command_field_mT']:.2f} mT", f"±{b['symmetric_command_field_mT']:.2f} mT"])
    y = p.table(rows, [70, 110, 173, CONTENT_WIDTH-353], y-8, size=8.5)
    nonlinear = load_csv("design_screening/results/magnetic_nominal_nonlinear_check.csv")
    straight = next(r for r in nonlinear if r["design"] == "straight"
                    and int(r["segments"]) == 64 and int(r["command_sign"]) == 1)
    deficit = float(straight["formal_required_margin_um"])-float(straight["signed_margin_um"])
    y = p.text(
        f"Fixed-station nonlinear solves converge at 32/64 cells, but the straight-profile positive command falls "
        f"{deficit:.3f} µm below its formal margin at 64 cells. Nominal checks do not propagate pose uncertainty. "
        f"A separate bilayer scan finds {screen['equilibrium_candidate_count']} of {screen['compensation_cases']:,} "
        "assumed combinations within ±2% of the target equilibrium curvature after coating stiffening. "
        "The 7-19% loss, transferred PVA strain, wet moduli and diffusion coefficient are scenarios. "
        "Transient entry into the ±2% band is not stable restoration; local material age is not whole-tip recovery.",
        y-10, size=8.8, leading=11.7)
    p.rule(y-10)
    p.section("03", "Multiple targets with explicit local clamp resets", y-33)
    alternate = multi["designs"]["alternate_3"]
    robust_um = alternate["robust"]["worst_margin_mm"]*1000
    nominal_um = alternate["nominal"]["worst_margin_mm"]*1000
    y = p.text(
        f"For synthetic alternating three- and four-stage targets, the nominal optimum has a {nominal_um:.3f} µm "
        f"worst margin. Common bounds of ±10% curvature scale, ±5 µm offset and ±0.5° yaw reduce it to "
        f"{robust_um:.3f} µm, below the preset {multi['guard_mm']*1000:g} µm guard. Each stage resets the clamp: "
        "prior contact and feeding history are not propagated. Nominal and critical-corner local rod checks "
        "test these assumptions, not continuous navigation through a vessel tree. Shared noise correlates "
        "stages, so products of marginal probabilities do not give route probability.",
        y-47, size=8.9, leading=11.8)
    p.rule(y-10)
    p.section("04", "Independent checks against published theory", y-33)
    wang, timo, gel = benchmark["wang"], benchmark["timoshenko"], benchmark["free_swelling"]
    y = p.table([
        ["Published reference", "Reproduced quantity and numerical check"],
        ["Wang et al. [2], Fig. 7", f"204 dimensionless elastica points; BVP versus first-integral quadrature: "
         f"max |Δ(y/L)| = {wang['max_bvp_quadrature_y_difference']:.2g}. 32-to-64 rod refinement reduces all five checked errors."],
        ["Timoshenko [3], Sec. 1", f"{timo['cases']} unequal bilayers and both mismatch signs; "
         f"closed form versus laminate balance: max relative difference {timo['max_relative_difference']:.2g}."],
        ["Hong et al. [4], Eq. 32", f"Free-swelling stretch {gel['stretch']:.6f} versus published 3.215; "
         "energy stationarity, a positive second derivative and independent minimization agree."],
    ], [151, CONTENT_WIDTH-151], y-45, size=8.2)
    y = p.text("These checks verify theory implementation. They do not validate experimental branch choice, "
               "salt response, thin-film manufacture or compatible device materials. Wang's field-to-load "
               "conversion is internally inconsistent, so the benchmark uses η = MB/G directly.",
               y-9, size=8.1, leading=10.6, color=MUTED)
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


def build_rules(destination, fonts, setback):
    p = TheoryPreview(destination, fonts, "Hand derivation: setback and uncertainty design rules", 1)
    p.label("ONE-PAGE DERIVATION  /  CONDITIONAL PLANAR DESIGN RULES", 758)
    p.heading("From a circular arc to a design window", 724, 25)
    y = p.text("Use consistent length units. Let L = D + d₀ be the axial outlet-to-splitter distance, "
               "a > 0 the splitter height, R = 1/κ the positive natural radius, and w the parent-channel half-width. "
               "The formulas describe an unloaded centerline before contact; equality is unclassified.",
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
               "For a = 0.050 mm and d₀ = 0.162 mm, Rmax at D = 0 / 0.5 / 1.0 mm is "
               "0.28744 / 4.40744 / 13.52744 mm.",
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
    y = p.text("With zero roll and independent, linearized offset/yaw/curvature scatter,<br/>"
               "σy² = σe² + L²σψ² + (Mκ CVκ)², with yaw SD in radians.<br/>"
               "mT = κ̄T L²/2 - a;  mM = a - κ̄M L²/2. Require mi ≥ zp σy,i for each target. "
               "Without cross-design independence, P(T and M) ≥ 2p - 1: each 90% gives only an 80% lower "
               "bound; each 95% gives 90%. Gaussian assumptions and S6 sample SDs do not establish measured rates.",
               y-44, size=9.2, leading=12.8)
    window = setback["all_40_nominal_open_interval"]
    margin = setback["all_40_maximin"]["minimum_margin_um"]
    p.panel("A CHECKABLE RESULT, NOT A UNIVERSAL TOLERANCE",
            f"At a = 50 µm, all 40 included S6 profiles separate at zero pose error for "
            f"{window['lower_D_mm']:.6f} &lt; D &lt; {window['upper_D_mm']:.6f} mm. "
            f"The best worst-specimen margin is {margin:.3f} µm. Geometry, pose distribution, retained curvature "
            "and contact must be measured before applying this requirement to a device.", y-12,
            size=8.7, leading=11.4)
    p.footer(1)
    p.page.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setback = load_json("setback_design/results/summary.json")
    screen = load_json("design_screening/results/summary.json")
    benchmark = load_json("mechanics_benchmarks/results/benchmark_summary.json")
    multi = load_json("inverse_design/results/multistage_metrics.json")
    fonts = use_fonts(args.fonts)
    build_preview(args.output_dir / PREVIEW_NAME, fonts, setback, screen, benchmark, multi)
    build_rules(args.output_dir / RULES_NAME, fonts, setback)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()),
                      "outputs": {PREVIEW_NAME: 2, RULES_NAME: 1}}, indent=2))


if __name__ == "__main__":
    main()
