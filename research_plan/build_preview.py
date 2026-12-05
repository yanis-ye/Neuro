"""Render the two-page English preview after running the three studies."""

import argparse
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAGE_WIDTH, PAGE_HEIGHT = letter
LEFT = 43
CONTENT_WIDTH = PAGE_WIDTH - 2 * LEFT
INK = HexColor("#19303D")
ACCENT = HexColor("#1E6B68")
MUTED = HexColor("#52636E")
LINE = HexColor("#D7E2E5")
PANEL = HexColor("#EFF6F5")


def use_fonts(folder):
    files = {"Title": "georgia.ttf", "Text": "arial.ttf", "TextBold": "arialbd.ttf"}
    if all((folder / filename).is_file() for filename in files.values()):
        for name, filename in files.items():
            pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
        return "Title", "Text", "TextBold"
    return "Times-Roman", "Helvetica", "Helvetica-Bold"


class Preview:
    def __init__(self, destination, fonts):
        self.page = canvas.Canvas(str(destination), pagesize=letter, pageCompression=1)
        self.page.setTitle("Mechanically programmed soft neural interfaces")
        self.page.setSubject("Preliminary planar computations and model checks")
        self.title_font, self.text_font, self.bold_font = fonts

    def label(self, value, y, *, color=ACCENT, size=9, x=LEFT):
        self.page.setFont(self.bold_font, size)
        self.page.setFillColor(color)
        self.page.drawString(x, y, value)

    def text(self, value, y, *, size=10, leading=14, color=INK, x=LEFT, width=CONTENT_WIDTH):
        style = ParagraphStyle("preview", fontName=self.text_font, fontSize=size,
                               leading=leading, textColor=color, splitLongWords=False)
        paragraph = Paragraph(value, style)
        _, height = paragraph.wrap(width, PAGE_HEIGHT)
        paragraph.drawOn(self.page, x, y - height)
        return y - height

    def rule(self, y):
        self.page.setStrokeColor(LINE)
        self.page.line(LEFT, y, PAGE_WIDTH - LEFT, y)

    def section(self, number, title, y):
        self.label(number, y, size=10)
        self.label(title, y, size=15, color=INK, x=LEFT + 27)

    def figure(self, location, top, max_height):
        image = ImageReader(str(ROOT / location))
        pixels_w, pixels_h = image.getSize()
        scale = min(CONTENT_WIDTH / pixels_w, max_height / pixels_h)
        width, height = pixels_w * scale, pixels_h * scale
        y = top - height
        self.page.drawImage(image, LEFT + (CONTENT_WIDTH - width) / 2, y, width, height, mask="auto")
        return y

    def footer(self, number):
        self.rule(43)
        self.label("NEURO  /  COMPUTATIONAL RESEARCH PREVIEW", 27, color=MUTED, size=7.4)
        self.page.setFont(self.bold_font, 8)
        self.page.drawRightString(PAGE_WIDTH - LEFT, 27, f"{number} / 2")
        self.page.showPage()


def draw_preview(preview):
    preview.label("COMPUTATIONAL RESEARCH PREVIEW  /  05 DECEMBER 2026", 758)
    page = preview.page
    page.setFont(preview.title_font, 31)
    page.setFillColor(INK)
    page.drawString(LEFT, 718, "Mechanically programmed")
    page.drawString(LEFT, 682, "soft neural interfaces")
    preview.label("From passive curvature to steering at a vessel bifurcation", 653, color=MUTED, size=12)
    y = preview.text(
        "A previously reported micro-endovascular probe used precurvature to reach selected rodent vessel "
        "branches [1]. Re-digitizing 40 free shapes gave radii of 8.82 ± 1.03 mm and 18.10 ± 4.46 mm "
        "for the 25 µm and 75 µm designs (mean ± sample SD). In a centered planar scenario, a splitter "
        "0.162 mm downstream and 50 µm off axis leaves less than 1 µm between the two free shapes at the splitter. "
        "This motivates redistributing curvature along the probe and adding a local moment or time-dependent curvature.", 624)
    preview.rule(y - 14)
    y -= 39
    preview.section("01", "A sign-change rule for alternating branches", y)
    y = preview.text(
        "In a stylized planar tree whose target turns up at the first fork and down at the second, the tip's lateral "
        "position at each splitter is, to first order, the first moment of the intrinsic curvature over the free length. "
        "A five-segment CMA-ES search converged to the curvature bound with one sign change, and a two-parameter profile "
        "reproduces it: maximum curvature over the distal 1.50-1.84 mm, reversed beyond, reaches the target in 97.5% of "
        "32,768 screened poses (CMA-ES 97.4%). Beyond 1.86 mm, a limit set in closed form by the second splitter, the "
        "second stage fails. Once the first fork is passed the second always succeeds, so the rate is set by how far the "
        "curvature bound exceeds the outlet-pose scatter: 92.8% at the mean curvature of the 25 µm design. Contact solves "
        "on 56 independent poses agreed with the fast rule in every case.",
        y - 12, size=9.6, leading=12.8)
    y = preview.figure("inverse_design/results/switch_rule.png", y - 10, 206)
    y = preview.text(
        "Fig. 1. (A) Two-stage geometry with a contact-solved route for the CMA-ES profile; shading marks the "
        "closed-form window in which the sign change leaves the first stage untouched. (B) Fast-screen target fraction "
        "versus the sign-change position at the S6 curvature bound; the dashed curve re-reads the second stage along the "
        "inclined guide, which moves the upper edge from 1.86 to 1.99 mm. (C) Best fraction versus the curvature bound. "
        "Pose noise is an uncalibrated scenario, so the fractions compare designs rather than predict success.",
        y - 7, size=8.0, leading=10.6, color=MUTED)
    panel_top = min(170, y - 18)
    page.setFillColor(PANEL)
    page.roundRect(LEFT, panel_top - 70, CONTENT_WIDTH, 70, 7, fill=1, stroke=0)
    preview.label("VALIDATION SCOPE", panel_top - 17, size=8.2, x=LEFT + 12)
    preview.text(
        "The three studies use planar, quasi-static geometries. The tenfold static-water experiment awaits "
        "calibration data. Branch outcomes and material performance are computational predictions.",
        panel_top - 24, size=9.3, leading=12.5, x=LEFT + 12, width=CONTENT_WIDTH - 24)
    if panel_top - 70 < 49:
        raise ValueError("First-page content exceeds the available space")
    preview.footer(1)

    preview.label("CHANGING THE SHAPE AT RELEASE", 756)
    preview.section("02", "Magnetic torque at the distal segment", 724)
    y = preview.text(
        "At 20 mT the leading-order T-probe calculation gives about 1.14° of added tip rotation over a 1 mm span "
        "and 0.03° over 0.162 mm. At the centered outlet the passive T tip misses the splitter by 49 µm, so the field "
        "has little effect there. The sweep also tests near-threshold poses. Magnetic steering has experimental precedent [2].", 711,
        size=9.5, leading=12.3)
    y = preview.figure("magnetic_selection/results/magnetic_branching.png", y - 7, 202)
    y = preview.text(
        "Fig. 2. Branch margin across setback and field strength for the two radii, with the programmed and uniform "
        "magnetization comparison. The phase boundary is conditional on the specified outlet pose.",
        y - 5, size=8.1, leading=10.7, color=MUTED)
    preview.rule(y - 9)
    y -= 29
    preview.section("03", "Curvature that develops after release", y)
    y = preview.text(
        "A free-swelling polymer model [3] supplies the initial and final strains, which enter a bonded-bilayer "
        "force and moment balance. One-face cooperative diffusion [4] and local exposure time set the curvature "
        "along the advancing strip. A centered equilibrium arc must reach the splitter plane at a radius no larger than "
        "0.287 mm. The transferred PVA scenario yields a radius of 22.1 mm for a 10 µm, 1 MPa gel on 10 µm SU-8.",
        y - 12, size=9.5, leading=12.3)
    y = preview.figure("swelling_shape/results/swelling_overview.png", y - 7, 170)
    y = preview.text(
        "Fig. 3. Geometric crossing margin in the diffusion-to-transit ratio and equilibrium radius, with the "
        "curvature development after exposure. Material-transfer estimates are screening computations.",
        y - 5, size=8.1, leading=10.7, color=MUTED)
    if y < 91:
        raise ValueError("Second-page content exceeds the available space")
    preview.rule(83)
    preview.text(
        '<link href="https://doi.org/10.1126/science.adh3916">[1] Zhang et al., Science (2023)</link> · '
        '<link href="https://doi.org/10.1038/s41467-020-20195-z">[2] Pancaldi et al., Nature Communications (2020)</link><br/>'
        '<link href="https://doi.org/10.1063/1.1723792">[3] Flory and Rehner, J. Chem. Phys. (1943)</link> · '
        '<link href="https://doi.org/10.1063/1.437602">[4] Tanaka and Fillmore, J. Chem. Phys. (1979)</link>',
        74, size=7.5, leading=10, color=MUTED)
    preview.footer(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "Neuro_Research_Preview_2026-12-05.pdf")
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    preview = Preview(args.out, use_fonts(args.fonts))
    draw_preview(preview)
    preview.page.save()


if __name__ == "__main__":
    main()
