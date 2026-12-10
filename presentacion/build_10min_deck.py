"""Build a local English 10-minute PowerPoint from checked project artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentacion/AlzheimerScanAI_10min.pptx"
FIGURES = ROOT / "presentacion/figuras"
CHART = FIGURES / "result_metrics_10min.png"
SLIDE_W = 13.333
SLIDE_H = 7.5

NAVY = "14243A"
NAVY_2 = "203750"
TEAL = "168C8C"
BLUE = "337FA3"
ORANGE = "E8874A"
PALE_BLUE = "EAF2F8"
PALE_TEAL = "E7F4F2"
PALE_ORANGE = "FFF2E8"
BG = "F6F8FB"
WHITE = "FFFFFF"
TEXT = "243447"
MUTED = "64758A"
LINE = "D7DFE8"
GREEN = "2E8B69"


def color(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 18,
    fill: str = TEXT,
    bold: bool = False,
    font: str = "Aptos",
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    margin: float = 0.03,
):
    box = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(fill)
    return box


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    *,
    radius: bool = True,
    line: str | None = None,
    line_width: float = 0.8,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.color.rgb = color(line or fill)
    shape.line.width = Pt(line_width)
    if radius:
        shape.adjustments[0] = 0.12
    return shape


def add_circle(slide, x: float, y: float, d: float, fill: str):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.color.rgb = color(fill)
    return shape


def add_line(slide, x1: float, y1: float, x2: float, y2: float, fill: str = LINE):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1),
        Inches(y1),
        Inches(x2),
        Inches(y2),
    )
    line.line.color.rgb = color(fill)
    line.line.width = Pt(1.5)
    line.line.end_arrowhead = True
    return line


def set_background(slide, fill: str = BG):
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = color(fill)


def add_header(slide, section: str, title: str, subtitle: str = ""):
    add_text(slide, section.upper(), 0.55, 0.30, 8.0, 0.25, size=10, fill=TEAL, bold=True)
    add_text(slide, title, 0.55, 0.64, 12.2, 0.55, size=28, fill=NAVY, bold=True)
    if subtitle:
        add_text(slide, subtitle, 0.57, 1.24, 12.1, 0.38, size=13, fill=MUTED)


def add_footer(slide, index: int, timing: str, dark: bool = False):
    footer_color = "CBD5E1" if dark else MUTED
    line_color = "31465F" if dark else LINE
    add_line(slide, 0.55, 7.08, 12.78, 7.08, line_color)
    add_text(
        slide,
        "ALZHEIMER SCAN AI  ·  RESEARCH PROTOTYPE",
        0.58,
        7.15,
        8.5,
        0.2,
        size=8,
        fill=footer_color,
        bold=True,
    )
    add_text(
        slide,
        f"{timing}  ·  {index}/9",
        11.1,
        7.14,
        1.6,
        0.2,
        size=8,
        fill=footer_color,
        align=PP_ALIGN.RIGHT,
    )


def add_bullet(slide, text: str, x: float, y: float, w: float, *, size: float = 16, fill: str = TEXT):
    add_circle(slide, x, y + 0.11, 0.10, TEAL)
    add_text(slide, text, x + 0.22, y, w - 0.22, 0.55, size=size, fill=fill)


def make_metric_chart() -> None:
    splits = ["Validation\n(n=34)", "Test\n(n=34)"]
    sensitivity = [0.7143, 0.5714]
    specificity = [0.9000, 0.8500]
    auc = [0.7893, 0.7500]
    x = np.arange(2)
    width = 0.27
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.55, 1]}
    )
    fig.patch.set_facecolor("#FFFFFF")
    for axis in axes:
        axis.set_facecolor("#FFFFFF")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#CED7E2")
        axis.tick_params(colors="#45566B", labelsize=10)
        axis.grid(axis="y", color="#E6EBF1", linewidth=0.8, zorder=0)

    left = axes[0]
    bars_sens = left.bar(
        x - width / 2,
        sensitivity,
        width,
        label="Sensitivity",
        color=f"#{BLUE}",
        zorder=3,
    )
    bars_spec = left.bar(
        x + width / 2,
        specificity,
        width,
        label="Specificity",
        color=f"#{ORANGE}",
        zorder=3,
    )
    left.set_title("Threshold metrics", color=f"#{NAVY}", fontsize=14, fontweight="bold", pad=12)
    left.set_ylabel("Score", color=f"#{TEXT}", fontsize=11)
    left.set_ylim(0, 1.12)
    left.set_xticks(x, splits)
    left.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    left.bar_label(bars_sens, fmt="%.2f", padding=3, fontsize=9, color=f"#{TEXT}")
    left.bar_label(bars_spec, fmt="%.2f", padding=3, fontsize=9, color=f"#{TEXT}")

    right = axes[1]
    bars_auc = right.bar(
        x,
        auc,
        0.48,
        color=[f"#{TEAL}", f"#{GREEN}"],
        zorder=3,
    )
    right.set_title("ROC-AUC", color=f"#{NAVY}", fontsize=14, fontweight="bold", pad=12)
    right.set_ylim(0, 1.12)
    right.set_xticks(x, splits)
    right.bar_label(bars_auc, fmt="%.3f", padding=4, fontsize=11, color=f"#{TEXT}")
    fig.text(
        0.5,
        0.012,
        "Test evaluated once with the Validation-frozen checkpoint and threshold",
        ha="center",
        fontsize=9,
        color=f"#{MUTED}",
    )
    fig.tight_layout(rect=(0.02, 0.07, 0.98, 0.98), w_pad=2.3)
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    return slide


def add_number_card(slide, number: str, label: str, detail: str, x: float, y: float, w: float, accent: str):
    add_rect(slide, x, y, w, 1.45, WHITE, line=LINE)
    add_rect(slide, x, y, 0.10, 1.45, accent, radius=False)
    add_text(slide, number, x + 0.25, y + 0.15, w - 0.45, 0.55, size=30, fill=NAVY, bold=True)
    add_text(slide, label, x + 0.25, y + 0.72, w - 0.45, 0.30, size=14, fill=TEXT, bold=True)
    add_text(slide, detail, x + 0.25, y + 1.05, w - 0.45, 0.30, size=10, fill=MUTED)


def build_deck() -> Path:
    make_metric_chart()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    prs.core_properties.title = "AlzheimerScanAI — 10-minute presentation"
    prs.core_properties.subject = "3D research prototype with T1 MRI, Grad-CAM, and a local interface"
    prs.core_properties.author = "AlzheimerScanAI project"
    prs.core_properties.keywords = "OASIS-1, MRI, 3D ResNet18, CDR, Grad-CAM, research prototype"

    # 1. Opening
    slide = new_slide(prs)
    set_background(slide, NAVY)
    add_rect(slide, 0, 0, 0.18, SLIDE_H, TEAL, radius=False)
    add_text(slide, "ALZHEIMERSCANAI  ·  ACADEMIC PROJECT", 0.75, 0.65, 6.8, 0.35, size=11, fill="7BD0C5", bold=True)
    add_text(slide, "From a 3D MRI\nto an explainable output", 0.75, 1.35, 6.6, 1.7, size=34, fill=WHITE, bold=True)
    add_text(slide, "Exploratory CDR classification with 3D ResNet18, Grad-CAM, and a local interactive demo", 0.78, 3.32, 6.2, 0.95, size=19, fill="D7E2ED")
    add_text(slide, "OASIS-1  ·  226 eligible subjects  ·  internal evaluation", 0.8, 5.55, 6.3, 0.45, size=13, fill="A9BBCD", bold=True)
    gradcam = FIGURES / "gradcam/layer3/gradcam_validation_cdr_gt_0.png"
    add_rect(slide, 7.48, 1.40, 5.19, 2.82, "FFFFFF", radius=True, line="49627D", line_width=1.2)
    slide.shapes.add_picture(str(gradcam), Inches(7.54), Inches(1.46), width=Inches(5.07), height=Inches(2.70))
    add_text(slide, "3D GRAD-CAM · VALIDATION EXAMPLE", 7.60, 4.38, 5.0, 0.3, size=10, fill="A9BBCD", bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Short presentation · 10 min", 0.80, 6.58, 4.6, 0.3, size=12, fill="FFFFFF", bold=True)
    add_footer(slide, 1, "0:30", dark=True)

    # 2. Cohort and data problem
    slide = new_slide(prs)
    add_header(slide, "01 · Dataset", "From 416 subjects to 226 usable MRI scans", "OASIS-1 · baseline visit MR1 · unit of analysis: one person")
    add_number_card(slide, "416", "baseline subjects", "reference cohort", 0.65, 1.95, 3.72, BLUE)
    add_number_card(slide, "235", "with recorded CDR", "181 missing labels remain unknown", 4.80, 1.95, 3.72, ORANGE)
    add_number_card(slide, "226", "with CDR + local T1", "9 labeled subjects had no processed T1 available", 8.95, 1.95, 3.72, TEAL)
    add_line(slide, 4.38, 2.65, 4.72, 2.65, MUTED)
    add_line(slide, 8.53, 2.65, 8.87, 2.65, MUTED)
    add_text(slide, "Binary task", 0.75, 3.85, 2.0, 0.32, size=12, fill=TEAL, bold=True)
    add_rect(slide, 0.68, 4.30, 5.65, 1.25, PALE_BLUE, line="C9DDED")
    add_text(slide, "CDR = 0", 0.98, 4.51, 2.05, 0.38, size=23, fill=BLUE, bold=True)
    add_text(slide, "133 subjects", 3.75, 4.54, 2.05, 0.32, size=18, fill=TEXT, bold=True, align=PP_ALIGN.RIGHT)
    add_rect(slide, 6.68, 4.30, 5.65, 1.25, PALE_ORANGE, line="F2D1B4")
    add_text(slide, "CDR > 0", 6.98, 4.51, 2.05, 0.38, size=23, fill=ORANGE, bold=True)
    add_text(slide, "93 subjects", 9.75, 4.54, 2.05, 0.32, size=18, fill=TEXT, bold=True, align=PP_ALIGN.RIGHT)
    add_text(slide, "CDR > 0 groups scores 0.5, 1, and 2. The label describes impairment on the scale, not its cause.", 0.75, 5.95, 11.8, 0.45, size=14, fill=MUTED)
    add_text(slide, "Subject-level split: Train 158  ·  Validation 34  ·  Test 34", 0.75, 6.53, 11.8, 0.25, size=13, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 2, "1:15")

    # 3. Quality control and preprocessing
    slide = new_slide(prs)
    add_header(slide, "02 · Preparation", "The challenge was more than loading files", "MRI and mask quality checks before training")
    add_rect(slide, 0.65, 1.85, 4.55, 3.85, WHITE, line=LINE)
    add_text(slide, "Quality-control finding", 0.92, 2.12, 3.95, 0.45, size=18, fill=NAVY, bold=True)
    add_text(slide, "158 / 158", 0.92, 2.78, 3.95, 0.72, size=34, fill=ORANGE, bold=True)
    add_text(slide, "Training MRI scans had non-zero intensities outside the brain mask.", 0.95, 3.60, 3.78, 0.90, size=17, fill=TEXT)
    add_text(slide, "Mean share of out-of-mask voxels with signal: 18.21%.", 0.95, 4.75, 3.78, 0.55, size=13, fill=MUTED)
    add_rect(slide, 5.55, 1.85, 7.1, 3.85, WHITE, line=LINE)
    add_text(slide, "Applied pipeline", 5.88, 2.12, 6.2, 0.42, size=18, fill=NAVY, bold=True)
    steps = [
        ("T1 + brainmask", "check orientation and alignment"),
        ("Explicit mask", "brainmask > 0; set background to zero"),
        ("zscore_clip", "P1/P99 and statistics fitted on Train only"),
        ("3D tensor", "resize to 64 × 64 × 64"),
    ]
    for i, (head, detail) in enumerate(steps):
        y = 2.78 + i * 0.62
        add_circle(slide, 5.92, y + 0.02, 0.30, TEAL if i < 3 else BLUE)
        add_text(slide, str(i + 1), 5.92, y + 0.055, 0.30, 0.20, size=10, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, head, 6.38, y, 2.05, 0.25, size=14, fill=TEXT, bold=True)
        add_text(slide, detail, 8.46, y, 3.75, 0.35, size=12, fill=MUTED)
    add_rect(slide, 0.70, 6.05, 11.95, 0.56, PALE_TEAL, line="B9DBD4")
    add_text(slide, "Leakage control: percentiles, mean, and standard deviation are fitted on Train and reused unchanged on Validation/Test.", 0.92, 6.20, 11.50, 0.22, size=13, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 3, "1:10")

    # 4. Model and selection
    slide = new_slide(prs)
    add_header(slide, "03 · Model", "A 3D classifier with frozen evaluation decisions", "The three slices are visual checks; the network receives the full volume")
    pipeline_y = 2.03
    node_x = [0.8, 3.62, 6.48, 9.34]
    node_w = 2.15
    items = [
        ("T1 MRI", "64³ voxels", PALE_BLUE, BLUE),
        ("3D ResNet18", "MONAI · 1 logit", "F0ECFA", "7856A8"),
        ("Score", "raw sigmoid", PALE_ORANGE, ORANGE),
        ("Threshold", "0.4215 · Validation", PALE_TEAL, TEAL),
    ]
    for i, (heading, detail, fill, accent) in enumerate(items):
        add_rect(slide, node_x[i], pipeline_y, node_w, 1.25, fill, line=accent)
        add_text(slide, heading, node_x[i] + 0.15, pipeline_y + 0.22, node_w - 0.3, 0.32, size=17, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, detail, node_x[i] + 0.12, pipeline_y + 0.69, node_w - 0.24, 0.28, size=12, fill=MUTED, align=PP_ALIGN.CENTER)
        if i < len(items) - 1:
            add_line(slide, node_x[i] + node_w + 0.15, pipeline_y + 0.62, node_x[i + 1] - 0.15, pipeline_y + 0.62, MUTED)
    add_rect(slide, 0.78, 3.82, 5.78, 2.25, WHITE, line=LINE)
    add_text(slide, "Selection process", 1.05, 4.08, 4.8, 0.36, size=17, fill=NAVY, bold=True)
    add_bullet(slide, "3-fold StratifiedGroupKFold by participant, within Train only.", 1.08, 4.65, 5.15, size=13)
    add_bullet(slide, "3D ResNet18 prioritized after controlled architecture and seed probes.", 1.08, 5.20, 5.15, size=13)
    add_rect(slide, 6.82, 3.82, 5.72, 2.25, WHITE, line=LINE)
    add_text(slide, "Frozen decisions", 7.10, 4.08, 4.8, 0.36, size=17, fill=NAVY, bold=True)
    add_bullet(slide, "Checkpoint selected by Validation ROC-AUC: 0.7893.", 7.13, 4.65, 4.95, size=13)
    add_bullet(slide, "Threshold 0.4215: maximizes Youden J on Validation.", 7.13, 5.20, 4.95, size=13)
    add_text(slide, "Empirical choice for this cohort and setup; it does not establish ResNet18 as universally superior.", 0.85, 6.45, 11.7, 0.30, size=12, fill=MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, 4, "1:20")

    # 5. Evaluation
    slide = new_slide(prs)
    add_header(slide, "04 · Results", "Internal evaluation: explore the signal, avoid overclaiming", "Validation selects; Test is evaluated once with frozen decisions")
    slide.shapes.add_picture(str(CHART), Inches(0.65), Inches(1.85), width=Inches(8.15))
    add_rect(slide, 9.05, 2.00, 3.55, 3.35, WHITE, line=LINE)
    add_text(slide, "TEST · n = 34", 9.35, 2.28, 2.95, 0.30, size=12, fill=TEAL, bold=True)
    add_text(slide, "25 / 34", 9.35, 2.78, 2.95, 0.55, size=28, fill=NAVY, bold=True)
    add_text(slide, "correct at fixed threshold", 9.37, 3.34, 2.90, 0.32, size=13, fill=MUTED)
    add_text(slide, "8 TP · 17 TN\n3 FP · 6 FN", 9.37, 3.94, 2.90, 0.77, size=19, fill=TEXT, bold=True)
    add_text(slide, "Test has been used; do not retune the threshold on these cases.", 9.37, 4.86, 2.90, 0.42, size=11, fill=ORANGE, bold=True)
    add_text(slide, "Small sample: sensitivity and AUC have considerable uncertainty.", 0.92, 6.15, 11.8, 0.38, size=14, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 5, "1:00")

    # 6. Grad-CAM
    slide = new_slide(prs)
    add_header(slide, "05 · Interpretability", "Grad-CAM shows saliency, not a lesion", "layer3 · same output class · two Validation examples")
    image_a = FIGURES / "gradcam/layer3/gradcam_validation_cdr_0.png"
    image_b = FIGURES / "gradcam/layer3/gradcam_validation_cdr_gt_0.png"
    slide.shapes.add_picture(str(image_a), Inches(0.55), Inches(1.85), width=Inches(6.10), height=Inches(3.28))
    slide.shapes.add_picture(str(image_b), Inches(6.72), Inches(1.85), width=Inches(6.10), height=Inches(3.28))
    add_rect(slide, 0.73, 5.38, 5.72, 0.70, WHITE, line=LINE)
    add_text(slide, "True CDR 0 → predicted CDR > 0 · score 0.4976", 0.90, 5.56, 5.36, 0.28, size=13, fill=TEXT, bold=True, align=PP_ALIGN.CENTER)
    add_rect(slide, 6.90, 5.38, 5.72, 0.70, WHITE, line=LINE)
    add_text(slide, "True CDR > 0 → predicted CDR > 0 · score 0.9597", 7.05, 5.56, 5.42, 0.28, size=13, fill=TEXT, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "The left example is a false positive. Interpolation aids viewing but adds no detail or validated anatomical localization.", 0.85, 6.35, 11.7, 0.40, size=12, fill=MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, 6, "1:05")

    # 7. Interface
    slide = new_slide(prs)
    add_header(slide, "06 · Interface", "From a volume to a natural-language explanation", "Local MRI inference and Grad-CAM; optional Ollama chat about the result")
    workflow = [
        ("1", "Input", "Test subject\nT1 + mask\noptional aseg", PALE_BLUE, BLUE),
        ("2", "3D inference", "ResNet18\nzscore_clip\nfixed threshold", "F0ECFA", "7856A8"),
        ("3", "Visual explanation", "Grad-CAM layer3\naseg contours\nROI summary", PALE_TEAL, TEAL),
        ("4", "Local chat", "result + text\nno MRI or IDs\ncurated sources", PALE_ORANGE, ORANGE),
    ]
    start_x = 0.62
    gap = 0.40
    card_w = 2.72
    for i, (num, heading, detail, fill, accent) in enumerate(workflow):
        x = start_x + i * (card_w + gap)
        add_rect(slide, x, 2.05, card_w, 2.45, fill, line=accent)
        add_circle(slide, x + 0.18, 2.25, 0.48, accent)
        add_text(slide, num, x + 0.18, 2.37, 0.48, 0.20, size=13, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, heading, x + 0.80, 2.28, 1.72, 0.35, size=16, fill=NAVY, bold=True)
        add_text(slide, detail, x + 0.25, 3.00, card_w - 0.50, 1.0, size=15, fill=TEXT, align=PP_ALIGN.CENTER)
        if i < len(workflow) - 1:
            add_line(slide, x + card_w + 0.06, 3.26, x + card_w + gap - 0.08, 3.26, MUTED)
    add_rect(slide, 0.75, 5.05, 11.82, 1.16, NAVY, line=NAVY)
    add_text(slide, "Demo question", 1.03, 5.28, 2.2, 0.28, size=11, fill="7BD0C5", bold=True)
    add_text(slide, "“Why did the model assign this class? Compare the score with the threshold and explain what the result cannot tell us.”", 3.00, 5.22, 9.1, 0.60, size=15, fill=WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, "Segmentation provides anatomical context; mean Grad-CAM by structure is descriptive, not a measure of impairment.", 0.92, 6.48, 11.5, 0.28, size=11, fill=MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, 7, "0:55")

    # 8. Live demo cues
    slide = new_slide(prs)
    add_header(slide, "07 · Live demo", "Live: one MRI, one prediction, one question", "Show the workflow; do not treat one run as an evaluation")
    demo_steps = [
        ("01", "Select", "Live 3D MRI inference\nTest subject #1 or manual upload"),
        ("02", "Run", "Run 3D prediction\n+ Grad-CAM"),
        ("03", "Inspect", "Score vs threshold\nGrad-CAM + aseg contours"),
        ("04", "Ask", "Enable Local LLM\nask a contextual question"),
    ]
    for i, (num, heading, detail) in enumerate(demo_steps):
        y = 1.88 + i * 0.98
        add_circle(slide, 0.92, y, 0.56, TEAL if i < 3 else ORANGE)
        add_text(slide, num, 0.92, y + 0.16, 0.56, 0.20, size=11, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, heading, 1.75, y + 0.01, 2.0, 0.31, size=17, fill=NAVY, bold=True)
        add_text(slide, detail, 4.00, y + 0.01, 4.1, 0.55, size=14, fill=TEXT)
    add_rect(slide, 8.65, 2.02, 3.95, 3.55, WHITE, line=LINE)
    add_text(slide, "Suggested questions", 8.95, 2.32, 3.35, 0.34, size=17, fill=NAVY, bold=True)
    prompts = [
        "Why this class?",
        "How does the score compare with the threshold?",
        "What does the regional summary mean?",
        "What remains unknown?",
    ]
    for i, prompt in enumerate(prompts):
        add_bullet(slide, prompt, 9.00, 2.98 + i * 0.53, 3.2, size=12)
    add_text(slide, "Full list: demo/demo_questions.txt", 8.98, 5.05, 3.35, 0.30, size=10, fill=MUTED)
    add_rect(slide, 0.83, 6.10, 11.75, 0.48, PALE_ORANGE, line="F1D2B9")
    add_text(slide, "Before presenting: mount Test data, start Ollama, and confirm qwen2.5:3b is available.", 1.05, 6.22, 11.3, 0.23, size=12, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 8, "1:45")

    # 9. Takeaways
    slide = new_slide(prs)
    add_header(slide, "08 · Takeaways", "What is done and what remains", "A reproducible, demonstrable prototype; still exploratory research")
    add_rect(slide, 0.72, 1.93, 5.72, 3.76, WHITE, line=LINE)
    add_text(slide, "COMPLETED", 1.02, 2.22, 4.8, 0.36, size=13, fill=TEAL, bold=True)
    add_bullet(slide, "3D pipeline with subject-level splits and Train-only normalization.", 1.04, 2.86, 4.95, size=14)
    add_bullet(slide, "3D ResNet18, internal evaluation, and frozen threshold.", 1.04, 3.68, 4.95, size=14)
    add_bullet(slide, "Local demo with Grad-CAM, optional segmentation, and chatbot.", 1.04, 4.50, 4.95, size=14)
    add_rect(slide, 6.85, 1.93, 5.72, 3.76, WHITE, line=LINE)
    add_text(slide, "NEXT", 7.15, 2.22, 4.8, 0.36, size=13, fill=ORANGE, bold=True)
    add_bullet(slide, "Systematically test chatbot quality and safety.", 7.17, 2.86, 4.95, size=14)
    add_bullet(slide, "Expand cohorts and quantify uncertainty.", 7.17, 3.68, 4.95, size=14)
    add_bullet(slide, "Validate outside OASIS-1 before generalizing.", 7.17, 4.50, 4.95, size=14)
    add_rect(slide, 0.82, 6.00, 11.66, 0.65, NAVY, line=NAVY)
    add_text(slide, "“One 3D MRI, a reviewable prediction, and an explanation with clear limits.”", 1.02, 6.17, 11.28, 0.28, size=17, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 9, "0:40")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build_deck())
