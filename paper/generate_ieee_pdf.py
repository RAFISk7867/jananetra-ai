"""
Generates a clean, authentic two-column IEEE Conference Paper PDF for Jananetra AI
directly in Python using ReportLab (no Overleaf/LaTeX required), embedding REAL
training loss curves, REAL annotated detections, and REAL EigenCAM heatmaps.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = PROJECT_ROOT / "paper" / "Jananetra_AI_IEEE_Conference_Paper.pdf"
RESULTS = PROJECT_ROOT / "results"


def build_pdf() -> Path:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    page_w, page_h = letter
    margin_x = 0.625 * inch
    margin_top = 0.65 * inch
    margin_bottom = 0.65 * inch
    gutter = 0.25 * inch
    col_w = (page_w - 2 * margin_x - gutter) / 2.0

    def draw_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8.5)
        canvas.setFillColor(colors.grey)
        canvas.drawCentredString(page_w / 2.0, 0.38 * inch, f"{doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_top,
        bottomMargin=margin_bottom,
        title="Jananetra AI — IEEE Conference Paper",
        author="Shaik Rafi",
    )

    # First page: top full-width title/author frame + 2 columns below
    header_h = 1.65 * inch
    col_h_p1 = page_h - margin_top - margin_bottom - header_h - 0.12 * inch
    col_h_rest = page_h - margin_top - margin_bottom

    p1_header = Frame(margin_x, page_h - margin_top - header_h, page_w - 2 * margin_x, header_h, id="p1_header", topPadding=0, bottomPadding=4, leftPadding=0, rightPadding=0)
    p1_left = Frame(margin_x, margin_bottom, col_w, col_h_p1, id="p1_left", topPadding=4, bottomPadding=0, leftPadding=0, rightPadding=0)
    p1_right = Frame(margin_x + col_w + gutter, margin_bottom, col_w, col_h_p1, id="p1_right", topPadding=4, bottomPadding=0, leftPadding=0, rightPadding=0)

    p_left = Frame(margin_x, margin_bottom, col_w, col_h_rest, id="p_left", topPadding=4, bottomPadding=0, leftPadding=0, rightPadding=0)
    p_right = Frame(margin_x + col_w + gutter, margin_bottom, col_w, col_h_rest, id="p_right", topPadding=4, bottomPadding=0, leftPadding=0, rightPadding=0)

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[p1_header, p1_left, p1_right], onPage=draw_page_number),
        PageTemplate(id="LaterPages", frames=[p_left, p_right], onPage=draw_page_number),
    ])

    # Authentic IEEE-like Times styles
    s_title = ParagraphStyle("title", fontName="Times-Bold", fontSize=18, leading=21, alignment=TA_CENTER, spaceAfter=8)
    s_author = ParagraphStyle("author", fontName="Times-Roman", fontSize=10.5, leading=13, alignment=TA_CENTER, spaceAfter=2)
    s_affil = ParagraphStyle("affil", fontName="Times-Italic", fontSize=9.2, leading=11.5, alignment=TA_CENTER, textColor=colors.HexColor("#222222"), spaceAfter=1)
    s_rule = ParagraphStyle("rule", fontSize=1, spaceAfter=4)

    s_abs_head = ParagraphStyle("abs_head", fontName="Times-BoldItalic", fontSize=9.2, leading=11, alignment=TA_JUSTIFY, spaceAfter=3)
    s_body = ParagraphStyle("body", fontName="Times-Roman", fontSize=9.0, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=4.5, firstLineIndent=10)
    s_body_noind = ParagraphStyle("body_ni", fontName="Times-Roman", fontSize=9.0, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=4.5)
    s_sec = ParagraphStyle("sec", fontName="Times-Bold", fontSize=9.8, leading=12, alignment=TA_CENTER, spaceBefore=7, spaceAfter=3.5)
    s_sub = ParagraphStyle("sub", fontName="Times-BoldItalic", fontSize=9.2, leading=11.2, alignment=TA_LEFT, spaceBefore=5, spaceAfter=2.5)
    s_cap = ParagraphStyle("cap", fontName="Times-Roman", fontSize=7.8, leading=9.5, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5, textColor=colors.HexColor("#111111"))
    s_eq = ParagraphStyle("eq", fontName="Times-Italic", fontSize=8.3, leading=10.5, alignment=TA_CENTER, spaceBefore=2.5, spaceAfter=3)
    s_ref = ParagraphStyle("ref", fontName="Times-Roman", fontSize=7.8, leading=9.4, alignment=TA_JUSTIFY, leftIndent=12, firstLineIndent=-12, spaceAfter=2.2)

    def make_table(data, col_widths, highlight_rows=None):
        t = Table(data, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.2),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.2),
        ]
        if highlight_rows:
            for r in highlight_rows:
                style_cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f0fdf4")))
        t.setStyle(TableStyle(style_cmds))
        return t

    story = []

    # ---- FULL-WIDTH HEADER ----
    story.append(Paragraph("Jananetra AI: Dual-Attention Deep Learning, Transformer Benchmarking, and Explainable Deployment for Post-Larval Shrimp Detection and Counting", s_title))
    story.append(Paragraph("Shaik Rafi", s_author))
    story.append(Paragraph("Department of Artificial Intelligence and Data Science", s_affil))
    story.append(Paragraph("Final-Year B.Tech Major Project — Aquaculture Computer Vision Research", s_affil))
    story.append(Spacer(1, 3))
    rule_tbl = Table([[""]], colWidths=[page_w - 2 * margin_x], rowHeights=[1])
    rule_tbl.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.75, colors.HexColor("#444444"))]))
    story.append(rule_tbl)

    story.append(NextPageTemplate("LaterPages"))
    story.append(FrameBreak())

    # ---- ABSTRACT & KEYWORDS ----
    story.append(Paragraph(
        "<b><i>Abstract</i>—</b>Accurate counting of post-larval (PL) shrimp is critical for feed budgeting, "
        "stocking density calibration, and economic transparency in commercial aquaculture hatcheries. "
        "Manual counting is slow, subjective, and error-prone when larvae are tiny, translucent, and densely clustered. "
        "This paper presents <b>Jananetra AI</b>, an end-to-end deep-learning platform integrating dataset verification, "
        "custom PyTorch detection architectures, real GPU training, held-out test benchmarking, EigenCAM explainability, "
        "and full-stack web deployment. On the verified public <i>PL-Detection</i> dataset (3,837 images, 146,583 bounding boxes; "
        "2,688 train / 772 valid / 377 test; uniform 640×640 resolution; median box area ratio 0.000742; up to 300 shrimp/image), "
        "we trained three models on a Tesla T4 GPU for 17 epochs: <i>BaselineConvFPN</i> (3.45M params), "
        "<i>YOLOv12-DualAttn</i> (7.72M params), and <i>RT-DETR-SwinDConv</i> (4.93M params). On the 377-image held-out test set "
        "(13,578 ground-truth boxes, conf=0.35, IoU=0.45), <b>YOLOv12-DualAttn</b> achieved <b>mAP@0.50 = 0.9462</b> "
        "(+0.71 pp over baseline), <b>mAP@0.50:0.95 = 0.6267</b> (+2.19 pp), and <b>Recall = 0.9844</b> (212 missed shrimp vs. 305) "
        "at 26.90 FPS. <i>BaselineConvFPN</i> achieved higher speed (36.18 FPS), F1 (0.8796), and lower count MAE (8.069 vs. 9.6233) "
        "at the fixed threshold. We transparently report an instructive negative result: <i>RT-DETR-SwinDConv</i> trained from scratch "
        "without pretraining, Hungarian matching, GIoU loss, or sufficient queries (Q=150 &lt; 300 max density) under-converged "
        "(mAP@0.50 = 0.0003). Finally, we demonstrate EigenCAM SVD heatmaps, negative-control behavior, and a live React, "
        "Node.js/Express, MongoDB, and FastAPI web system.",
        s_abs_head,
    ))
    story.append(Paragraph(
        "<b><i>Index Terms</i>—</b>aquaculture computer vision, post-larval shrimp detection, automated counting, "
        "dual attention, RT-DETR, EigenCAM, small object detection, deep learning.",
        s_abs_head,
    ))

    # ---- I. INTRODUCTION ----
    story.append(Paragraph("I. INTRODUCTION", s_sec))
    story.append(Paragraph(
        "Commercial shrimp farming relies on accurate enumeration of post-larval (PL) shrimp before pond stocking. "
        "Under- or over-estimation directly affects stocking density, survival rates, feed conversion ratio, and settlement "
        "between hatcheries and farmers. Manual visual counting from sampling trays is slow, subjective, and difficult to "
        "scale at high larval densities.",
        s_body_noind,
    ))
    story.append(Paragraph(
        "Deep-learning object detection offers a practical automated alternative, yet PL shrimp imagery presents four core "
        "computer vision challenges: (1) <i>extreme small-object scale</i>, where the median larva occupies only 0.0742% of "
        "a 640×640 image (~17×17 px); (2) <i>high density</i>, with up to 300 larvae per image (mean 38.2); "
        "(3) <i>low contrast and translucency</i> against water glare; and (4) <i>reproducibility</i>, as prototype demos "
        "frequently omit leakage audits, fair baselines, negative results, and verified deployment.",
        s_body,
    ))
    story.append(Paragraph(
        "We address these gaps with <b>Jananetra AI</b>, contributing: (a) a seven-script dataset verification pipeline "
        "auditing all 3,837 images and 146,583 labels; (b) a controlled three-model PyTorch benchmark comparing "
        "<i>BaselineConvFPN</i>, <i>YOLOv12-DualAttn</i>, and <i>RT-DETR-SwinDConv</i>; (c) honest test-set metrics "
        "including root-cause diagnosis of transformer under-convergence; and (d) a full-stack React, Express/MongoDB, "
        "and FastAPI application featuring live inference, EigenCAM explainability, and PDF/CSV reports.",
        s_body,
    ))

    # ---- II. RELATED WORK ----
    story.append(Paragraph("II. RELATED WORK", s_sec))
    story.append(Paragraph(
        "Single-stage anchor-free detectors from the YOLO family [1], [2] are widely used for real-time counting due to "
        "their strong speed–accuracy balance. Feature Pyramid Networks (FPN) [3] preserve multi-scale spatial cues critical "
        "for small objects. Attention blocks such as CBAM [4] sequentially combine channel and spatial weighting to suppress "
        "background clutter and accentuate translucent targets.",
        s_body_noind,
    ))
    story.append(Paragraph(
        "End-to-end detection transformers pioneered by DETR [5] and accelerated by RT-DETR [6] eliminate non-maximum "
        "suppression via bipartite set prediction. Shifted-window hierarchical attention (Swin Transformer [7]) adds local "
        "inductive bias for dense tasks. For interpretability, EigenCAM [8] computes class-agnostic spatial heatmaps from "
        "the first principal component of feature activations without requiring backpropagated class gradients.",
        s_body,
    ))

    # ---- III. DATASET ----
    story.append(Paragraph("III. DATASET VERIFICATION &amp; PREPROCESSING", s_sec))
    story.append(Paragraph(
        "We acquired Version 1 of the public <i>PL-Detection</i> dataset from Roboflow Universe [9] (CC BY 4.0). "
        "Before training, automated scripts verified image-label pairing, bounding-box bounds, file integrity, SHA-256 "
        "exact duplicates, and dHash perceptual near-duplicates (Table I).",
        s_body_noind,
    ))
    story.append(Paragraph("TABLE I. VERIFIED PL-DETECTION DATASET COMPOSITION", s_cap))
    ds_data = [
        ["Split", "Images", "Labels", "Corrupt / Inv.", "Empty"],
        ["Train", "2,688", "2,688", "0 / 0", "0"],
        ["Validation", "772", "772", "0 / 0", "0"],
        ["Test (held-out)", "377", "377", "0 / 0", "0"],
        ["Total", "3,837", "3,837", "0 / 0", "0"],
    ]
    story.append(make_table(ds_data, [1.05 * inch, 0.56 * inch, 0.56 * inch, 0.72 * inch, 0.45 * inch], highlight_rows=[4]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "All 3,837 images are uniformly 640×640 with 146,583 valid boxes of class <i>shrimp</i> (ID 0). "
        "Mean density is 38.2 shrimp/image (min 1, max 300), and median box area ratio is 0.000742. "
        "SHA-256 found 0 exact duplicates and 0 exact cross-split leakages; dHash flagged 1 near-duplicate group. "
        "Importantly, 0 empty-label background images exist, meaning no explicit negative background supervision is present.",
        s_body,
    ))

    # ---- IV. ARCHITECTURES ----
    story.append(Paragraph("IV. PROPOSED ARCHITECTURES", s_sec))
    story.append(Paragraph("TABLE II. ARCHITECTURE PARAMETER SUMMARY", s_cap))
    arch_data = [
        ["Model", "Parameters", "EigenCAM Layer"],
        ["BaselineConvFPN", "3,448,559", "fpn.p3_out"],
        ["YOLOv12-DualAttn", "7,715,955", "neck.p3_out"],
        ["RT-DETR-SwinDConv", "4,926,560", "encoder.ccff_p3"],
    ]
    story.append(make_table(arch_data, [1.30 * inch, 0.90 * inch, 1.14 * inch]))
    story.append(Spacer(1, 3))

    story.append(Paragraph("A. BaselineConvFPN (Experimental Control)", s_sub))
    story.append(Paragraph(
        "A standard Conv–BN–SiLU backbone with top-down FPN outputting strides (4, 8, 16) and a decoupled anchor-free head "
        "predicting class logits and softplus (l, t, r, b) box distances. It deliberately omits all attention and transformer "
        "modules for a fair ablation comparison.",
        s_body_noind,
    ))

    story.append(Paragraph("B. YOLOv12-DualAttn (Proposed Model A)", s_sub))
    story.append(Paragraph(
        "Built from residual ELAN-inspired stages (<i>RELANAttnStage</i>), every backbone and neck stage integrates a "
        "<i>DualAttentionBlock</i> combining channel squeeze-excitation (shared MLP over global avg and max pooling) and "
        "spatial area attention (7×7 conv over channel mean/max projections), followed by a 3×3 depthwise local mixer:",
        s_body_noind,
    ))
    story.append(Paragraph("M<sub>c</sub>(X) = σ(MLP(GAP(X)) + MLP(GMP(X))),   X<sub>c</sub> = X ⊙ M<sub>c</sub>(X)", s_eq))
    story.append(Paragraph("M<sub>s</sub>(X<sub>c</sub>) = σ(BN(Conv<sub>7×7</sub>([μ(X<sub>c</sub>); max(X<sub>c</sub>)]))),   X<sub>s</sub> = X<sub>c</sub> ⊙ M<sub>s</sub>(X<sub>c</sub>)", s_eq))
    story.append(Paragraph(
        "A bi-directional top-down and bottom-up <i>SmallObjectDualAttnNeck</i> preserves high-resolution P2 (stride 4), "
        "P3 (stride 8), and P4 (stride 16) feature maps critical for sub-20-pixel translucent shrimp.",
        s_body,
    ))

    story.append(Paragraph("C. RT-DETR-SwinDConv (Proposed Model B)", s_sub))
    story.append(Paragraph(
        "Replaces standard CNN stages with <i>SwinDConvBlock</i> layers combining depthwise separable 3×3 convolutions "
        "and local non-shifted/cyclic-shifted windowed multi-head self-attention (window size 8; border masking omitted "
        "in this prototype). A hybrid AIFI+CCFF encoder feeds Q=150 learnable object queries into a 3-layer transformer "
        "decoder for NMS-free set prediction.",
        s_body_noind,
    ))

    # ---- V. EXPERIMENTAL SETUP ----
    story.append(Paragraph("V. EXPERIMENTAL SETUP", s_sec))
    story.append(Paragraph(
        "All models trained on a Google Colab <b>NVIDIA Tesla T4 GPU</b> (PyTorch 2.14.1+cu130) using AdamW (weight decay 10⁻⁴), "
        "cosine annealing LR schedule, gradient clipping (‖g‖₂ ≤ 10), resolution 640×640, seed 42, and 17 epochs. "
        "To remove per-box CUDA synchronization stalls in dense images, target assignment in the focal BCE + L1 loss was "
        "vectorized. Checkpoints were saved strictly when training loss improved:",
        s_body_noind,
    ))
    story.append(Paragraph(
        "• <b>BaselineConvFPN</b> (exp-7384112b4f): batch 16, LR 10⁻³, 2,081.98 s (34m 42s), loss 0.55586 → 0.17110 (−69.2%).<br/>"
        "• <b>YOLOv12-DualAttn</b> (exp-59655456df): batch 16, LR 10⁻³, 2,599.70 s (43m 20s), loss 0.54287 → 0.16315 (−69.9%).<br/>"
        "• <b>RT-DETR-SwinDConv</b>: batch 8, LR 5×10⁻⁴, best checkpoint preserved at <b>Epoch 12</b> (loss 0.76728).",
        s_body_noind,
    ))

    # Real Fig 1: Training loss curve
    loss_png = RESULTS / "training_loss_curves.png"
    if loss_png.exists():
        story.append(Spacer(1, 2))
        story.append(Image(str(loss_png), width=3.32 * inch, height=1.78 * inch))
        story.append(Paragraph("Fig. 1. Real GPU training loss curves across 17 epochs on Tesla T4 (raw losses are not comparable across different loss families).", s_cap))

    # ---- VI. RESULTS ----
    story.append(Paragraph("VI. RESULTS AND ANALYSIS", s_sec))
    story.append(Paragraph("A. Held-Out Test Set Benchmark (377 Images, 13,578 GT Boxes)", s_sub))
    story.append(Paragraph("TABLE III. TEST PERFORMANCE (CONF=0.35, IOU=0.45, TESLA T4)", s_cap))
    res_data = [
        ["Model", "Prec.", "Rec.", "F1", "mAP50", "mAP\n50:95", "MAE", "FPS"],
        ["Baseline\nConvFPN", "0.7996", "0.9775", "0.8796", "0.9391", "0.6048", "8.07", "36.18"],
        ["YOLOv12\nDualAttn", "0.7775", "0.9844", "0.8688", "0.9462", "0.6267", "9.62", "26.90"],
        ["RT-DETR\nSwinDConv", "0.0095", "0.0201", "0.0129", "0.0003", "0.0000", "44.91", "26.90"],
    ]
    story.append(make_table(res_data, [0.76 * inch, 0.37 * inch, 0.37 * inch, 0.37 * inch, 0.39 * inch, 0.38 * inch, 0.34 * inch, 0.36 * inch], highlight_rows=[2]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>YOLOv12-DualAttn vs. BaselineConvFPN:</b> Dual channel–spatial attention and P2/P3/P4 fusion achieve "
        "<b>+0.71 pp mAP@0.50</b> (0.9462 vs. 0.9391), <b>+2.19 pp mAP@0.50:0.95</b> (0.6267 vs. 0.6048), and "
        "<b>Recall = 0.9844</b> (13,366 TP / 212 FN vs. 13,273 TP / 305 FN — 30.5% fewer missed shrimp). "
        "At the fixed conf=0.35 threshold, <i>BaselineConvFPN</i> yields higher F1 (0.8796 vs. 0.8688), lower MAE "
        "(8.069 vs. 9.6233), and faster latency (27.64 ms / 36.18 FPS vs. 37.17 ms / 26.90 FPS).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Honest Negative Result — RT-DETR-SwinDConv:</b> Under-converged severely (mAP@0.50 = 0.0003, 28,532 FP, "
        "13,305 FN) due to three verified factors: (1) query capacity Q=150 is below the dataset's maximum density of 300 "
        "shrimp/image; (2) greedy L1 matching without optimal Hungarian assignment, GIoU loss, Varifocal loss, or auxiliary "
        "decoder losses weakens gradients; and (3) training from scratch for 17 epochs without ImageNet pretraining.",
        s_body,
    ))

    # Real Fig 2: Detection + EigenCAM
    ann_jpg = RESULTS / "real_yolo12_larva2_annotated.jpg"
    cam_jpg = RESULTS / "real_yolo12_larva2_eigencam_overlay.jpg"
    if ann_jpg.exists() and cam_jpg.exists():
        img_tbl = Table(
            [[Image(str(ann_jpg), width=1.61 * inch, height=1.08 * inch), Image(str(cam_jpg), width=1.61 * inch, height=1.08 * inch)]],
            colWidths=[1.67 * inch, 1.67 * inch],
        )
        img_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)]))
        story.append(Spacer(1, 2))
        story.append(img_tbl)
        story.append(Paragraph("Fig. 2. Real YOLOv12-DualAttn inference output (left) and EigenCAM SVD activation overlay at neck.p3_out (right) on shrimp-larva-2.jpg.", s_cap))

    story.append(Paragraph("B. Scale-Shift &amp; Negative-Control Tests", s_sub))
    story.append(Paragraph(
        "On a zoomed-in macro larva photo (larger than PL-Detection's 0.0742% median box ratio), <i>YOLOv12-DualAttn</i> "
        "predicted 167 sub-object detections with tiling enabled (mean conf 79.5%, 2,551.6 ms CPU) and 57 detections with "
        "tiling disabled (mean conf 90.9%, 425.3 ms CPU), demonstrating genuine scale sensitivity. On a non-shrimp negative "
        "control (a blue tablet blister pack with 15 tablets), it detected <b>0 tablets</b> and emitted only 2 low-confidence "
        "edge artifacts (mean conf 55.7%, including a 3×9 px corner sliver), highlighting real learned shrimp features and "
        "the benefit of adding empty background training samples.",
        s_body_noind,
    ))

    # ---- VII. SYSTEM ARCHITECTURE ----
    story.append(Paragraph("VII. SYSTEM ARCHITECTURE &amp; DEPLOYMENT", s_sec))
    story.append(Paragraph(
        "Jananetra AI deploys its trained models in a three-tier stack: (1) a <b>React/TypeScript/Vite/Tailwind/Framer Motion</b> "
        "frontend offering authentication, live shrimp detection, threshold sliders, tiling toggle, model comparison, "
        "EigenCAM viewer, training center, analytics, and history; (2) a <b>Node.js/Express/TypeScript + MongoDB</b> backend "
        "managing JWT/bcrypt auth, Multer upload validation, persistent records, and PDF/CSV reports; and (3) a "
        "<b>Python FastAPI ML microservice</b> loading all three verified checkpoints strictly with <i>weights_only=True</i>.",
        s_body_noind,
    ))

    # ---- VIII. LIMITATIONS ----
    story.append(Paragraph("VIII. LIMITATIONS &amp; FUTURE WORK", s_sec))
    story.append(Paragraph(
        "Limitations include single-dataset evaluation, 0 negative background images in PL-Detection, a fixed 17-epoch "
        "training budget without ImageNet pretraining, unmasked cyclic shifts in <i>WindowSelfAttention</i>, and frame-level "
        "(non-tracked) video counts. Future work will implement Hungarian matching with GIoU and auxiliary losses for "
        "RT-DETR-SwinDConv (Q ≥ 300), add multi-hatchery negative samples, integrate multi-object tracking (e.g., ByteTrack), "
        "and deploy on GPU cloud hosting.",
        s_body_noind,
    ))

    # ---- IX. CONCLUSION ----
    story.append(Paragraph("IX. CONCLUSION", s_sec))
    story.append(Paragraph(
        "We presented Jananetra AI, an end-to-end, scientifically audited post-larval shrimp detection and counting system. "
        "On 377 unseen PL-Detection test images (13,578 GT boxes), <b>YOLOv12-DualAttn</b> achieved <b>mAP@0.50 = 0.9462</b>, "
        "<b>mAP@0.50:0.95 = 0.6267</b>, and <b>Recall = 0.9844</b>, outperforming <i>BaselineConvFPN</i> in localization and "
        "false-negative reduction inside a live full-stack web application with EigenCAM explainability. Transparently "
        "reporting both gains and transformer under-convergence establishes a reproducible baseline for aquaculture vision.",
        s_body_noind,
    ))

    # ---- REFERENCES ----
    story.append(Paragraph("REFERENCES", s_sec))
    refs = [
        "[1] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You Only Look Once: Unified, Real-Time Object Detection,” in <i>Proc. IEEE CVPR</i>, 2016, pp. 779–788.",
        "[2] G. Jocher, A. Chaurasia, and J. Qiu, “Ultralytics YOLO,” 2023. [Online]. Available: https://github.com/ultralytics/ultralytics",
        "[3] T.-Y. Lin et al., “Feature Pyramid Networks for Object Detection,” in <i>Proc. IEEE CVPR</i>, 2017, pp. 2117–2125.",
        "[4] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, “CBAM: Convolutional Block Attention Module,” in <i>Proc. ECCV</i>, 2018, pp. 3–19.",
        "[5] N. Carion et al., “End-to-End Object Detection with Transformers,” in <i>Proc. ECCV</i>, 2020, pp. 213–229.",
        "[6] Y. Zhao et al., “DETRs Beat YOLOs on Real-time Object Detection,” in <i>Proc. IEEE/CVF CVPR</i>, 2024, pp. 16965–16974.",
        "[7] Z. Liu et al., “Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows,” in <i>Proc. IEEE/CVF ICCV</i>, 2021, pp. 10012–10022.",
        "[8] M. B. Muhammad and M. Yeasin, “Eigen-CAM: Class Activation Map Using Principal Components,” in <i>Proc. IJCNN</i>, 2020, pp. 1–7.",
        "[9] S. J. Behara, “PL-Detection Dataset (Version 1),” Roboflow Universe, CC BY 4.0. [Online]. Available: https://universe.roboflow.com/saijaswanthbehara/pl-detection-gktye/dataset/1",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    p = build_pdf()
    print(f"GENERATED_PDF={p} ({round(p.stat().st_size / 1024, 1)} KB)")
