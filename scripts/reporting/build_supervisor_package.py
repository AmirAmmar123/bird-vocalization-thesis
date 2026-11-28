#!/usr/bin/env python3
"""Build a supervisor-ready package for BirdNET v2 vs v3 (test3):
1. Multi-sheet formatted Excel workbook (stdlib OpenXML, no openpyxl required)
2. 3-page publication-quality PDF visual report (matplotlib PdfPages)
3. Clean HTML email body (inline CSS, ready for Gmail draft)
"""
import csv
import html
import os
import sys
import zipfile
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from src.utils.logger import setup_logger

logger = setup_logger("build_supervisor_package")
COMP_DIR = os.path.join(REPO_ROOT, "outputs", "birds_to_begin_with", "test3", "comparison")
SPECIES_CSV = os.path.join(COMP_DIR, "comparison_per_species.csv")
ALIASES_CSV = os.path.join(REPO_ROOT, "data", "species_aliases.csv")
LEGEND_TXT = os.path.join(COMP_DIR, "headers_legend.txt")

OUT_XLSX = os.path.join(COMP_DIR, "BirdNET_v2_vs_v3_test3_results.xlsx")
OUT_PDF = os.path.join(COMP_DIR, "BirdNET_v2_vs_v3_test3_report.pdf")
SCRATCH_DIR = "/home/amir/.gemini/antigravity/brain/5a4cb9e7-a4ab-4b3e-b58f-b694e87db242/scratch"
OUT_EMAIL_HTML = os.path.join(SCRATCH_DIR, "supervisor_email_test3.html")

QA_FLAGS = {
    "amphibian_amphibian": "Non-bird / noise folder (no BirdNET species label)",
    "anthropogenic_noise_anthropogenic_noise": "Non-bird / noise folder (no BirdNET species label)",
    "insect_insect": "Non-bird / noise folder (no BirdNET species label)",
    "mammal_mammal": "Non-bird / noise folder (no BirdNET species label)",
    "natural_noise_natural_noise": "Non-bird / noise folder (no BirdNET species label)",
    "nothing_nothing_nothing_nothing": "Non-bird / noise folder (no BirdNET species label)",
    "human_speech_human_vocal": "Non-bird class (Human vocal / Homo sapiens)",
    "canis_aureus_golden_jackal": "Non-bird mammal; covered by v3 only (absent in v2)",
    "pygmy_cormorant_phalacrocorax_pygmeus": "Bird species covered by v3 only (absent in v2)",
    "eurasian_wren_troglodytes_troglodytes": "QA: 498/498 MD5 duplicate of winter_wren; 92.4% audio is Nannus hiemalis (Winter Wren)",
    "winter_wren_troglodytes_troglodytes": "QA: 498/498 MD5 duplicate of eurasian_wren; 92.4% audio is Nannus hiemalis (Winter Wren)",
    "short_toed_snake_eagle Circaetus_gallicus_2": "QA: 372/372 MD5 duplicate subset of short_toed_snake_eagle (+3 clips, 1 non-audio Google Doc skipped)",
    "great_reed_warbler_acrocephalus_arundinaceus": "QA: 39-file folder with 0% Top-1 in both models (mixed/noisy clips); main 500-file folder scored 67.6%/66.2%",
}

EXCLUDE_FROM_CLEAN_BIRD = {
    "amphibian_amphibian",
    "anthropogenic_noise_anthropogenic_noise",
    "insect_insect",
    "mammal_mammal",
    "natural_noise_natural_noise",
    "nothing_nothing_nothing_nothing",
    "human_speech_human_vocal",
    "canis_aureus_golden_jackal",
    "pygmy_cormorant_phalacrocorax_pygmeus",
    "eurasian_wren_troglodytes_troglodytes",
    "winter_wren_troglodytes_troglodytes",
    "short_toed_snake_eagle Circaetus_gallicus_2",
    "great_reed_warbler_acrocephalus_arundinaceus",
}


def pretty_species(folder):
    """Readable short display name for charts."""
    special = {
        "Great reed warbler_Acrocephalus arundinaceus": "Great Reed Warbler (500)",
        "great_reed_warbler_acrocephalus_arundinaceus": "Great Reed Warbler (39, QA)",
        "short_toed_snake_eagle Circaetus_gallicus": "Short-toed Snake-Eagle",
        "short_toed_snake_eagle Circaetus_gallicus_2": "Short-toed Snake-Eagle (#2)",
        "white spectacled_bulbul_pycnonotus_xanthopygos": "White-spectacled Bulbul",
        "eurasian_sparrowhawk Accipiter_nisus": "Eurasian Sparrowhawk",
        "balkan_(eastern_bonelli_s)_warbler_phylloscopus_orientalis": "Eastern Bonelli's Warbler",
        "human_speech_human_vocal": "Human Speech",
        "cetti_s_warbler_cettia_cetti": "Cetti's Warbler",
        "savi_s_warbler_locustella_luscinioides": "Savi's Warbler",
        "hooded_crow_corvus_corone_cornix": "Hooded Crow",
        "red_rumped_swallow_hirundo_daurica": "Red-rumped Swallow",
        "short_eared_owl_asio_flammeus": "Short-eared Owl",
    }
    if folder in special:
        return special[folder]
    tokens = folder.strip().split("_")
    common = tokens[:-2] if len(tokens) > 2 else tokens
    return " ".join(w.capitalize() for w in common)


def subset_stats(df, label):
    n_sp = len(df)
    n_files = int(df["files_common"].sum())
    t1_v2 = float(df["top1_v2"].mean())
    t1_v3 = float(df["top1_v3"].mean())
    t5_v2 = float(df["top5_v2"].mean())
    t5_v3 = float(df["top5_v3"].mean())
    # File-weighted (micro) accuracy
    w = df["files_common"]
    t1_v2_m = float((df["top1_v2"] * w).sum() / w.sum())
    t1_v3_m = float((df["top1_v3"] * w).sum() / w.sum())
    t5_v2_m = float((df["top5_v2"] * w).sum() / w.sum())
    t5_v3_m = float((df["top5_v3"] * w).sum() / w.sum())
    v3_sig = int(((df["top1_delta_v3_minus_v2"] > 0) & (df["top1_mcnemar_p"] < 0.05)).sum())
    v2_sig = int(((df["top1_delta_v3_minus_v2"] < 0) & (df["top1_mcnemar_p"] < 0.05)).sum())
    ns = n_sp - v3_sig - v2_sig
    return {
        "subset": label,
        "folders": n_sp,
        "files": n_files,
        "t1_v2": t1_v2,
        "t1_v3": t1_v3,
        "t1_d": t1_v3 - t1_v2,
        "t5_v2": t5_v2,
        "t5_v3": t5_v3,
        "t5_d": t5_v3 - t5_v2,
        "t1_v2_micro": t1_v2_m,
        "t1_v3_micro": t1_v3_m,
        "t5_v2_micro": t5_v2_m,
        "t5_v3_micro": t5_v3_m,
        "v3_sig": v3_sig,
        "v2_sig": v2_sig,
        "ns": ns,
    }


# ==================== PURE-PYTHON OPENXML XLSX WRITER ====================
def col_letter(idx):
    s = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s


def build_xlsx(path, sheets):
    """sheets: list of (name, rows, col_widths, freeze_row)
    Each cell is (value, style_id) where style_id:
      0: default text
      1: title bold navy
      2: header white on navy
      3: integer (#,##0)
      4: percent (0.0%)
      5: signed percent (+0.0%;-0.0%;0.0%)
      6: p-value (0.0000)
      7: bold text (section / total)
      8: green fill + signed percent (v3 sig win)
      9: red/coral fill + signed percent (v2 sig win)
      10: yellow fill text (QA warning)
    """
    styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="3">
    <numFmt numFmtId="164" formatCode="+0.0%;-0.0%;0.0%"/>
    <numFmt numFmtId="165" formatCode="0.0000"/>
    <numFmt numFmtId="166" formatCode="#,##0"/>
  </numFmts>
  <fonts count="4">
    <font><sz val="10"/><name val="Calibri"/></font>
    <font><b/><sz val="13"/><color rgb="FF1B365D"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FF1B365D"/><name val="Calibri"/></font>
  </fonts>
  <fills count="6">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF1B365D"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFD9F2E6"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFFCE4D6"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFD9D9D9"/></left>
      <right style="thin"><color rgb="FFD9D9D9"/></right>
      <top style="thin"><color rgb="FFD9D9D9"/></top>
      <bottom style="thin"><color rgb="FFD9D9D9"/></bottom>
    </border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="11">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" applyBorder="1"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" applyFont="1"/>
    <xf numFmtId="0" fontId="2" fillId="2" borderId="1" applyFont="1" applyFill="1" applyBorder="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>
    <xf numFmtId="166" fontId="0" fillId="0" borderId="1" applyNumberFormat="1" applyBorder="1"/>
    <xf numFmtId="10" fontId="0" fillId="0" borderId="1" applyNumberFormat="1" applyBorder="1"/>
    <xf numFmtId="164" fontId="0" fillId="0" borderId="1" applyNumberFormat="1" applyBorder="1"/>
    <xf numFmtId="165" fontId="0" fillId="0" borderId="1" applyNumberFormat="1" applyBorder="1"/>
    <xf numFmtId="0" fontId="3" fillId="0" borderId="1" applyFont="1" applyBorder="1"/>
    <xf numFmtId="164" fontId="0" fillId="3" borderId="1" applyNumberFormat="1" applyFill="1" applyBorder="1"/>
    <xf numFmtId="164" fontId="0" fillId="4" borderId="1" applyNumberFormat="1" applyFill="1" applyBorder="1"/>
    <xf numFmtId="0" fontId="0" fillId="5" borderId="1" applyFill="1" applyBorder="1"/>
  </cellXfs>
</styleSheet>"""

    def make_sheet_xml(rows, widths, freeze_row):
        parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        ]
        if freeze_row:
            parts.append(
                f'<sheetViews><sheetView workbookViewId="0">'
                f'<pane ySplit="{freeze_row}" topLeftCell="A{freeze_row + 1}" activePane="bottomLeft" state="frozen"/>'
                f'</sheetView></sheetViews>'
            )
        if widths:
            parts.append("<cols>")
            for idx, w in enumerate(widths, start=1):
                parts.append(f'<col min="{idx}" max="{idx}" width="{w}" customWidth="1"/>')
            parts.append("</cols>")
        parts.append("<sheetData>")
        for r_idx, row in enumerate(rows, start=1):
            parts.append(f'<row r="{r_idx}">')
            for c_idx, cell in enumerate(row, start=1):
                val, style = cell if isinstance(cell, tuple) else (cell, 0)
                ref = f"{col_letter(c_idx)}{r_idx}"
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    parts.append(f'<c r="{ref}" s="{style}"/>')
                elif isinstance(val, bool):
                    parts.append(f'<c r="{ref}" t="inlineStr" s="{style}"><is><t>{"TRUE" if val else "FALSE"}</t></is></c>')
                elif isinstance(val, (int, float, np.integer, np.floating)):
                    parts.append(f'<c r="{ref}" s="{style}"><v>{val}</v></c>')
                else:
                    parts.append(f'<c r="{ref}" t="inlineStr" s="{style}"><is><t>{xml_escape(str(val))}</t></is></c>')
            parts.append("</row>")
        parts.append("</sheetData></worksheet>")
        return "".join(parts)

    wb_sheets = []
    wb_rels = []
    ct_overrides = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, (name, rows, widths, freeze_row) in enumerate(sheets, start=1):
            wb_sheets.append(f'<sheet name="{xml_escape(name)}" sheetId="{idx}" r:id="rId{idx}"/>')
            wb_rels.append(
                f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>'
            )
            ct_overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", make_sheet_xml(rows, widths, freeze_row))

        wb_rels.append(
            f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + "".join(ct_overrides)
            + "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            "<sheets>" + "".join(wb_sheets) + "</sheets></workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(wb_rels)
            + "</Relationships>",
        )
        zf.writestr("xl/styles.xml", styles_xml)


# ==================== PDF REPORT GENERATOR ====================
def build_pdf(pdf_path, sp_df, both_df, clean_df, summaries, preview_dir):
    NAVY = "#1B365D"
    TEAL = "#1F8A70"
    CORAL = "#D95F3B"
    SLATE = "#7A869A"
    BG_LIGHT = "#F4F6F9"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
    })

    os.makedirs(preview_dir, exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        # ---------- PAGE 1: EXECUTIVE SUMMARY + SCATTER + BOXPLOT ----------
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")

        # Banner
        ax_top = fig.add_axes([0.0, 0.905, 1.0, 0.095])
        ax_top.set_facecolor(NAVY)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for spine in ax_top.spines.values():
            spine.set_visible(False)
        ax_top.text(0.05, 0.62, "BirdNET v2.4.0 vs. v3.0 (ONNX) — Full Dataset Baseline Evaluation",
                    color="white", fontsize=14.5, fontweight="bold", va="center")
        ax_top.text(0.05, 0.25,
                    f"MSc Thesis Progress Report (test3)  |  50,251 Identical Audio Files across 107 Drive Folders  |  {date.today().isoformat()}",
                    color="#D0DCE8", fontsize=9.2, va="center")

        # Headline Summary Table
        ax_tbl = fig.add_axes([0.05, 0.68, 0.90, 0.20])
        ax_tbl.axis("off")
        ax_tbl.text(0.0, 0.96, "1. Executive Summary (Threshold-Free Evaluation: MIN_CONF = 0.0, TOP_N = 5)",
                    fontsize=11, fontweight="bold", color=NAVY, va="top")

        col_labels = [
            "Evaluation Subset", "Folders", "Files",
            "Top-1\nv2", "Top-1\nv3", "Δ\nTop-1",
            "Top-5\nv2", "Top-5\nv3", "Δ\nTop-5",
            "Sig. Top-1\n(v3 / v2 / n.s.)",
        ]
        table_data = []
        for s in summaries:
            table_data.append([
                s["subset"],
                f"{s['folders']}",
                f"{s['files']:,}",
                f"{s['t1_v2']*100:.1f}%",
                f"{s['t1_v3']*100:.1f}%",
                f"{s['t1_d']*100:+.1f} pp",
                f"{s['t5_v2']*100:.1f}%",
                f"{s['t5_v3']*100:.1f}%",
                f"{s['t5_d']*100:+.1f} pp",
                f"{s['v3_sig']} / {s['v2_sig']} / {s['ns']}",
            ])

        tbl = ax_tbl.table(
            cellText=table_data,
            colLabels=col_labels,
            loc="center",
            cellLoc="center",
            bbox=[0.0, 0.17, 1.0, 0.70],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.9)
        col_w = [0.275, 0.065, 0.075, 0.070, 0.070, 0.075, 0.070, 0.070, 0.075, 0.155]
        for (r, c), cell in tbl.get_celld().items():
            cell.set_width(col_w[c])
            cell.set_edgecolor("#D9DEE5")
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_height(0.24)
                cell.set_text_props(color="white", fontweight="bold", fontsize=7.5)
            else:
                cell.set_facecolor("#F8FAFC" if r % 2 == 0 else "white")
                if c == 0:
                    cell.set_text_props(ha="left", fontweight="bold" if r == 3 else "normal", color="#222222", fontsize=7.7)
                if r == 3:
                    cell.set_facecolor("#EEF4FA")
        s_clean = summaries[2]
        ax_tbl.text(
            0.0, 0.01,
            f"Note: Macro averages weight each folder equally. Clean Bird-Only ({s_clean['folders']} spp., {s_clean['files']:,} files) excludes 6 noise folders, human speech,\n"
            "2 v3-only species, 2 mislabeled/duplicated wren folders, 1 duplicate snake-eagle folder, and 1 anomalous 39-file reed warbler folder.",
            fontsize=7.3, color="#555555", va="bottom", linespacing=1.3,
        )

        # Key takeaways box
        ax_note = fig.add_axes([0.05, 0.545, 0.90, 0.12])
        ax_note.set_facecolor(BG_LIGHT)
        ax_note.set_xticks([])
        ax_note.set_yticks([])
        for spine in ax_note.spines.values():
            spine.set_edgecolor("#CBD5E1")
        ax_note.text(
            0.02, 0.89,
            "Key Findings:", fontsize=9.0, fontweight="bold", color=NAVY, va="top"
        )
        bullets = (
            f"• Macro parity on clean bird-only species ({s_clean['folders']} spp.): Top-1 v2 = {s_clean['t1_v2']*100:.1f}% vs. v3 = {s_clean['t1_v3']*100:.1f}% "
            f"({s_clean['t1_d']*100:+.1f} pp);\n"
            f"  Top-5 v2 = {s_clean['t5_v2']*100:.1f}% vs. v3 = {s_clean['t5_v3']*100:.1f}% ({s_clean['t5_d']*100:+.1f} pp).\n"
            f"• Large species-level trade-offs: {s_clean['v3_sig']} species significantly favor v3 vs. {s_clean['v2_sig']} favoring v2 (exact McNemar p < 0.05).\n"
            "• Expanded v3 coverage (Golden Jackal 58.8%, Pygmy Cormorant 35.0%); birdnet 1.3.0 → 1.5.0 lifted Palestine Sunbird +9.9 pp."
        )
        ax_note.text(0.02, 0.69, bullets, fontsize=7.8, color="#222222", va="top", linespacing=1.38)

        # Fig 1A: Paired Scatter Plot (Clean Bird-Only 94 species)
        ax1 = fig.add_axes([0.08, 0.09, 0.45, 0.39])
        v3_win = (clean_df["top1_delta_v3_minus_v2"] > 0) & (clean_df["top1_mcnemar_p"] < 0.05)
        v2_win = (clean_df["top1_delta_v3_minus_v2"] < 0) & (clean_df["top1_mcnemar_p"] < 0.05)
        ns_mask = ~(v3_win | v2_win)

        ax1.plot([0, 100], [0, 100], "--", color="#888888", lw=1.0, zorder=1, label="Parity (v3 = v2)")
        ax1.scatter(clean_df.loc[ns_mask, "top1_v2"]*100, clean_df.loc[ns_mask, "top1_v3"]*100,
                    c=SLATE, alpha=0.65, s=28, edgecolors="white", lw=0.4, label=f"No sig. diff (n={ns_mask.sum()})", zorder=2)
        ax1.scatter(clean_df.loc[v3_win, "top1_v2"]*100, clean_df.loc[v3_win, "top1_v3"]*100,
                    c=TEAL, alpha=0.88, s=36, edgecolors="white", lw=0.5, label=f"v3 > v2, p<0.05 (n={v3_win.sum()})", zorder=3)
        ax1.scatter(clean_df.loc[v2_win, "top1_v2"]*100, clean_df.loc[v2_win, "top1_v3"]*100,
                    c=CORAL, alpha=0.88, s=36, edgecolors="white", lw=0.5, label=f"v2 > v3, p<0.05 (n={v2_win.sum()})", zorder=3)

        # Annotate notable outliers
        annots = {
            "common_skylark_alauda_arvensis": ("Common Skylark", (-8, 8)),
            "house_sparrow_passer_domesticus": ("House Sparrow", (-42, 8)),
            "palestine_sunbird_nectarinia_osea": ("Palestine Sunbird", (6, 6)),
            "citrine_wagtail_motacilla_citreola": ("Citrine Wagtail", (-55, -14)),
            "white spectacled_bulbul_pycnonotus_xanthopygos": ("White-spec. Bulbul", (-58, -12)),
            "red_rumped_swallow_hirundo_daurica": ("Red-rumped Swallow", (-45, -16)),
        }
        for sp_key, (lbl, offset) in annots.items():
            sub = clean_df[clean_df["species"] == sp_key]
            if not sub.empty:
                x, y = sub["top1_v2"].iloc[0]*100, sub["top1_v3"].iloc[0]*100
                ax1.annotate(lbl, (x, y), xytext=offset, textcoords="offset points",
                             fontsize=6.8, color="#222222",
                             arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))

        ax1.set_xlim(15, 103)
        ax1.set_ylim(15, 103)
        ax1.set_xlabel("BirdNET v2.4.0 Top-1 Accuracy (%)", fontsize=8.5, fontweight="bold", color="#333333")
        ax1.set_ylabel("BirdNET v3.0 (ONNX) Top-1 Accuracy (%)", fontsize=8.5, fontweight="bold", color="#333333")
        ax1.set_title("Fig 1A. Per-Species Top-1 Accuracy (94 Clean Bird Species)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)
        ax1.tick_params(labelsize=8)

        # Fig 1B: Distribution Comparison (Boxplots for Top-1 and Top-5)
        ax2 = fig.add_axes([0.61, 0.09, 0.34, 0.39])
        data_boxes = [
            clean_df["top1_v2"].values * 100,
            clean_df["top1_v3"].values * 100,
            clean_df["top5_v2"].values * 100,
            clean_df["top5_v3"].values * 100,
        ]
        positions = [1.0, 1.75, 3.0, 3.75]
        colors_b = ["#4A6FA5", TEAL, "#4A6FA5", TEAL]
        bp = ax2.boxplot(data_boxes, positions=positions, widths=0.52, patch_artist=True,
                         showmeans=True,
                         meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#222222", markersize=4.5),
                         medianprops=dict(color="#111111", linewidth=1.4),
                         flierprops=dict(marker="o", markersize=3.5, alpha=0.5))
        for patch, col in zip(bp["boxes"], colors_b):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)

        ax2.set_xticks([1.375, 3.375])
        ax2.set_xticklabels(["Top-1 Accuracy", "Top-5 Accuracy"], fontsize=8.5, fontweight="bold")
        ax2.set_ylabel("Per-Species Accuracy (%)", fontsize=8.5, fontweight="bold", color="#333333")
        ax2.set_ylim(15, 105)
        ax2.set_title("Fig 1B. Accuracy Distributions (94 Species)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
        ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax2.tick_params(labelsize=8)
        legend_handles = [
            patches.Patch(facecolor="#4A6FA5", alpha=0.75, label="BirdNET v2.4.0"),
            patches.Patch(facecolor=TEAL, alpha=0.75, label="BirdNET v3.0"),
        ]
        ax2.legend(handles=legend_handles, loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

        fig.text(0.5, 0.025, "Page 1 of 3  |  BirdNET v2.4.0 vs. v3.0 Baseline Benchmark (test3)",
                 ha="center", fontsize=7.5, color="#888888")
        pdf.savefig(fig)
        fig.savefig(os.path.join(preview_dir, "report_page1.png"), dpi=160)
        plt.close(fig)

        # ---------- PAGE 2: DIVERGING BAR CHART OF LARGEST SWINGS ----------
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")

        ax_h = fig.add_axes([0.05, 0.92, 0.90, 0.05])
        ax_h.axis("off")
        ax_h.text(0.0, 0.75, "2. Largest Species-Level Accuracy Swings (BirdNET v3.0 minus v2.4.0)",
                  fontsize=12.5, fontweight="bold", color=NAVY)
        ax_h.text(0.0, 0.15, "Top 15 v3 gains and Top 15 v2 advantages across shared-vocabulary classes (paired exact McNemar: * p<0.05, ** p<0.01, *** p<0.001)",
                  fontsize=8.3, color="#555555")

        # Select top 15 gains and top 15 losses from clean_df + human_speech (deduplicated)
        swing_pool = both_df[~both_df["species"].isin({
            "eurasian_wren_troglodytes_troglodytes",
            "winter_wren_troglodytes_troglodytes",
            "short_toed_snake_eagle Circaetus_gallicus_2",
            "great_reed_warbler_acrocephalus_arundinaceus",
        })].copy()
        top_gains = swing_pool.sort_values("top1_delta_v3_minus_v2", ascending=False).head(15)
        top_losses = swing_pool.sort_values("top1_delta_v3_minus_v2", ascending=True).head(15)
        combined = pd.concat([top_losses, top_gains.iloc[::-1]], ignore_index=True)
        combined = combined.sort_values("top1_delta_v3_minus_v2", ascending=True).reset_index(drop=True)

        ax_bar = fig.add_axes([0.26, 0.175, 0.69, 0.72])
        deltas = combined["top1_delta_v3_minus_v2"].values * 100
        y_pos = np.arange(len(combined))
        bar_colors = [TEAL if d >= 0 else CORAL for d in deltas]
        ax_bar.barh(y_pos, deltas, color=bar_colors, height=0.72, alpha=0.88, edgecolor="none")
        ax_bar.axvline(0, color="#222222", lw=0.9)

        labels_y = [pretty_species(s) for s in combined["species"]]
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels_y, fontsize=7.8, color="#222222")
        ax_bar.set_xlabel("Δ Top-1 Accuracy (v3.0 − v2.4.0, percentage points)", fontsize=8.8, fontweight="bold", color="#333333", labelpad=6)
        ax_bar.set_xlim(-64, 66)
        ax_bar.grid(True, axis="x", linestyle=":", alpha=0.55)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.tick_params(axis="x", labelsize=8)

        for idx, row in combined.iterrows():
            d = row["top1_delta_v3_minus_v2"] * 100
            p = row["top1_mcnemar_p"]
            stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            txt = f"{d:+.1f} pp ({row['top1_v2']*100:.0f}→{row['top1_v3']*100:.0f}%){stars}"
            if d >= 0:
                ax_bar.text(d + 1.0, idx, txt, va="center", ha="left", fontsize=6.6, color="#1B365D", fontweight="bold" if stars else "normal")
            else:
                ax_bar.text(d - 1.0, idx, txt, va="center", ha="right", fontsize=6.6, color="#7A2411", fontweight="bold" if stars else "normal")

        # Bottom interpretation box
        ax_b2 = fig.add_axes([0.05, 0.052, 0.90, 0.068])
        ax_b2.set_facecolor(BG_LIGHT)
        ax_b2.set_xticks([])
        ax_b2.set_yticks([])
        for spine in ax_b2.spines.values():
            spine.set_edgecolor("#CBD5E1")
        ax_b2.text(
            0.015, 0.5,
            "Takeaway: Although v2 and v3 achieve nearly identical macro Top-1 (~80% clean bird-only), individual species diverge by up to 40 pp.\n"
            "Several common Israeli species (White-spectacled Bulbul, Red-rumped Swallow, Spanish Sparrow, Short-toed Snake-Eagle) drop in v3 Top-1\n"
            "despite strong Top-5 recall (e.g., Bulbul Top-5 = 89.8%), indicating confusion with close relatives rather than missed detections.",
            fontsize=7.5, color="#222222", va="center", linespacing=1.35,
        )

        fig.text(0.5, 0.025, "Page 2 of 3  |  BirdNET v2.4.0 vs. v3.0 Baseline Benchmark (test3)",
                 ha="center", fontsize=7.5, color="#888888")
        pdf.savefig(fig)
        fig.savefig(os.path.join(preview_dir, "report_page2.png"), dpi=160)
        plt.close(fig)

        # ---------- PAGE 3: METHODOLOGY, COVERAGE & DATASET QA ----------
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")

        ax_p3 = fig.add_axes([0.06, 0.06, 0.88, 0.90])
        ax_p3.axis("off")

        y = 0.99
        ax_p3.text(0.0, y, "3. Experimental Protocol, Vocabulary Expansion & Dataset QA Findings",
                   fontsize=13, fontweight="bold", color=NAVY, va="top")
        y -= 0.045

        # Section A: Methodology
        ax_p3.text(0.0, y, "A. Experimental Protocol & Reproducibility Controls",
                   fontsize=10.2, fontweight="bold", color=NAVY, va="top")
        y -= 0.028
        meth_lines = [
            "• Models & Environments: BirdNET v2.4.0 (birdnet-analyzer==2.4.0, TensorFlow 2.21, 6,521 labels) vs. BirdNET v3.0",
            "  (birdnet==1.5.0, ONNX fp32 backend, 11,725 labels), executed in pinned isolated Python 3.12 environments (bn24 / bn3).",
            "• Paired Identical Audio: Unified pipeline downloaded each 100-file Google Drive batch once and ran both models on the",
            "  exact same local audio bytes. MD5 verification across all 50,251 files confirmed 0 checksum mismatches and 0 skipped files.",
            "• Threshold-Free Metrics: Both models ran with MIN_CONF = 0.0 and TOP_N = 5 so no clip is dropped by thresholding.",
            "  File-level Top-1 and Top-5 accuracies aggregate max class confidence across segments; differences are tested with two-sided",
            "  exact McNemar's test on paired per-file correctness.",
            "• Taxonomy Alignment: 21 folders with renamed genera, spaces, or v2↔v3 taxonomic splits (e.g., Bubulcus ibis vs. Ardea ibis,",
            "  Streptopelia vs. Spilopelia senegalensis, Apus vs. Tachymarptis melba) were mapped transparently via species_aliases.csv.",
        ]
        ax_p3.text(0.01, y, "\n".join(meth_lines), fontsize=8.3, color="#222222", va="top", linespacing=1.45)
        y -= 0.24

        # Section B: Vocabulary & Version Upgrade Impact
        ax_p3.text(0.0, y, "B. Vocabulary Coverage & BirdNET v3 Update Impact",
                   fontsize=10.2, fontweight="bold", color=NAVY, va="top")
        y -= 0.028
        voc_lines = [
            "• New v3-Only Species Covered: BirdNET v3.0 adds labels absent from v2.4.0 — achieving 58.8% Top-1 (82.0% Top-5) on",
            "  Golden Jackal (Canis aureus, n=500) and 35.0% Top-1 (47.8% Top-5) on Pygmy Cormorant (Microcarbo pygmaeus, n=500).",
            "• Package Upgrade Effect (birdnet 1.3.0 → 1.5.0): Upgrading v3 prior to test3 expanded labels from 11,559 → 11,725 and",
            "  improved Palestine Sunbird (Cinnyris osea, same 859 files as test2) from 39.9% → 49.8% Top-1 (+9.9 pp) and 68.6% → 76.7% Top-5.",
            "• Non-Bird / Noise Folders (6 folders, 1,600 files): Amphibian, Insect, Mammal, Natural Noise, Anthropogenic Noise, and",
            "  Nothing have no matching target species label; they are kept in the full Excel workbook for false-positive / rejection analysis.",
        ]
        ax_p3.text(0.01, y, "\n".join(voc_lines), fontsize=8.3, color="#222222", va="top", linespacing=1.45)
        y -= 0.175

        # Section C: Dataset QA Table
        ax_p3.text(0.0, y, "C. Dataset Quality-Assurance Findings (Google Drive Corpus)",
                   fontsize=10.2, fontweight="bold", color=NAVY, va="top")
        y -= 0.032

        qa_rows = [
            ["eurasian_wren & winter_wren\n(500 files each)", "498/498 identical MD5 hashes;\nv2=2.4%, v3=1.8% as Eurasian Wren",
             "92.4% (462/500) predicted as Winter Wren\n(Nannus hiemalis) — wrong species in folder"],
            ["short_toed_snake_eagle &\nshort_toed_snake_eagle_2", "372/372 MD5 hashes overlap;\nv2=98.7%, v3=80.6% on both",
             "Exact duplicate folder (+3 clips); 1 non-audio\nGoogle Doc ('metadata') in _2 folder"],
            ["great_reed_warbler (39 files)\nvs. Great reed warbler (500)", "0 MD5 overlap; 39-file folder\nscores 0.0% Top-1 in both models",
             "Contains mixed/noisy clips (Parakeet, Music,\nother warblers); main 500-file folder is clean"],
            ["14 Empty Drive Folders\n(e.g., Barn Owl, White Wagtail)", "0 audio files listed in Drive CSVs",
             "Omitted from test3; verify whether audio sits\nin nested subfolders on Google Drive"],
        ]
        qa_tbl = ax_p3.table(
            cellText=qa_rows,
            colLabels=["Folder(s) Flagged", "Observed Evidence", "Recommended Action"],
            loc="center",
            cellLoc="left",
            bbox=[0.0, y - 0.27, 1.0, 0.265],
        )
        qa_tbl.auto_set_font_size(False)
        qa_tbl.set_fontsize(7.6)
        qa_w = [0.28, 0.34, 0.38]
        for (r, c), cell in qa_tbl.get_celld().items():
            cell.set_width(qa_w[c])
            cell.set_edgecolor("#D9DEE5")
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold", fontsize=8.0)
            else:
                cell.set_facecolor("#FFFDF5" if r <= 3 else "#F8FAFC")
                cell.set_text_props(color="#222222", va="center")
        y -= 0.305

        # Section D: Proposed Next Steps
        ax_p3.text(0.0, y, "D. Proposed Next Steps for Discussion",
                   fontsize=10.2, fontweight="bold", color=NAVY, va="top")
        y -= 0.028
        next_lines = [
            "1. Confusion & Error Analysis on Priority Local Species: Inspect top-1 false predictions for species with sharp v3 drops",
            "   (e.g., White-spectacled Bulbul, Citrine Wagtail, Red-rumped Swallow, Spanish Sparrow) to test whether geographic",
            "   species filtering (Israel checklist) recovers most of the Top-1 gap (given their ~90% Top-5 recall).",
            "2. Curate Clean Benchmark Split: Deduplicate the snake-eagle/wren folders, inspect the 39-file reed warbler & 14 empty",
            "   folders on Drive, and separate the 6 noise/non-bird folders into an explicit negative-class false-positive benchmark.",
            "3. Thresholded & Fine-Tuned Evaluation: Compare precision-recall / F1 curves (incorporating the negative noise classes)",
            "   and evaluate BirdNET embedding-based linear/MLP transfer learning on Israeli vocalizations.",
        ]
        ax_p3.text(0.01, y, "\n".join(next_lines), fontsize=8.3, color="#222222", va="top", linespacing=1.45)

        fig.text(0.5, 0.025, "Page 3 of 3  |  BirdNET v2.4.0 vs. v3.0 Baseline Benchmark (test3)",
                 ha="center", fontsize=7.5, color="#888888")
        pdf.savefig(fig)
        fig.savefig(os.path.join(preview_dir, "report_page3.png"), dpi=160)
        plt.close(fig)


# ==================== EMAIL HTML GENERATOR ====================
def build_email_html(summaries, top_gains, top_losses):
    s_all, s_both, s_clean = summaries

    def fmt_row(s, bold=False):
        bg = "#eef4fa" if bold else "#ffffff"
        fw = "font-weight:bold;" if bold else ""
        return (
            f'<tr style="background:{bg};{fw}">'
            f'<td style="padding:7px 10px;border:1px solid #d0d7de;">{html.escape(s["subset"])}</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["folders"]}</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["files"]:,}</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["t1_v2"]*100:.1f}%</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["t1_v3"]*100:.1f}%</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["t1_d"]*100:+.1f} pp</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["t5_v2"]*100:.1f}%</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["t5_v3"]*100:.1f}%</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:right;">{s["t5_d"]*100:+.1f} pp</td>'
            f'<td style="padding:7px 8px;border:1px solid #d0d7de;text-align:center;">{s["v3_sig"]} / {s["v2_sig"]} / {s["ns"]}</td>'
            f'</tr>'
        )

    gains_li = "".join(
        f'<li><b>{html.escape(pretty_species(r["species"]))}</b>: '
        f'{r["top1_v2"]*100:.1f}% &rarr; {r["top1_v3"]*100:.1f}% '
        f'(<span style="color:#1f8a70;font-weight:bold;">{r["top1_delta_v3_minus_v2"]*100:+.1f} pp</span>)</li>'
        for _, r in top_gains.head(5).iterrows()
    )
    losses_li = "".join(
        f'<li><b>{html.escape(pretty_species(r["species"]))}</b>: '
        f'{r["top1_v2"]*100:.1f}% &rarr; {r["top1_v3"]*100:.1f}% '
        f'(<span style="color:#d95f3b;font-weight:bold;">{r["top1_delta_v3_minus_v2"]*100:+.1f} pp</span>)</li>'
        for _, r in top_losses.head(5).iterrows()
    )

    return f"""<!DOCTYPE html>
<html>
<body style="font-family:Calibri,Arial,Helvetica,sans-serif;font-size:14px;color:#222222;line-height:1.5;max-width:760px;">
<p>Hi [Supervisor Name],</p>

<p>I completed the full-dataset baseline comparison between <b>BirdNET v2.4.0</b> and <b>BirdNET v3.0</b> (<code>birdnet 1.5.0</code>, ONNX backend, 11,725 labels) across all <b>107 non-empty folders</b> in our Google Drive dataset (<b>50,251 audio files</b>).</p>

<p>To ensure a strictly paired comparison, both models ran on identical audio bytes (verified via MD5: <b>0 mismatches</b>, <b>0 skipped files</b>) using a threshold-free protocol (<code>MIN_CONF = 0.0</code>, <code>TOP_N = 5</code>), with taxonomy splits aligned via an explicit alias table and per-species differences tested via two-sided exact McNemar's test (<i>p</i> &lt; 0.05).</p>

<h3 style="color:#1B365D;margin-top:18px;margin-bottom:8px;">Headline Results</h3>
<table style="border-collapse:collapse;width:100%;font-size:12.5px;margin-bottom:12px;">
  <thead>
    <tr style="background:#1B365D;color:#ffffff;">
      <th style="padding:8px 10px;border:1px solid #1B365D;text-align:left;">Subset</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">Folders</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">Files</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">Top-1 v2</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">Top-1 v3</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">&Delta; Top-1</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">Top-5 v2</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">Top-5 v3</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:right;">&Delta; Top-5</th>
      <th style="padding:8px 8px;border:1px solid #1B365D;text-align:center;">Sig. Top-1<br>(v3 / v2 / n.s.)</th>
    </tr>
  </thead>
  <tbody>
    {fmt_row(s_all)}
    {fmt_row(s_both)}
    {fmt_row(s_clean, bold=True)}
  </tbody>
</table>

<h3 style="color:#1B365D;margin-top:16px;margin-bottom:6px;">Key Takeaways</h3>
<ul style="margin-top:4px;">
  <li><b>Macro parity hides large species-level trade-offs:</b> Across the 94 clean shared-vocabulary bird species, macro Top-1 is virtually tied (<b>{s_clean['t1_v2']*100:.1f}% vs. {s_clean['t1_v3']*100:.1f}%</b>) and Top-5 edges slightly higher for v3 (<b>{s_clean['t5_v2']*100:.1f}% vs. {s_clean['t5_v3']*100:.1f}%</b>), yet <b>{s_clean['v3_sig']} species</b> significantly favor v3 while <b>{s_clean['v2_sig']} species</b> significantly favor v2.</li>
  <li><b>Vocabulary expansion &amp; update gains:</b> v3 adds labels missing in v2 (e.g., Golden Jackal 58.8% Top-1, Pygmy Cormorant 35.0% Top-1), and upgrading <code>birdnet</code> from 1.3.0 &rarr; 1.5.0 raised Palestine Sunbird Top-1 from 39.9% &rarr; 49.8% (+9.9 pp) on the same 859 files.</li>
</ul>

<table style="border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 12px 0;">
  <tr>
    <td style="width:50%;vertical-align:top;padding:8px 12px;background:#f4faf7;border:1px solid #cde8db;">
      <b style="color:#1f8a70;">Largest v3 Top-1 Gains</b>
      <ul style="margin:6px 0 0 0;padding-left:18px;">{gains_li}</ul>
    </td>
    <td style="width:50%;vertical-align:top;padding:8px 12px;background:#fdf6f3;border:1px solid #f2d2c6;">
      <b style="color:#d95f3b;">Largest v2 Top-1 Advantages</b>
      <ul style="margin:6px 0 0 0;padding-left:18px;">{losses_li}</ul>
    </td>
  </tr>
</table>

<h3 style="color:#1B365D;margin-top:16px;margin-bottom:6px;">Dataset QA Findings Surfaced by the Run</h3>
<ul style="margin-top:4px;">
  <li><b>Wren folders (<code>eurasian_wren</code> &amp; <code>winter_wren</code>):</b> 498/498 identical MD5 hashes; BirdNET v3 classifies 92.4% (462/500) as North American Winter Wren (<i>Nannus hiemalis</i>) rather than Eurasian Wren (<i>Nannus troglodytes</i>).</li>
  <li><b>Short-toed Snake-Eagle (<code>..._2</code> folder):</b> 372/372 MD5 overlap with the main folder (+3 clips, plus 1 non-audio Google Doc named <code>metadata</code>).</li>
  <li><b>Great Reed Warbler (39-file folder):</b> 0.0% Top-1 in both models (mixed/noisy clips), whereas the main 500-file folder achieves 67.6% / 66.2%.</li>
</ul>

<h3 style="color:#1B365D;margin-top:16px;margin-bottom:6px;">Attached Files</h3>
<ul style="margin-top:4px;">
  <li><b>BirdNET_v2_vs_v3_test3_report.pdf</b> &mdash; 3-page visual summary (scatter plot, distributions, top-30 species swings, methods &amp; QA notes).</li>
  <li><b>BirdNET_v2_vs_v3_test3_results.xlsx</b> &mdash; Formatted multi-sheet workbook (Executive Summary, Per-Species Results with QA flags, Taxonomy Aliases, Data Dictionary).</li>
</ul>
<p style="font-size:12.5px;color:#555555;"><i>(The full 50,251-row per-file table is also saved locally and available on request.)</i></p>

<h3 style="color:#1B365D;margin-top:16px;margin-bottom:6px;">Proposed Next Steps to Discuss</h3>
<ol style="margin-top:4px;">
  <li>Run confusion analysis on key local species where v3 drops in Top-1 despite high Top-5 (e.g., White-spectacled Bulbul 89.8% Top-5) and test geographic species-list filtering for Israel.</li>
  <li>Clean/deduplicate the flagged Drive folders and split out the 6 noise folders as a dedicated false-positive benchmark.</li>
  <li>Evaluate calibrated precision-recall / F1 curves and transfer learning on BirdNET embeddings.</li>
</ol>

<p>Best regards,<br>Amir</p>
</body>
</html>"""


def main():
    raw = pd.read_csv(SPECIES_CSV)
    sp = raw[raw["species"] != "MACRO MEAN"].copy()
    sp["in_v2_labels"] = sp["in_v2_labels"].astype(str).str.lower().eq("true")
    sp["in_v3_labels"] = sp["in_v3_labels"].astype(str).str.lower().eq("true")
    sp["qa_note"] = sp["species"].map(lambda s: QA_FLAGS.get(s, ""))

    both = sp[sp["in_v2_labels"] & sp["in_v3_labels"]].copy()
    clean = sp[~sp["species"].isin(EXCLUDE_FROM_CLEAN_BIRD)].copy()

    summaries = [
        subset_stats(sp, "All Drive Folders (raw)"),
        subset_stats(both, "Shared Vocabulary (v2 & v3)"),
        subset_stats(clean, "Clean Bird-Only (94 spp.)"),
    ]

    # ---------- 1. Build Excel Workbook ----------
    summary_rows = [
        [("BirdNET v2.4.0 vs. v3.0 (ONNX) — Full Dataset Benchmark (test3)", 1)],
        [(f"Generated: {date.today().isoformat()}  |  Policy: MIN_CONF=0.0, TOP_N=5  |  Audio integrity: 50,251 common files, 0 skipped, 0 MD5 mismatches", 0)],
        [],
        [
            ("Evaluation Subset", 2), ("Folders", 2), ("Files", 2),
            ("Macro Top-1 v2", 2), ("Macro Top-1 v3", 2), ("Δ Top-1", 2),
            ("Macro Top-5 v2", 2), ("Macro Top-5 v3", 2), ("Δ Top-5", 2),
            ("Micro Top-1 v2", 2), ("Micro Top-1 v3", 2),
            ("v3 Sig. Wins", 2), ("v2 Sig. Wins", 2), ("No Sig. Diff", 2),
        ],
    ]
    for s in summaries:
        d1_style = 8 if s["t1_d"] > 0.005 else (9 if s["t1_d"] < -0.005 else 5)
        d5_style = 8 if s["t5_d"] > 0.005 else (9 if s["t5_d"] < -0.005 else 5)
        summary_rows.append([
            (s["subset"], 7), (s["folders"], 3), (s["files"], 3),
            (s["t1_v2"], 4), (s["t1_v3"], 4), (s["t1_d"], d1_style),
            (s["t5_v2"], 4), (s["t5_v3"], 4), (s["t5_d"], d5_style),
            (s["t1_v2_micro"], 4), (s["t1_v3_micro"], 4),
            (s["v3_sig"], 3), (s["v2_sig"], 3), (s["ns"], 3),
        ])

    summary_rows.extend([
        [],
        [("v3-Only Vocabulary Species (absent in BirdNET v2.4.0)", 7)],
        [("Species Folder", 2), ("Files", 2), ("Top-1 v2", 2), ("Top-1 v3", 2), ("Top-5 v3", 2)],
    ])
    for _, r in sp[(~sp["in_v2_labels"]) & sp["in_v3_labels"]].iterrows():
        summary_rows.append([
            (r["species"], 0), (int(r["files_common"]), 3),
            (float(r["top1_v2"]), 4), (float(r["top1_v3"]), 4), (float(r["top5_v3"]), 4),
        ])

    # Per-species sheet (sorted by clean status first, then descending delta)
    sp_sorted = sp.assign(_is_qa=sp["qa_note"].ne("")).sort_values(
        ["_is_qa", "top1_delta_v3_minus_v2"], ascending=[True, False]
    )
    species_rows = [[
        ("Display Name", 2), ("Folder Name", 2), ("Files", 2),
        ("In v2 Labels", 2), ("In v3 Labels", 2),
        ("Top-1 v2", 2), ("Top-1 v3", 2), ("Δ Top-1 (v3-v2)", 2),
        ("Top-1 Only v2", 2), ("Top-1 Only v3", 2), ("Top-1 McNemar p", 2),
        ("Top-5 v2", 2), ("Top-5 v3", 2), ("Δ Top-5 (v3-v2)", 2), ("Top-5 McNemar p", 2),
        ("Seg Top-1 v2", 2), ("Seg Top-1 v3", 2), ("MD5 Mismatch", 2), ("QA / Category Note", 2),
    ]]
    for _, r in sp_sorted.iterrows():
        d1 = float(r["top1_delta_v3_minus_v2"])
        p1 = float(r["top1_mcnemar_p"])
        d1_st = 8 if (d1 > 0 and p1 < 0.05) else (9 if (d1 < 0 and p1 < 0.05) else 5)
        d5 = float(r["top5_delta_v3_minus_v2"])
        p5 = float(r["top5_mcnemar_p"])
        d5_st = 8 if (d5 > 0 and p5 < 0.05) else (9 if (d5 < 0 and p5 < 0.05) else 5)
        qa_st = 10 if r["qa_note"] else 0
        species_rows.append([
            (pretty_species(r["species"]), 0),
            (r["species"], 0),
            (int(r["files_common"]), 3),
            (bool(r["in_v2_labels"]), 0),
            (bool(r["in_v3_labels"]), 0),
            (float(r["top1_v2"]), 4),
            (float(r["top1_v3"]), 4),
            (d1, d1_st),
            (int(r["top1_only_v2"]), 3),
            (int(r["top1_only_v3"]), 3),
            (p1, 6),
            (float(r["top5_v2"]), 4),
            (float(r["top5_v3"]), 4),
            (d5, d5_st),
            (p5, 6),
            (float(r["seg_top1_v2"]), 4),
            (float(r["seg_top1_v3"]), 4),
            (int(r["md5_mismatch"]), 3),
            (r["qa_note"], qa_st),
        ])

    # Taxonomy Aliases sheet
    alias_rows = [[("Folder Name", 2), ("BirdNET v2 Target", 2), ("BirdNET v3 Target", 2)]]
    with open(ALIASES_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            alias_rows.append([(row["folder"], 0), (row["v2_name"], 0), (row["v3_name"], 0)])

    # Data Dictionary sheet
    legend_rows = [[("Metric / Column", 2), ("Description", 2)]]
    with open(LEGEND_TXT, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("* ") and ":" in line:
                k, v = line[2:].split(":", 1)
                legend_rows.append([(k.strip(), 7), (v.strip(), 0)])
    legend_rows.append([("QA / Category Note", 7), ("Dataset quality-assurance note (duplicates, mislabeled folders, non-bird classes, v3-only species).", 0)])

    build_xlsx(OUT_XLSX, [
        ("Executive Summary", summary_rows, [32, 10, 11, 14, 14, 12, 14, 14, 12, 14, 14, 13, 13, 13], 4),
        ("Per-Species Results", species_rows, [26, 46, 9, 11, 11, 11, 11, 14, 12, 12, 14, 11, 11, 14, 14, 12, 12, 12, 58], 1),
        ("Taxonomy Aliases", alias_rows, [48, 28, 34], 1),
        ("Data Dictionary", legend_rows, [26, 95], 1),
    ])
    logger.info("Saved Excel workbook: %s", OUT_XLSX)

    # ---------- 2. Build PDF Report ----------
    build_pdf(OUT_PDF, sp, both, clean, summaries, SCRATCH_DIR)
    logger.info("Saved PDF report: %s", OUT_PDF)

    # ---------- 3. Build HTML Email Body ----------
    swing_pool = both[~both["species"].isin({
        "eurasian_wren_troglodytes_troglodytes",
        "winter_wren_troglodytes_troglodytes",
        "short_toed_snake_eagle Circaetus_gallicus_2",
        "great_reed_warbler_acrocephalus_arundinaceus",
    })].copy()
    top_gains = swing_pool.sort_values("top1_delta_v3_minus_v2", ascending=False)
    top_losses = swing_pool.sort_values("top1_delta_v3_minus_v2", ascending=True)
    with open(OUT_EMAIL_HTML, "w", encoding="utf-8") as f:
        f.write(build_email_html(summaries, top_gains, top_losses))
    logger.info("Saved email HTML: %s", OUT_EMAIL_HTML)

    for s in summaries:
        logger.info(
            "SUMMARY %s: folders=%d files=%d top1=%.1f%%->%.1f%% (%+.1fpp) top5=%.1f%%->%.1f%% (%+.1fpp) sig=%d/%d/%d",
            s["subset"], s["folders"], s["files"],
            s["t1_v2"]*100, s["t1_v3"]*100, s["t1_d"]*100,
            s["t5_v2"]*100, s["t5_v3"]*100, s["t5_d"]*100,
            s["v3_sig"], s["v2_sig"], s["ns"],
        )


if __name__ == "__main__":
    main()
