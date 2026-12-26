#!/usr/bin/env python3
r"""
Thermal-Mamba V5 Upgraded Multi-Baseline Qualitative & Physical-Scale Pore Comparison Suite
Project: biyesheji-thermal-mamba-2026 (Family M, Stage M5)
Purpose:
  1. FigQual_1_MultiBaseline_GradCAM_Comparison:
     Apples-to-apples spatial attribution heatmap (Grad-CAM / LayerCAM, 3-seed ensemble mean)
     comparison across ALL 5 deep architectures (ResNet-18, CNN-BiLSTM, PyroNet-2D, TM-V4d, TM-V5e)
     on both MSU Ti-6Al-4V DED pyrometer frames (with 3.53x vertical stripe noise & 16.0 um/px scale)
     and Aalto 316L LPBF Optical Tomography unseen builds (with official Pascal-VOC XML <bndbox>).
  2. FigQual_2_Realistic_PoreSize_Physical_Comparison:
     Physically calibrated 1:1 object-plane scale (16.0 um/pixel, 1.536 x 1.536 mm ROI, Marshall et al. 2016)
     comparison between in-situ melt-pool temperature fields, Nikon XT H225 XCT equivalent dark pore void
     cross-sections, and 5 models' reconstructed pore cross-sections with explicit crimson under-estimation
     annuli (///), cobalt over-estimation halos (\\\), caliper dimensions, and 2D area errors.
  3. FigQual_3_FullWall_CScan_and_All17Pores_Lineup:
     Zero-cherry-picking full S4 / S4_Buf1L chronological online monitoring (Layers 25-60, 927 frames,
     ALL 17/17 real steady-state pores): (a) 2D thin-wall C-scan cross-section, (b) 5-model x 17-pore
     1:1 physical-scale pore cross-section matrix, and (c) per-pore signed diameter error trajectory.
  4. FigQual_4_Aalto_LPBF_OT_ObjectBoxes_Comparison:
     4 unseen-build (A3_LOBO3F) Aalto 316L LPBF Optical Tomography test layers comparing official
     XML defect bounding boxes against ResNet-18, CNN-BiLSTM, TM-V4d, and TM-V5e Grad-CAM + severity gauges.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle, Wedge
import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures_qualitative_v5"
DEFAULT_PAYLOAD = Path(
    r"C:\Users\WangAnChuan\.gemini\antigravity\brain\0b9adfa0-3c46-45c1-ae82-0768bc73dadd\scratch\qual_v5_v2_payload.npz"
)

# Verified object-plane spatial resolution of Stratonics ThermaViz 752x480 pyrometer (Marshall et al., 2016)
UM_PER_PX = 16.0
PX_PER_UM = 1.0 / UM_PER_PX  # 0.0625 px/um -> 1000 um = 62.5 px, 500 um = 31.25 px

C_V5 = "#C2410C"
C_V4 = "#D97706"
C_RES = "#0284C7"
C_BIL = "#7C3AED"
C_PYR = "#0D9488"
C_TP = "#15803D"
C_ERR = "#DC2626"
C_OVER = "#2563EB"
C_VOID = "#111827"
C_METAL = "#E2E8F0"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 8.6,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_all(fig: plt.Figure, stem: str) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in (".png", ".pdf", ".svg"):
        p = FIG_DIR / f"{stem}{ext}"
        if ext == ".png":
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.14)
        else:
            fig.savefig(p, bbox_inches="tight", pad_inches=0.14)
        out.append(p)
    plt.close(fig)
    return out


def extract_zoom_crop(img: np.ndarray, r0: int, c0: int, half: int = 48) -> tuple[np.ndarray, float, float]:
    H, W = img.shape
    r_start = max(0, min(H - 2 * half, r0 - half))
    c_start = max(0, min(W - 2 * half, c0 - half))
    crop = img[r_start:r_start + 2 * half, c_start:c_start + 2 * half]
    return crop, float(c0 - c_start), float(r0 - r_start)


def draw_status_pill(ax: plt.Axes, text: str, bg_color: str, y_pos: float = 0.965, fs: float = 7.3) -> None:
    ax.text(
        0.50,
        y_pos,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fs,
        fontweight="bold",
        color="#FFFFFF",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": bg_color, "edgecolor": "#FFFFFF", "lw": 0.65, "alpha": 0.94},
        zorder=14,
    )


def draw_bottom_metric(ax: plt.Axes, text: str, edge_col: str = "#CBD5E1", txt_col: str = "#0F172A", fs: float = 7.0) -> None:
    ax.text(
        0.50,
        0.028,
        text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=fs,
        fontweight="bold",
        color=txt_col,
        bbox={"boxstyle": "round,pad=0.19", "facecolor": "#FFFFFF", "edgecolor": edge_col, "lw": 0.95, "alpha": 0.94},
        zorder=14,
    )


def draw_scale_bar(ax: plt.Axes, bar_um: float, total_px_w: int, total_px_h: int, color: str = "#FFFFFF", y_frac: float = 0.82) -> None:
    import matplotlib.patheffects as pe
    bar_px = bar_um * PX_PER_UM
    x0 = total_px_w * 0.06
    y0 = total_px_h * y_frac
    halo = "#0F172A" if color.upper() == "#FFFFFF" else "#FFFFFF"
    stroke = [pe.withStroke(linewidth=2.2, foreground=halo)]
    ax.plot([x0, x0 + bar_px], [y0, y0], color=color, linewidth=2.4, solid_capstyle="butt", zorder=13, path_effects=stroke)
    ax.plot([x0, x0], [y0 - 2.0, y0 + 2.0], color=color, linewidth=1.4, zorder=13, path_effects=stroke)
    ax.plot([x0 + bar_px, x0 + bar_px], [y0 - 2.0, y0 + 2.0], color=color, linewidth=1.4, zorder=13, path_effects=stroke)
    lbl = f"{bar_um / 1000.0:.1f} mm" if bar_um >= 1000.0 else f"{int(bar_um)} µm"
    ax.text(
        x0 + 0.5 * bar_px,
        y0 - total_px_h * 0.025,
        lbl,
        ha="center",
        va="bottom",
        fontsize=6.7,
        fontweight="bold",
        color=color,
        path_effects=stroke,
        zorder=13,
    )


def draw_xml_boxes(ax: plt.Axes, boxes: list[dict], edge_col: str = "#22D3EE", pad_px: float = 1.8, lw: float = 1.7) -> None:
    import matplotlib.patheffects as pe
    for k, b in enumerate(boxes, start=1):
        w = max(3.6, (b["xmax"] - b["xmin"]) + 2 * pad_px)
        h = max(3.6, (b["ymax"] - b["ymin"]) + 2 * pad_px)
        x0, y0 = b["xmin"] - pad_px, b["ymin"] - pad_px
        ax.add_patch(
            Rectangle(
                (x0, y0),
                w,
                h,
                fill=False,
                edgecolor=edge_col,
                linewidth=lw,
                linestyle="-",
                path_effects=[pe.withStroke(linewidth=lw + 1.1, foreground="#0F172A")],
                zorder=10,
            )
        )
        ax.text(
            x0 - 1.5,
            y0 + 0.5 * h,
            f"#{k}",
            ha="right",
            va="center",
            fontsize=6.1,
            fontweight="bold",
            color=edge_col,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="#0F172A")],
            zorder=11,
        )


def overlay_decision_cam_on_gray(
    ax: plt.Axes,
    base_gray: np.ndarray,
    cam: np.ndarray,
    det: int,
    prob: float,
    vmin_g: float,
    vmax_g: float,
) -> np.ndarray:
    """
    Confidence & Decision-Modulated Attribution Overlay:
    - Alarmed cells (det == 1, i.e. TP or FP): vivid high-contrast heatmap weighted by confidence.
    - Non-alarmed cells (det == 0, i.e. TN or FN): strongly cooled/dimmed (<0.28) so normal or
      missed frames never display misleading bright-red hot spots.
    """
    ax.imshow(base_gray, cmap="gray", vmin=vmin_g, vmax=vmax_g)
    c_norm = np.clip(cam, 0.0, 1.0)
    if det == 1:
        eff = np.clip(c_norm * (0.42 + 0.58 * prob), 0.0, 1.0)
        rgba = plt.cm.turbo(eff)
        rgba[..., 3] = np.clip((eff - 0.16) / 0.84, 0.0, 1.0) * 0.84
        ax.imshow(rgba, zorder=4)
        if float(eff.max()) > 0.58:
            ax.contour(eff, levels=[0.58], colors=["#FFFFFF"], linewidths=0.85, linestyles=":", zorder=5)
    else:
        # Sub-threshold non-alarmed state: dim cool residual so eye immediately sees 'not triggered'!
        eff = np.clip(c_norm * max(0.12, prob) * 0.45, 0.0, 0.28)
        rgba = plt.cm.Blues(eff / 0.35)
        rgba[..., 3] = np.clip((c_norm - 0.30) / 0.70, 0.0, 1.0) * 0.26
        ax.imshow(rgba, zorder=4)
    return c_norm


def draw_per_box_hit_or_miss(
    ax: plt.Axes,
    boxes: list[dict],
    cam: np.ndarray,
    det: int,
    pad_px: float = 1.9,
    hit_cam_thresh: float = 0.25,
) -> tuple[int, int]:
    """
    Evaluates each official GT <bndbox> individually against the model's spatial CAM & alarm decision:
    - Hit box (det == 1 and local peak CAM >= hit_cam_thresh): bright emerald-green solid box + '√'.
    - Missed box (det == 0 or local peak CAM < hit_cam_thresh): bright crimson-red dashed box + red tint + '×漏'.
    Returns (n_hit, n_miss).
    """
    import matplotlib.patheffects as pe
    H, W = cam.shape
    n_hit, n_miss = 0, 0
    for b in boxes:
        r0 = max(0, int(np.floor(b["ymin"])) - 2)
        r1 = min(H, int(np.ceil(b["ymax"])) + 3)
        c0 = max(0, int(np.floor(b["xmin"])) - 2)
        c1 = min(W, int(np.ceil(b["xmax"])) + 3)
        peak = float(cam[r0:r1, c0:c1].max()) if (r1 > r0 and c1 > c0) else 0.0
        is_hit = (det == 1) and (peak >= hit_cam_thresh)

        w = max(3.8, (b["xmax"] - b["xmin"]) + 2 * pad_px)
        h = max(3.8, (b["ymax"] - b["ymin"]) + 2 * pad_px)
        x0, y0 = b["xmin"] - pad_px, b["ymin"] - pad_px

        if is_hit:
            n_hit += 1
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    w,
                    h,
                    fill=False,
                    edgecolor="#22C55E",
                    linewidth=2.0,
                    linestyle="-",
                    path_effects=[pe.withStroke(linewidth=3.1, foreground="#052E16")],
                    zorder=10,
                )
            )
            ax.text(
                x0 - 1.3,
                y0 + 0.5 * h,
                "√",
                ha="right",
                va="center",
                fontsize=6.6,
                fontweight="bold",
                color="#4ADE80",
                path_effects=[pe.withStroke(linewidth=2.2, foreground="#052E16")],
                zorder=11,
            )
        else:
            n_miss += 1
            ax.add_patch(
                Rectangle((x0, y0), w, h, facecolor="#EF4444", edgecolor="none", alpha=0.22, zorder=9)
            )
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    w,
                    h,
                    fill=False,
                    edgecolor="#FF3B5C",
                    linewidth=2.0,
                    linestyle="--",
                    path_effects=[pe.withStroke(linewidth=3.1, foreground="#FFFFFF")],
                    zorder=10,
                )
            )
            ax.text(
                x0 - 1.3,
                y0 + 0.5 * h,
                "×漏",
                ha="right",
                va="center",
                fontsize=5.9,
                fontweight="bold",
                color="#FFE4E6",
                bbox={"boxstyle": "round,pad=0.10", "facecolor": "#DC2626", "edgecolor": "#FFFFFF", "lw": 0.5, "alpha": 0.92},
                zorder=11,
            )
    return n_hit, n_miss


def draw_fp_connected_boxes(ax: plt.Axes, cam: np.ndarray, cam_thresh: float = 0.58, min_area_px: int = 26, max_boxes: int = 3) -> int:
    """
    On false-positive negative frames (y_true == 0, det == 1), extracts connected high-activation
    false-alarm artifact blobs and draws explicit crimson dashed '×误检' boxes around them.
    """
    H, W = cam.shape
    mask = cam >= cam_thresh
    labeled, n_cc = cc_label(mask)
    comps = []
    for cid in range(1, n_cc + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) >= min_area_px:
            comps.append((float(cam[ys, xs].max()), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    comps.sort(key=lambda t: t[0], reverse=True)
    comps = comps[:max_boxes]
    if not comps and float(cam.max()) > 0.35:
        rm, cm = np.unravel_index(int(np.argmax(cam)), cam.shape)
        comps = [(float(cam.max()), max(2, cm - 10), max(2, rm - 10), min(W - 3, cm + 10), min(H - 3, rm + 10))]

    for idx, (_, x0, y0, x1, y1) in enumerate(comps):
        w = max(8, x1 - x0)
        h = max(8, y1 - y0)
        ax.add_patch(
            Rectangle((x0, y0), w, h, facecolor="#F43F5E", edgecolor="none", alpha=0.14, zorder=8)
        )
        ax.add_patch(
            Rectangle((x0, y0), w, h, fill=False, edgecolor="#FF2E4C", linewidth=1.8, linestyle="--", zorder=10)
        )
        ty = max(H * 0.16, min(H * 0.80, float(y0) - 2.0 if y0 > H * 0.25 else float(y1) + 8.0))
        tx = max(W * 0.14, min(W * 0.86, 0.5 * (x0 + x1)))
        ax.text(
            tx,
            ty,
            f"×误检#{idx+1}",
            ha="center",
            va="center",
            fontsize=5.9,
            fontweight="bold",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#DC2626", "edgecolor": "#FFFFFF", "lw": 0.55, "alpha": 0.92},
            zorder=11,
        )
    return len(comps)


def style_diagnostic_border(ax: plt.Axes, status_kind: str, is_v5: bool = False) -> None:
    """Color-codes panel borders: red=error(FN/FP), amber=partial box miss, green/warm-orange=clean pass/full hit."""
    if status_kind == "error":
        col, lw = C_ERR, 2.3
    elif status_kind == "partial":
        col, lw = "#D97706", 2.0
    elif is_v5:
        col, lw = C_V5, 2.3
    else:
        col, lw = "#16A34A", 1.35
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(col)
        sp.set_linewidth(lw)


# =============================================================================
# Figure 1: 5-Model Apples-to-Apples Grad-CAM / LayerCAM Spatial Attribution
# =============================================================================
def plot_fig_qual1_multibaseline_gradcam(payload: dict, meta: dict) -> list[Path]:
    msu_map = {c["case_id"]: c for c in meta["msu_cases"]}
    aal_map = {a["case_id"]: a for a in meta["aalto_cases"]}

    rows_spec = [
        ("msu", msu_map["MCase2_S4_SmallMP_Overest"], "MSU 工况 A (S4 测试)\n稳态层折返大孔\nFrame 691 | Layer 26\nXCT真值: 964.8 µm"),
        ("msu", msu_map["MCase5_S4_StripeNoise_Neg"], "MSU 工况 B (S4 测试)\n3.53×强条纹无孔帧\nFrame 1421 | Layer 54\nXCT真值: 无孔 (0 µm)"),
        ("aalto", aal_map["ACase3_Build2_SevereCluster"], "Aalto 未见构件 B2\n(A3_LOBO 跨构件测试)\nLayer 986 | 4处XML框\n真值严重度: 206.1"),
        ("aalto", aal_map["ACase4_Unseen_Good_AntiFP"], "Aalto 未见构件 B0\n(A3_LOBO 跨构件测试)\nLayer 857 | 0处缺陷框\n真值: 正常良品 (0.0)"),
    ]

    col_models = [
        ("gt", "① 原始传感器热像\n+ XCT圆 / 官方XML真值", "#0F172A"),
        ("resnet18", "② ResNet-18 (11.3M)\n空间归因热力图 (Grad-CAM)", C_RES),
        ("bilstm", "③ CNN-BiLSTM (0.12M)\n空间归因热力图 (LayerCAM)", C_BIL),
        ("pyronet", "④ PyroNet-2D (0.43M)\n空间归因热力图 (Grad-CAM)", C_PYR),
        ("v4d", "⑤ 前代 TM-V4d (0.45M)\n1D-BiMamba 归因热力图", C_V4),
        ("v5e", "⑥ 本文 TM-V5e (0.19M)\n去条纹对齐+2D十字Mamba", C_V5),
    ]

    fig, axes = plt.subplots(4, 6, figsize=(16.8, 10.9), gridspec_kw={"wspace": 0.09, "hspace": 0.16})

    for r_i, (dkind, rec, rtitle) in enumerate(rows_spec):
        cid = rec["case_id"]
        y_true = int(rec["y_true"])

        if dkind == "msu":
            pyro_c = payload[f"{cid}_pyro_c"]  # (200, 201)
            H, W = pyro_c.shape
            r0, c0 = int(rec["row_0based"]), int(rec["col_0based"])
            d_true = float(rec["size_true_um"])

            # Col 0: Raw pyrometer
            ax0 = axes[r_i, 0]
            ax0.imshow(pyro_c, cmap="inferno", vmin=1000.0, vmax=1830.0)
            draw_scale_bar(ax0, 1000.0, W, H, color="#FFFFFF", y_frac=0.83)
            if y_true == 1:
                ax0.add_patch(
                    Circle((c0, r0), radius=0.5 * d_true * PX_PER_UM, fill=False, edgecolor="#22D3EE", linestyle="--", linewidth=1.7, zorder=9)
                )
                ax0.scatter([c0], [r0], marker="+", s=45, color="#22D3EE", linewidths=1.2, zorder=10)
                draw_status_pill(ax0, f"XCT 真值: 有孔 {d_true:.1f} µm", "#0F172A")
            else:
                draw_status_pill(ax0, "XCT 真值: 无孔致密金属", C_TP)
            draw_bottom_metric(ax0, f"峰值 {rec['tmax_c']:.0f}°C | 16 µm/px (3.2×3.2 mm)")

            for c_i, (mkey, _, mcol) in enumerate(col_models[1:], start=1):
                axm = axes[r_i, c_i]
                cam = payload[f"{cid}_cam_{mkey}"]
                det = int(rec[f"{mkey}_det"])
                prob = float(rec[f"{mkey}_prob"])
                d_pred = float(rec[f"{mkey}_size_um"])

                overlay_decision_cam_on_gray(axm, pyro_c, cam, det=det, prob=prob, vmin_g=1020.0, vmax_g=1830.0)
                if mkey == "v5e" and rec.get("roi_box_raw") is not None:
                    bx, by, bw, bh = rec["roi_box_raw"]
                    axm.add_patch(
                        Rectangle((bx, by), bw, bh, fill=False, edgecolor="#FDE047", linestyle=":", linewidth=1.25, zorder=8)
                    )

                if y_true == 1:
                    r_px = 0.5 * d_true * PX_PER_UM
                    if det == 1:
                        axm.add_patch(
                            Circle((c0, r0), radius=r_px, fill=False, edgecolor="#22C55E", linestyle="-", linewidth=1.9, zorder=9)
                        )
                        draw_status_pill(axm, f"√ 命中 1/1 孔 | P={prob:.2f}", C_TP)
                        err = d_pred - d_true
                        draw_bottom_metric(axm, f"预测 {d_pred:.0f} µm ({err:+.0f} µm)", edge_col=mcol if mkey == "v5e" else "#CBD5E1")
                        style_diagnostic_border(axm, "ok", is_v5=(mkey == "v5e"))
                    else:
                        axm.add_patch(Circle((c0, r0), radius=r_px, facecolor="#EF4444", edgecolor="none", alpha=0.22, zorder=8))
                        axm.add_patch(
                            Circle((c0, r0), radius=r_px, fill=False, edgecolor="#FF3B5C", linestyle="--", linewidth=2.1, zorder=9)
                        )
                        draw_status_pill(axm, f"× 漏检 1/1 孔 (FN) | P={prob:.2f}", C_ERR)
                        draw_bottom_metric(axm, f"低于报警阈值 (潜预测 {d_pred:.0f} µm)", edge_col=C_ERR, txt_col=C_ERR)
                        style_diagnostic_border(axm, "error")
                else:
                    if det == 1:
                        n_fp = draw_fp_connected_boxes(axm, cam, cam_thresh=0.58, min_area_px=60, max_boxes=2)
                        draw_status_pill(axm, f"× 误检 {n_fp} 处条纹区 (FP) | P={prob:.2f}", C_ERR, fs=7.0)
                        draw_bottom_metric(axm, f"条纹噪声致虚报 {d_pred:.0f} µm 假孔!", edge_col=C_ERR, txt_col=C_ERR)
                        style_diagnostic_border(axm, "error")
                    else:
                        draw_status_pill(axm, f"√ 0 误检 · 无孔通过 (TN) | P={prob:.2f}", C_TP, fs=6.95)
                        draw_bottom_metric(axm, "热力静默冷却 | 零误报通过", edge_col=C_TP if mkey == "v5e" else "#CBD5E1")
                        style_diagnostic_border(axm, "ok", is_v5=(mkey == "v5e"))

        else:
            ot_img = payload[f"{cid}_x3ch"][0]  # (128, 128)
            boxes = rec["boxes"]
            sev_gt = float(rec["sev_true"])
            vmax_ot = max(0.55, float(np.quantile(ot_img, 0.998)))

            ax0 = axes[r_i, 0]
            ax0.imshow(ot_img, cmap="magma", vmin=0.04, vmax=vmax_ot)
            draw_xml_boxes(ax0, boxes, edge_col="#22D3EE", lw=1.7)
            if y_true == 1:
                draw_status_pill(ax0, f"官方XML真值: 共 {len(boxes)} 处缺陷框", "#0F172A")
                draw_bottom_metric(ax0, f"真值严重度 Sev = {sev_gt:.1f}")
            else:
                draw_status_pill(ax0, "官方XML真值: 0 处缺陷框", C_TP)
                draw_bottom_metric(ax0, "无缺陷良品 (正常激光扫描纹)")

            for c_i, (mkey, _, mcol) in enumerate(col_models[1:], start=1):
                axm = axes[r_i, c_i]
                cam = payload[f"{cid}_cam_{mkey}"]
                det = int(rec[f"{mkey}_det"])
                prob = float(rec[f"{mkey}_prob"])
                sev_p = float(rec[f"{mkey}_sev"])

                overlay_decision_cam_on_gray(axm, ot_img, cam, det=det, prob=prob, vmin_g=0.04, vmax_g=vmax_ot)
                if y_true == 1:
                    n_tot = len(boxes)
                    n_hit, n_miss = draw_per_box_hit_or_miss(axm, boxes, cam, det=det, hit_cam_thresh=0.25)
                    if det == 0:
                        draw_status_pill(axm, f"× 漏检 {n_miss}/{n_tot} 框 (FN) | P={prob:.2f}", C_ERR, fs=7.0)
                        draw_bottom_metric(axm, f"整层未报警 | 漏掉全部 {n_miss} 框", edge_col=C_ERR, txt_col=C_ERR)
                        style_diagnostic_border(axm, "error")
                    elif n_miss > 0:
                        draw_status_pill(axm, f"△ 命中 {n_hit}/{n_tot} | 漏 {n_miss} 框 | P={prob:.2f}", "#D97706", fs=6.95)
                        draw_bottom_metric(axm, f"局部漏 {n_miss} 框 → 严重度坍缩 {sev_p:.0f} vs {sev_gt:.0f}", edge_col="#D97706", txt_col="#92400E", fs=6.65)
                        style_diagnostic_border(axm, "partial")
                    else:
                        draw_status_pill(axm, f"√ 命中 {n_hit}/{n_tot} 框 (0漏检) | P={prob:.2f}", C_TP, fs=6.95)
                        draw_bottom_metric(axm, f"全部 {n_tot} 框激活 | 严重度 {sev_p:.0f} vs {sev_gt:.0f}", edge_col=mcol if mkey == "v5e" else "#16A34A", fs=6.75)
                        style_diagnostic_border(axm, "ok", is_v5=(mkey == "v5e"))
                else:
                    if det == 1:
                        n_fp = draw_fp_connected_boxes(axm, cam, cam_thresh=0.58, min_area_px=26, max_boxes=3)
                        draw_status_pill(axm, f"× 误检 {n_fp} 处扫描区 (FP) | P={prob:.2f}", C_ERR, fs=6.95)
                        draw_bottom_metric(axm, f"跨构件漂移虚报 {n_fp} 处假缺陷!", edge_col=C_ERR, txt_col=C_ERR)
                        style_diagnostic_border(axm, "error")
                    else:
                        draw_status_pill(axm, f"√ 0 误检 · 正常良品 (TN)", C_TP, fs=7.0)
                        draw_bottom_metric(axm, "热力静默冷却 | SG-VC 零误报", edge_col=C_TP if mkey == "v5e" else "#CBD5E1")
                        style_diagnostic_border(axm, "ok", is_v5=(mkey == "v5e"))

        axes[r_i, 0].set_ylabel(
            rtitle,
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            rotation=0,
            labelpad=62,
            va="center",
            ha="center",
        )
        for sp in axes[r_i, 0].spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.3)
            sp.set_color("#0F172A")

    for c_i, (mkey, htxt, hcol) in enumerate(col_models):
        axes[0, c_i].set_title(htxt, fontsize=8.9, fontweight="bold", color=C_V5 if mkey == "v5e" else "#0F172A", pad=8)
        for r_i in range(4):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    # Colorbar + high-contrast visual key
    cax = fig.add_axes([0.13, 0.072, 0.36, 0.013])
    sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("置信度调制有效激活强度 M(u,v) ∈ [0, 1]（未报警自动冷却熄灭）", fontsize=7.8, fontweight="bold")
    cb.outline.set_edgecolor("#64748B")

    key_handles = [
        Patch(facecolor="none", edgecolor="#22C55E", lw=2.0, label="绿实线框 (√) = 命中真实缺陷框"),
        Patch(facecolor="#FCA5A5", edgecolor="#FF3B5C", lw=1.8, ls="--", label="红虚线框 (×漏) = 漏检真实缺陷框 (漏几个标几个)"),
        Patch(facecolor="#FECDD3", edgecolor="#FF2E4C", lw=1.8, ls="--", label="红虚线框 (×误检#k) = 无缺陷帧假阳性误检伪影区"),
    ]
    fig.legend(
        handles=key_handles,
        loc="lower left",
        bbox_to_anchor=(0.52, 0.046),
        ncol=1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=7.4,
    )

    fig.text(
        0.52,
        0.002,
        "注：②–⑥ 列显示置信度调制有效归因热力图（报警帧显示完整 Grad-CAM/LayerCAM 热斑，未报警帧压暗冷却）。逐框判定准则（弱监督归因诊断）：整层未过验证集阈值（FN）时该层全部真值框标为红虚线“×漏”；\n"
        "整层报警时，框内峰值 CAM ≥ 0.25 标为绿实线命中框“√”，< 0.25 标为局部漏响应红虚线框“×漏”（如第3行⑤列 TM-V4d 漏掉左下 2 框）；无缺陷帧误报（FP）时对 CAM ≥ 0.58 的高激活伪影连通域标出“×误检”红框。",
        ha="center",
        va="bottom",
        fontsize=7.65,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.85},
    )
    fig.suptitle(
        "五类深度模型同口径空间特征归因热力图（Grad-CAM / LayerCAM）高反差对比：逐框命中/漏检与伪影误检区显式定位",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
        x=0.52,
    )
    fig.subplots_adjust(bottom=0.122)
    return save_all(fig, "FigQual_1_MultiBaseline_GradCAM_Comparison")


# =============================================================================
# Figure 2: Realistic Physical-Scale (16 um/px) XCT Equivalent Pore Cross-Section
# =============================================================================
def draw_metallic_xct_plate(ax: plt.Axes, roi_px: int = 96) -> None:
    """Renders clean, calibrated Ti-6Al-4V metallographic / XCT cross-section plate (1.536 x 1.536 mm)."""
    yy, xx = np.mgrid[0:roi_px, 0:roi_px]
    # Deterministic micro-brushed metallic background texture (pure visual plate, zero random noise)
    tex = 0.885 + 0.018 * np.sin((xx * 0.35 + yy * 0.12)) + 0.010 * np.cos(yy * 0.9)
    rgb = np.stack([tex * 0.95, tex * 0.97, tex * 1.00], axis=-1)
    ax.imshow(np.clip(rgb, 0.0, 1.0), extent=[0, roi_px, roi_px, 0], zorder=1)
    # 250 um (15.625 px) subtle engineering reticle lines
    step_px = 250.0 * PX_PER_UM
    for g in np.arange(step_px, roi_px, step_px):
        ax.axhline(g, color="#94A3B8", linestyle=":", linewidth=0.55, alpha=0.55, zorder=2)
        ax.axvline(g, color="#94A3B8", linestyle=":", linewidth=0.55, alpha=0.55, zorder=2)


def draw_caliper_dimension(ax: plt.Axes, cx: float, cy: float, r_px: float, label_txt: str, col: str = "#0F172A", y_off: float = 0.0) -> None:
    if r_px < 4.0:
        return
    yc = cy + y_off
    ax.annotate(
        "",
        xy=(cx - r_px, yc),
        xytext=(cx + r_px, yc),
        arrowprops={"arrowstyle": "<->", "color": col, "lw": 1.15, "shrinkA": 0, "shrinkB": 0},
        zorder=11,
    )
    ax.text(
        cx,
        yc - 2.2,
        label_txt,
        ha="center",
        va="bottom",
        fontsize=6.7,
        fontweight="bold",
        color="#FFFFFF",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": col, "edgecolor": "none", "alpha": 0.88},
        zorder=12,
    )


def plot_fig_qual2_realistic_poresize(payload: dict, msu_cases: list[dict]) -> list[Path]:
    """5 Regimes x 7 Columns realistic 1:1 physical-scale (16 um/px) XCT pore void & error-annulus comparison."""
    ROI_HALF = 48
    ROI_PX = ROI_HALF * 2  # 96 px * 16.0 um/px = 1536 um = 1.536 mm exact FOV!

    row_labels = [
        "工况 1 (S4_Buf1L 测试)\n隔层在线前推·边界大孔\nFrame 750 | Layer 28\nXCT真值: 970.2 µm",
        "工况 2 (S4 在线测试)\n极小熔池(118px)折返孔\nFrame 691 | Layer 26\nXCT真值: 964.8 µm",
        "工况 3 (S4 在线测试)\n高层热累积区端头大孔\nFrame 1446 | Layer 56\nXCT真值: 969.5 µm",
        "工况 4 (S_Layer5F 测试)\n冷基板强热沉过渡微孔\nFrame 52 | Layer 3\nXCT真值: 301.7 µm",
        "工况 5 (S4 在线测试)\n强纵向条纹无孔致密金属\nFrame 1421 | Layer 54\nXCT真值: 无孔 (0 µm)",
    ]
    col_specs = [
        ("pyro", "① 原位熔池热像 (°C)\n(1.54×1.54 mm 真实视场)", "#0F172A"),
        ("gt", "② Nikon XCT 金标准\n真实等效孔隙暗腔截面", "#0F172A"),
        ("resnet18", "③ ResNet-18 (11.3M)\n重构孔隙截面与误差环", C_RES),
        ("bilstm", "④ CNN-BiLSTM (0.12M)\n重构孔隙截面与误差环", C_BIL),
        ("pyronet", "⑤ PyroNet-2D (0.43M)\n重构孔隙截面与误差环", C_PYR),
        ("v4d", "⑥ 前代 TM-V4d (0.45M)\n重构孔隙截面 (Hurdle坍缩)", C_V4),
        ("v5e", "⑦ 本文 TM-V5e (0.19M)\nPC-QDS 条件分位数重构", C_V5),
    ]

    fig, axes = plt.subplots(5, 7, figsize=(17.8, 12.6), gridspec_kw={"wspace": 0.08, "hspace": 0.15})

    for r_i, rec in enumerate(msu_cases):
        cid = rec["case_id"]
        pyro_c = payload[f"{cid}_pyro_c"]
        r0, c0 = int(rec["row_0based"]), int(rec["col_0based"])
        y_true = int(rec["y_true"])
        d_true = float(rec["size_true_um"])
        r_gt_px = 0.5 * d_true * PX_PER_UM

        zoom_img, cx_z, cy_z = extract_zoom_crop(pyro_c, r0, c0, half=ROI_HALF)

        # Col 0: Real Pyrometer 1.54x1.54 mm Crop + 1630°C Liquidus Contour + 500 um Scale Bar
        ax0 = axes[r_i, 0]
        ax0.imshow(zoom_img, cmap="inferno", vmin=1050.0, vmax=1830.0, extent=[0, ROI_PX, ROI_PX, 0])
        if float(zoom_img.max()) > 1630.0 and float(zoom_img.min()) < 1630.0:
            ax0.contour(
                np.arange(ROI_PX) + 0.5,
                np.arange(ROI_PX) + 0.5,
                zoom_img,
                levels=[1630.0],
                colors=["#38BDF8"],
                linewidths=1.1,
                linestyles=":",
                zorder=6,
            )
        if y_true == 1:
            ax0.add_patch(
                Circle((cx_z, cy_z), radius=r_gt_px, fill=False, edgecolor="#FFFFFF", linestyle="--", linewidth=1.6, zorder=8)
            )
        draw_scale_bar(ax0, 500.0, ROI_PX, ROI_PX, color="#FFFFFF", y_frac=0.845)
        draw_status_pill(ax0, f"峰值 {rec['tmax_c']:.0f}°C | 熔池 {rec['mp_area_px']:.0f}px", "#1E293B", fs=7.0)
        draw_bottom_metric(ax0, "蓝点线 = 1630°C 固液相变线", fs=6.7)

        # Col 1: Nikon XCT Ground-Truth Equivalent Dark Void Cross-Section (centered at 48, 48)
        ax1 = axes[r_i, 1]
        draw_metallic_xct_plate(ax1, ROI_PX)
        cx_m, cy_m = 48.0, 48.0
        draw_scale_bar(ax1, 500.0, ROI_PX, ROI_PX, color="#0F172A", y_frac=0.845)
        if y_true == 1:
            ax1.add_patch(Circle((cx_m, cy_m), radius=r_gt_px, facecolor=C_VOID, edgecolor="#000000", linewidth=1.5, alpha=0.93, zorder=5))
            ax1.add_patch(Circle((cx_m, cy_m), radius=max(1.0, r_gt_px * 0.88), fill=False, edgecolor="#475569", linewidth=0.7, alpha=0.6, zorder=6))
            draw_caliper_dimension(ax1, cx_m, cy_m, r_gt_px, f"{d_true:.1f} µm", col="#0F172A")
            draw_status_pill(ax1, f"XCT 真值孔径: {d_true:.1f} µm", "#0F172A", fs=7.0)
            area_mm2 = np.pi * ((0.5 * d_true / 1000.0) ** 2)
            draw_bottom_metric(ax1, f"真实孔截面积 {area_mm2:.3f} mm²", edge_col="#334155", fs=6.8)
        else:
            draw_status_pill(ax1, "XCT 真值: 0 µm (致密无孔)", C_TP, fs=7.0)
            draw_bottom_metric(ax1, "Ti-6Al-4V 致密无缺陷基体", edge_col=C_TP, fs=6.8)

        # Cols 2..6: 5 Models' Reconstructed Pore Void + Explicit Under/Over Annulus Shading
        for c_i, (mkey, _, mcol) in enumerate(col_specs[2:], start=2):
            axm = axes[r_i, c_i]
            draw_metallic_xct_plate(axm, ROI_PX)
            det = int(rec[f"{mkey}_det"])
            prob = float(rec[f"{mkey}_prob"])
            d_pred = float(rec[f"{mkey}_size_um"])
            r_pr_px = min(46.5, 0.5 * d_pred * PX_PER_UM)

            if y_true == 1:
                err_um = d_pred - d_true
                area_ratio_pct = ((d_pred / d_true) ** 2) * 100.0

                if det == 1:
                    # 1) Always render true-overlapping dark pore core up to min(r_pr_px, r_gt_px)
                    r_core = min(r_pr_px, r_gt_px)
                    rim_col = "#16A34A" if abs(err_um) <= 25.0 else ("#0F172A" if abs(err_um) <= 95.0 else C_ERR)
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_core, facecolor=C_VOID, edgecolor="none", alpha=0.92, zorder=5)
                    )
                    # 2) Render high-contrast radial mismatch annulus ON TOP (zorder=6) so both under- & over-estimation pop!
                    if r_pr_px < r_gt_px - 0.35:
                        axm.add_patch(
                            Wedge(
                                (cx_m, cy_m),
                                r=r_gt_px,
                                theta1=0,
                                theta2=360,
                                width=r_gt_px - r_pr_px,
                                facecolor="#FCA5A5",
                                edgecolor=C_ERR,
                                hatch="///",
                                linewidth=0.8,
                                alpha=0.82,
                                zorder=6,
                            )
                        )
                    elif r_pr_px > r_gt_px + 0.35:
                        axm.add_patch(
                            Wedge(
                                (cx_m, cy_m),
                                r=r_pr_px,
                                theta1=0,
                                theta2=360,
                                width=r_pr_px - r_gt_px,
                                facecolor="#60A5FA",
                                edgecolor=C_OVER,
                                hatch="\\\\\\",
                                linewidth=1.1,
                                alpha=0.80,
                                zorder=6,
                            )
                        )
                    # Predicted outer rim + crisp Ground-Truth XCT reference dashed circle
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_pr_px, fill=False, edgecolor=C_OVER if r_pr_px > r_gt_px + 1.2 else rim_col, linewidth=1.6, zorder=7)
                    )
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_gt_px, fill=False, edgecolor="#FFFFFF", linestyle="--", linewidth=1.45, zorder=8)
                    )
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_gt_px, fill=False, edgecolor="#0F172A", linestyle=":", linewidth=0.9, zorder=8)
                    )

                    pill_col = C_TP if abs(err_um) <= 70.0 else ("#0369A1" if err_um > 0 else "#B45309")
                    draw_status_pill(axm, f"√ 检出 | 预测 {d_pred:.1f} µm", pill_col, fs=6.95)
                    draw_bottom_metric(
                        axm,
                        f"ΔD={err_um:+.1f} µm | 面积 {area_ratio_pct:.0f}%",
                        edge_col=C_V5 if mkey == "v5e" else ("#DC2626" if abs(err_um) > 150 else "#94A3B8"),
                        txt_col=C_ERR if abs(err_um) > 180 else "#0F172A",
                        fs=6.75,
                    )
                else:
                    # Missed detection (FN): show entire true pore as unpredicted red danger zone + dotted latent ring
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_gt_px, facecolor="#FECACA", edgecolor=C_ERR, hatch="///", linewidth=1.3, alpha=0.72, zorder=4)
                    )
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_pr_px, fill=False, edgecolor="#7F1D1D", linestyle=":", linewidth=1.5, zorder=6)
                    )
                    draw_status_pill(axm, f"× 漏检 (FN) | P={prob:.2f}", C_ERR, fs=6.95)
                    draw_bottom_metric(axm, f"未报警 (潜预测 {d_pred:.0f} µm)", edge_col=C_ERR, txt_col=C_ERR, fs=6.75)

            else:
                # True Negative (pore-free dense metal)
                if det == 1:
                    axm.add_patch(
                        Circle((cx_m, cy_m), radius=r_pr_px, facecolor="#FCA5A5", edgecolor=C_ERR, hatch="xxx", linewidth=1.8, alpha=0.82, zorder=6)
                    )
                    draw_caliper_dimension(axm, cx_m, cy_m, r_pr_px, f"虚报 {d_pred:.0f} µm", col=C_ERR)
                    draw_status_pill(axm, f"× 假阳性误报 FP | P={prob:.2f}", C_ERR, fs=6.95)
                    draw_bottom_metric(axm, f"条纹误判出 {d_pred:.0f} µm 假孔!", edge_col=C_ERR, txt_col=C_ERR, fs=6.75)
                else:
                    axm.text(
                        cx_m,
                        cy_m,
                        "致密无孔基体\n(0 µm)",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight="bold",
                        color="#334155",
                        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.85},
                        zorder=6,
                    )
                    draw_status_pill(axm, f"√ 正常无孔 TN | P={prob:.2f}", C_TP, fs=6.95)
                    draw_bottom_metric(axm, "零误报 | 基体完好无假孔", edge_col=C_TP if mkey == "v5e" else "#CBD5E1", fs=6.75)

            axm.set_xlim(0, ROI_PX)
            axm.set_ylim(ROI_PX, 0)

        ax0.set_xlim(0, ROI_PX)
        ax0.set_ylim(ROI_PX, 0)
        ax1.set_xlim(0, ROI_PX)
        ax1.set_ylim(ROI_PX, 0)
        axes[r_i, 0].set_ylabel(
            row_labels[r_i],
            fontsize=8.1,
            fontweight="bold",
            color="#0F172A",
            rotation=0,
            labelpad=60,
            va="center",
            ha="center",
        )

    for c_i, (mkey, htxt, _) in enumerate(col_specs):
        axes[0, c_i].set_title(htxt, fontsize=8.8, fontweight="bold", color=C_V5 if mkey == "v5e" else "#0F172A", pad=8)
        for r_i in range(5):
            ax = axes[r_i, c_i]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(2.0 if mkey == "v5e" else 0.8)
                sp.set_color(C_V5 if mkey == "v5e" else "#475569")

    legend_handles = [
        Patch(facecolor=C_VOID, edgecolor="#000000", label="重构/真实孔隙暗腔截面 (16.0 µm/px 1:1 物方比例)"),
        Line2D([0], [0], color="#0F172A", linestyle="--", lw=1.5, label="Nikon XCT 真实孔径边界"),
        Patch(facecolor="#FCA5A5", edgecolor=C_ERR, hatch="///", label="红色斜线环 = 孔径欠估缺失区 / 漏检危险区 (ΔD < 0)"),
        Patch(facecolor="#93C5FD", edgecolor=C_OVER, hatch="\\\\\\", label="蓝色斜线环 = 孔径过估虚大膨胀区 (ΔD > 0)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
         bbox_to_anchor=(0.52, 0.040),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=7.8,
    )
    fig.text(
        0.52,
        0.004,
        "注：全部视场严格统一为 96×96 像素 = 1.536×1.536 mm 真实物方尺度（Stratonics 双波长高温计 16.0 µm/pixel，Marshall et al., 2016；每格点线 = 250 µm，标尺 = 500 µm）。\n"
        "数据集中 XCT 标签由 Nikon XT H225 断层扫描配准等效球径给出，暗腔圆按真实直径 1:1 几何绘制；样本选自零泄漏测试集典型工况（全样本无挑样逐孔对比见图 3）。",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.85},
    )
    fig.suptitle(
        "真实物方标尺（16.0 µm/pixel）下原位熔池热像与 Nikon XCT 等效孔隙截面五模型 1:1 重构及误差环带对比",
        fontsize=11.7,
        fontweight="bold",
        y=0.986,
        x=0.52,
    )
    fig.subplots_adjust(bottom=0.092)
    return save_all(fig, "FigQual_2_Realistic_PoreSize_Physical_Comparison")


# =============================================================================
# Figure 3: Full Wall C-Scan + All 17/17 Pores 1:1 Lineup & Error Curve (Zero Cherry-Picking)
# =============================================================================
def plot_fig_qual3_fullwall_and_all17_pores(cscan_s4: pd.DataFrame, cscan_s4b: pd.DataFrame) -> list[Path]:
    fig = plt.figure(figsize=(17.2, 11.4))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.35, 0.92, 0.78], hspace=0.34, wspace=0.13)

    # --- Panel (a): Top 4 Thin-Wall C-Scan Cross-Sections (S4, 927 frames, 17 pores) ---
    panels_top = [
        ("gt", "(a1) XCT 无损检测真值剖面\n(Layer 25–60 | 17 颗层端大孔 962–973 µm)", "#0F172A"),
        ("resnet18", "(a2) ResNet-18 (11.3M) 在线还原\n(S4: TP 16/17 | FP 5 | PosMAE=43.5 µm)", C_RES),
        ("v4d", "(a3) 前代 TM-V4d 在线还原\n(S4: TP 14/17 | FP 4 | PosMAE=143.7 µm)", C_V4),
        ("v5e", "(a4) 本文 TM-V5e (0.19M) 在线还原\n(S4: TP 13/17 | FP 4 | PosMAE=12.0 µm 最优)", C_V5),
    ]
    pos_s4 = cscan_s4[cscan_s4["y_true"] == 1].copy()

    def d_to_s(d_um: np.ndarray | float) -> np.ndarray | float:
        return 145.0 * np.square(np.maximum(d_um, 60.0) / 1000.0)

    ax0_ref = None
    for idx, (mkey, ttxt, acol) in enumerate(panels_top):
        ax = fig.add_subplot(gs[0, idx], sharey=ax0_ref)
        if ax0_ref is None:
            ax0_ref = ax
        ax.axhspan(42.5, 48.5, color="#EFF6FF", alpha=0.85, zorder=1)
        if idx == 0:
            ax.text(30.0, 45.5, "Block 8 (L43–48) 真实零孔隙区", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1D4ED8", zorder=2)

        ax.scatter(cscan_s4["y_mm"], cscan_s4["layer"], s=4.8, color="#CBD5E1", alpha=0.70, zorder=2, label="沉积采样帧 (927帧)" if idx == 0 else None)

        if mkey == "gt":
            ax.scatter(pos_s4["y_mm"], pos_s4["layer"], s=d_to_s(pos_s4["size_true_um"].values), facecolor=C_ERR, edgecolor="#0F172A", linewidth=1.0, alpha=0.88, zorder=5, label="XCT 真实孔隙")
        else:
            ax.scatter(pos_s4["y_mm"], pos_s4["layer"], s=d_to_s(pos_s4["size_true_um"].values), facecolor="none", edgecolor="#0F172A", linewidth=1.1, linestyle="--", zorder=6, label="XCT 真值外圈")
            tp_sub = pos_s4[pos_s4[f"{mkey}_det"] == 1]
            fn_sub = pos_s4[pos_s4[f"{mkey}_det"] == 0]
            fp_sub = cscan_s4[(cscan_s4["y_true"] == 0) & (cscan_s4[f"{mkey}_det"] == 1)]
            ax.scatter(tp_sub["y_mm"], tp_sub["layer"], s=d_to_s(tp_sub[f"{mkey}_size_um"].values), facecolor=acol, edgecolor="#FFFFFF", linewidth=0.5, alpha=0.86, zorder=5, label="命中孔径圆 (TP)")
            if len(fn_sub) > 0:
                ax.scatter(fn_sub["y_mm"], fn_sub["layer"], s=d_to_s(fn_sub[f"{mkey}_size_um"].values), facecolor="#FEE2E2", edgecolor=C_ERR, linewidth=1.0, alpha=0.8, zorder=4, label="阈值漏检潜预测 (FN)")
            if len(fp_sub) > 0:
                ax.scatter(fp_sub["y_mm"], fp_sub["layer"], s=40, marker="x", color=C_ERR, linewidths=1.4, zorder=7, label="误报点 (FP)")

        ax.set_xlim(-4.5, 65.5)
        ax.set_ylim(24.0, 61.5)
        ax.set_xlabel("薄壁墙水平位置 Y (mm)", fontsize=8.2)
        if idx == 0:
            ax.set_ylabel("建造层号 Layer", fontsize=8.4, fontweight="bold")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(ttxt, fontsize=8.8, fontweight="bold", color=C_V5 if mkey == "v5e" else "#0F172A", pad=7)
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        for sp in ax.spines.values():
            sp.set_color(C_V5 if mkey == "v5e" else "#334155")
            sp.set_linewidth(1.6 if mkey == "v5e" else 0.85)
        ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.9)

    # --- Panel (b): All 17/17 Pores 1:1 Physical Cross-Section Matrix on Strict S4_Buf1L ---
    ax_mat = fig.add_subplot(gs[1, :])
    pos17 = cscan_s4b[cscan_s4b["y_true"] == 1].sort_values("sample_idx").reset_index(drop=True)
    assert len(pos17) == 17, f"Expected 17 S4_Buf1L pores, got {len(pos17)}"

    m_rows = [
        ("resnet18", "ResNet-18\n(17孔MAE 128.4 µm)", C_RES),
        ("bilstm", "CNN-BiLSTM\n(17孔MAE 39.2 µm)", C_BIL),
        ("pyronet", "PyroNet-2D\n(17孔MAE 95.3 µm)", C_PYR),
        ("v4d", "前代 TM-V4d\n(17孔MAE 206.9 µm)", C_V4),
        ("v5e", "本文 TM-V5e\n(17孔MAE 16.4 µm)", C_V5),
    ]
    # Coordinate system with equal aspect ratio: each cell is 1.0 x 1.0 unit where 1250 um diameter = 0.80 unit -> R_scale = 0.40 / 625.0 per um
    U_PER_UM = 0.39 / 600.0  # radius in plot units: 970 um -> r = 0.5 * 970 * (0.39/600) = 0.315 (diameter 0.63 in 1.0 cell)

    ax_mat.set_facecolor("#F8FAFC")
    ax_mat.axhspan(-0.48, 0.48, color="#FFF7ED", alpha=0.85, zorder=0)  # Highlight bottom row (TM-V5e y=0)

    for j in range(17):
        rp = pos17.iloc[j]
        d_gt = float(rp["size_true_um"])
        r_gt = 0.5 * d_gt * U_PER_UM
        xc = float(j)
        ax_mat.axvline(xc, color="#E2E8F0", linewidth=0.7, zorder=1)

        for r_idx, (mkey, _, mcol) in enumerate(m_rows):
            yc = float(4 - r_idx)  # top=4 (resnet), bottom=0 (v5e)
            d_pr = float(rp[f"{mkey}_size_um"])
            det = int(rp[f"{mkey}_det"])
            r_pr = min(0.46, 0.5 * d_pr * U_PER_UM)

            if det == 1:
                r_core = min(r_pr, r_gt)
                ax_mat.add_patch(Circle((xc, yc), radius=r_core, facecolor=C_VOID, edgecolor="none", alpha=0.90, zorder=4))
                if r_pr < r_gt - 0.008:
                    ax_mat.add_patch(
                        Wedge((xc, yc), r=r_gt, theta1=0, theta2=360, width=r_gt - r_pr, facecolor="#FCA5A5", edgecolor=C_ERR, linewidth=0.45, alpha=0.84, zorder=5)
                    )
                elif r_pr > r_gt + 0.008:
                    ax_mat.add_patch(
                        Wedge((xc, yc), r=r_pr, theta1=0, theta2=360, width=r_pr - r_gt, facecolor="#60A5FA", edgecolor=C_OVER, linewidth=0.55, alpha=0.84, zorder=5)
                    )
                ax_mat.add_patch(Circle((xc, yc), radius=r_pr, fill=False, edgecolor=mcol if mkey == "v5e" else "#1E293B", linewidth=0.9, zorder=6))
            else:
                # Missed classification threshold: draw hollow gray-red dashed inner circle so latent size & FN status are both honest!
                ax_mat.add_patch(Circle((xc, yc), radius=r_gt, facecolor="#FEE2E2", edgecolor=C_ERR, linestyle=":", linewidth=1.1, alpha=0.82, zorder=4))
                ax_mat.add_patch(Circle((xc, yc), radius=r_pr, fill=False, edgecolor="#7F1D1D", linestyle="--", linewidth=0.9, zorder=5))
                ax_mat.text(xc, yc, "FN", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_ERR, zorder=7)

            ax_mat.add_patch(Circle((xc, yc), radius=r_gt, fill=False, edgecolor="#FFFFFF", linestyle="--", linewidth=0.85, zorder=6))
            ax_mat.add_patch(Circle((xc, yc), radius=r_gt, fill=False, edgecolor="#0F172A", linestyle=":", linewidth=0.65, zorder=6))

    ax_mat.set_aspect("equal", adjustable="box")
    ax_mat.set_xlim(-0.65, 16.65)
    ax_mat.set_ylim(-0.55, 4.55)
    ax_mat.set_yticks([4, 3, 2, 1, 0])
    ax_mat.set_yticklabels([x[1] for x in m_rows], fontsize=7.9, fontweight="bold")
    ax_mat.get_yticklabels()[-1].set_color(C_V5)
    ax_mat.set_xticks(range(17))
    ax_mat.set_xticklabels([f"#{j+1}\nL{int(pos17.iloc[j]['layer'])}\nF{int(pos17.iloc[j]['frame'])}" for j in range(17)], fontsize=7.1)
    ax_mat.set_title(
        "(b) 隔层在线前推（S4_Buf1L）全部 17 颗真实孔隙 1:1 同比例尺孔截面排布全览（零挑样：暗腔圆=预测孔径，虚线圆=XCT真值 ~968 µm，红环=欠估，蓝环=过估，FN=分类阈值漏检）",
        fontsize=9.1,
        fontweight="bold",
        pad=7,
    )
    for sp in ax_mat.spines.values():
        sp.set_color("#475569")

    # --- Panel (c): Synchronized Per-Pore Signed Diameter Error Trajectory (um) ---
    ax_err = fig.add_subplot(gs[2, :])
    x_idx = np.arange(17)
    ax_err.axhspan(-50.0, 50.0, color="#DCFCE7", alpha=0.75, zorder=1, label="±50 µm 高精度计量容差带")
    ax_err.axhline(0.0, color="#15803D", linestyle="--", linewidth=1.1, zorder=2)

    curve_specs = [
        ("v4d", "前代 TM-V4d (Hurdle坍缩)", C_V4, "v--", 1.5),
        ("resnet18", "ResNet-18", C_RES, "s-.", 1.4),
        ("pyronet", "PyroNet-2D", C_PYR, "^:", 1.35),
        ("bilstm", "CNN-BiLSTM", C_BIL, "d--", 1.35),
        ("v5e", "本文 TM-V5e (3种子均误差 16.4 µm)", C_V5, "o-", 2.3),
    ]
    for mkey, lbl, mcol, fmt, lw in curve_specs:
        errs = pos17[f"{mkey}_size_um"].values - pos17["size_true_um"].values
        ax_err.plot(x_idx, errs, fmt, color=mcol, linewidth=lw, markersize=5.2 if mkey == "v5e" else 4.2, label=lbl, zorder=6 if mkey == "v5e" else 4)

    ax_err.set_xlim(-0.65, 16.65)
    ax_err.set_ylim(-920.0, 220.0)
    ax_err.set_xticks(x_idx)
    ax_err.set_xticklabels([f"#{j+1} (L{int(pos17.iloc[j]['layer'])})" for j in range(17)], fontsize=7.4)
    ax_err.set_ylabel("孔径偏差 ΔD (µm)\n(预测 − XCT真值)", fontsize=8.3, fontweight="bold")
    ax_err.set_title("(c) 全部 17 颗真实孔隙逐孔有符号孔径回归误差轨迹对比（3 随机种子均值，S4_Buf1L 零泄漏隔层前推）", fontsize=9.1, fontweight="bold", pad=6)
    ax_err.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_err.legend(loc="lower right", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.5)

    fig.suptitle(
        "Ti-6Al-4V 薄壁构件在线前推全段（Layer 25–60，927 帧，全部 17 颗孔隙零挑样）空间探伤还原与逐孔 1:1 孔径误差对照",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    return save_all(fig, "FigQual_3_FullWall_CScan_and_All17Pores_Lineup")


# =============================================================================
# Figure 4: Aalto LPBF Unseen-Build Official XML Boxes + 4-Model Grad-CAM & Severity
# =============================================================================
def plot_fig_qual4_aalto_boxes_and_cam(payload: dict, aalto_cases: list[dict]) -> list[Path]:
    fig, axes = plt.subplots(4, 5, figsize=(15.8, 10.5), gridspec_kw={"wspace": 0.10, "hspace": 0.17})

    col_headers = [
        "① 全幅面光学层析 (OT)\n+ 官方 XML 人工缺陷框 (GT)",
        "② ResNet-18 (11.3M)\nGrad-CAM + 跨构件严重度",
        "③ CNN-BiLSTM (0.12M)\nLayerCAM + 跨构件严重度",
        "④ 前代 TM-V4d (0.45M)\n归因热力图 + 跨构件严重度",
        "⑤ 本文 TM-V5e (0.19M)\n归因热力图 + 跨构件严重度",
    ]
    row_titles = [
        "未见构件 Build 0\n(极稀疏缺陷 3.0%)\nLayer 401 | 2处过热框\n真值严重度: 43.6",
        "未见构件 Build 1\n(中密度缺陷 44.1%)\nLayer 189 | 2处过热框\n真值严重度: 27.1",
        "未见构件 Build 2\n(高密过热构件 69.8%)\nLayer 986 | 4处大缺陷簇\n真值严重度: 206.1",
        "未见构件 Build 0\n(复杂扫描纹无缺陷良品)\nLayer 857 | 0处缺陷框\n真值: 正常良品 (0.0)",
    ]

    for r_i, ameta in enumerate(aalto_cases):
        acid = ameta["case_id"]
        ot_img = payload[f"{acid}_x3ch"][0]
        boxes = ameta["boxes"]
        y_true = int(ameta["y_true"])
        sev_gt = float(ameta["sev_true"])
        vmax_ot = max(0.55, float(np.quantile(ot_img, 0.998)))

        ax0 = axes[r_i, 0]
        ax0.imshow(ot_img, cmap="magma", vmin=0.05, vmax=vmax_ot)
        draw_xml_boxes(ax0, boxes, edge_col="#22D3EE")
        if y_true == 1:
            draw_status_pill(ax0, f"官方XML真值: {len(boxes)}处过热框", "#0F172A")
            draw_bottom_metric(ax0, f"真值严重度 Sev = {sev_gt:.1f}")
        else:
            draw_status_pill(ax0, "官方XML真值: 无缺陷良品", C_TP)
            draw_bottom_metric(ax0, "0 处缺陷框 (正常激光扫描纹)")

        m_specs = [
            (1, "resnet18", C_RES),
            (2, "bilstm", C_BIL),
            (3, "v4d", C_V4),
            (4, "v5e", C_V5),
        ]
        max_bar_scale = max(220.0, sev_gt * 1.15)
        for col_idx, mkey, mcol in m_specs:
            axm = axes[r_i, col_idx]
            cam = payload[f"{acid}_cam_{mkey}"]
            det = int(ameta[f"{mkey}_det"])
            prob = float(ameta[f"{mkey}_prob"])
            sev_p = float(ameta[f"{mkey}_sev"])
            overlay_decision_cam_on_gray(axm, ot_img, cam, det=det, prob=prob, vmin_g=0.05, vmax_g=vmax_ot)

            if y_true == 1:
                n_tot = len(boxes)
                n_hit, n_miss = draw_per_box_hit_or_miss(axm, boxes, cam, det=det, hit_cam_thresh=0.25)
                if det == 0:
                    draw_status_pill(axm, f"× 漏检 {n_miss}/{n_tot} 框 (FN) | P={prob:.2f}", C_ERR, fs=7.0)
                    style_diagnostic_border(axm, "error")
                elif n_miss > 0:
                    draw_status_pill(axm, f"△ 命中 {n_hit}/{n_tot} | 漏 {n_miss} 框 | P={prob:.2f}", "#D97706", fs=6.95)
                    style_diagnostic_border(axm, "partial")
                else:
                    draw_status_pill(axm, f"√ 命中 {n_hit}/{n_tot} 框 (0漏检) | P={prob:.2f}", C_TP, fs=6.95)
                    style_diagnostic_border(axm, "ok", is_v5=(mkey == "v5e"))

                # Sleek ultra-compact bottom bar (y=0.012..0.112 -> pixel y > 113.5, strictly below ALL defect boxes!)
                bg_box = FancyBboxPatch(
                    (0.04, 0.014), 0.92, 0.098, boxstyle="round,pad=0.012",
                    transform=axm.transAxes, facecolor="#FFFFFF", edgecolor=mcol if mkey == "v5e" else "#94A3B8",
                    linewidth=0.95, alpha=0.93, zorder=12
                )
                axm.add_patch(bg_box)
                gt_w = min(0.22, 0.22 * (sev_gt / max_bar_scale))
                pr_w = min(0.22, 0.22 * (sev_p / max_bar_scale))
                axm.text(0.06, 0.063, f"真:{sev_gt:.0f}", transform=axm.transAxes, fontsize=6.4, fontweight="bold", color="#334155", va="center", zorder=14)
                axm.add_patch(Rectangle((0.25, 0.040), gt_w, 0.046, transform=axm.transAxes, facecolor="#334155", zorder=13))
                axm.text(0.50, 0.063, f"预:{sev_p:.0f}", transform=axm.transAxes, fontsize=6.4, fontweight="bold", color=mcol if det == 1 else C_ERR, va="center", zorder=14)
                axm.add_patch(Rectangle((0.70, 0.040), pr_w, 0.046, transform=axm.transAxes, facecolor=mcol if det == 1 else C_ERR, zorder=13))
            else:
                if det == 1:
                    n_fp = draw_fp_connected_boxes(axm, cam, cam_thresh=0.58, min_area_px=26, max_boxes=3)
                    draw_status_pill(axm, f"× 误检 {n_fp} 处扫描区 (FP) | P={prob:.2f}", C_ERR, fs=6.95)
                    draw_bottom_metric(axm, f"跨构件漂移虚报 {n_fp} 处假缺陷!", edge_col=C_ERR, txt_col=C_ERR)
                    style_diagnostic_border(axm, "error")
                else:
                    draw_status_pill(axm, f"√ 0 误检 · 正常良品 (TN)", C_TP, fs=7.0)
                    draw_bottom_metric(axm, "热力静默冷却 | SG-VC 零误报", edge_col=C_TP)
                    style_diagnostic_border(axm, "ok", is_v5=(mkey == "v5e"))

        axes[r_i, 0].set_ylabel(
            row_titles[r_i],
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            rotation=0,
            labelpad=60,
            va="center",
            ha="center",
        )
        for sp in axes[r_i, 0].spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.3)
            sp.set_color("#0F172A")

    for c_i in range(5):
        axes[0, c_i].set_title(col_headers[c_i], fontsize=8.9, fontweight="bold", color=C_V5 if c_i == 4 else "#0F172A", pad=8)
        for r_i in range(4):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    fig.text(
        0.52,
        0.006,
        "注：样本来自 A3_LOBO3F 留一构件测试集（训练期未见该构件，无边界框监督）。②–⑤ 列采用置信度调制热力图（未报警自动压暗冷却），并按各官方 <bndbox> 框内响应逐框标示：\n"
        "绿实线框 (√) = 命中框，红虚线框 (×漏) = 整层漏检或框内无响应漏检框，红虚线 (×误检#k) = 无缺陷帧假阳性伪影区。诚实披露：A3 整体排序 MeanAP 上 TM-V4d (62.0%) 仍高于 TM-V5e (50.5%)，严重度 MAE 上 TM-V5e (62.2) 优于 TM-V4d (99.3)。",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.85},
    )
    fig.suptitle(
        "Aalto 316L 激光选区熔化 (LPBF) 跨未见构件光学层析官方 XML 缺陷框、多基线同口径热力图与严重度对比",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
        x=0.52,
    )
    fig.subplots_adjust(bottom=0.075)
    return save_all(fig, "FigQual_4_Aalto_LPBF_OT_ObjectBoxes_Comparison")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, default=DEFAULT_PAYLOAD)
    args = parser.parse_args()

    configure_style()
    print("=== Rendering Upgraded Multi-Baseline Grad-CAM & Physical-Scale Pore Comparison Suite ===")
    data = np.load(args.payload, allow_pickle=True)
    meta = json.loads(str(data["meta_json"]))
    cscan_s4 = pd.read_csv(io.StringIO(str(data["cscan_s4_csv"])))
    cscan_s4b = pd.read_csv(io.StringIO(str(data["cscan_s4b_csv"])))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cscan_s4.to_csv(FIG_DIR / "msu_s4_spatial_cscan_3seed_oof.csv", index=False)
    cscan_s4b.to_csv(FIG_DIR / "msu_s4buf1l_spatial_cscan_3seed_oof.csv", index=False)

    ledger_rows = []
    for c in meta["msu_cases"]:
        ledger_rows.append({
            "dataset": "MSU_DED",
            "case_id": c["case_id"],
            "protocol": c["protocol"],
            "fold": c["fold"],
            "frame_or_layer": f"Frame {c['frame']} (Layer {c['layer']})",
            "y_true": c["y_true"],
            "gt_size_or_sev": round(c["size_true_um"], 2),
            "resnet18_det_pred": f"{c['resnet18_det']} ({c['resnet18_size_um']:.1f})",
            "bilstm_det_pred": f"{c['bilstm_det']} ({c['bilstm_size_um']:.1f})",
            "pyronet_det_pred": f"{c['pyronet_det']} ({c['pyronet_size_um']:.1f})",
            "tm_v4d_det_pred": f"{c['v4d_det']} ({c['v4d_size_um']:.1f})",
            "tm_v5e_det_pred": f"{c['v5e_det']} ({c['v5e_size_um']:.1f})",
            "cpu_gpu_max_prob_diff": f"{c['cpu_gpu_max_prob_diff']:.2e}",
        })
    for a in meta["aalto_cases"]:
        ledger_rows.append({
            "dataset": "Aalto_LPBF",
            "case_id": a["case_id"],
            "protocol": "A3_LOBO3F",
            "fold": a["fold"],
            "frame_or_layer": f"Build {a['build_idx']} Layer {a['layer']} ({len(a['boxes'])} XML boxes)",
            "y_true": a["y_true"],
            "gt_size_or_sev": round(a["sev_true"], 2),
            "resnet18_det_pred": f"{a['resnet18_det']} ({a['resnet18_sev']:.1f})",
            "bilstm_det_pred": f"{a['bilstm_det']} ({a['bilstm_sev']:.1f})",
            "pyronet_det_pred": f"{a['pyronet_det']} ({a['pyronet_sev']:.1f})",
            "tm_v4d_det_pred": f"{a['v4d_det']} ({a['v4d_sev']:.1f})",
            "tm_v5e_det_pred": f"{a['v5e_det']} ({a['v5e_sev']:.1f})",
            "cpu_gpu_max_prob_diff": f"{a['cpu_gpu_max_prob_diff']:.2e}",
        })
    ledger_path = FIG_DIR / "qualitative_9cases_5models_verified_ledger.csv"
    pd.DataFrame(ledger_rows).to_csv(ledger_path, index=False)

    generated: list[Path] = []
    generated.extend(plot_fig_qual1_multibaseline_gradcam(data, meta))
    generated.extend(plot_fig_qual2_realistic_poresize(data, meta["msu_cases"]))
    generated.extend(plot_fig_qual3_fullwall_and_all17_pores(cscan_s4, cscan_s4b))
    generated.extend(plot_fig_qual4_aalto_boxes_and_cam(data, meta["aalto_cases"]))

    print(f"Rendered {len(generated)} files (4 qualitative figures x PNG/PDF/SVG):")
    for p in generated:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    print(f"Saved 9-case 5-model verified ledger: {ledger_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
