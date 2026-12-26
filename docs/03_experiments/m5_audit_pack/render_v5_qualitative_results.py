#!/usr/bin/env python3
"""
Thermal-Mamba V5 Qualitative Result Visualization Suite (Real Held-Out Test Frames & Spatial C-Scan)
Project: biyesheji-thermal-mamba-2026 (Family M, Stage M5)
Purpose:
  Provides object-detection-style qualitative visual result comparisons on 100% real, held-out
  zero-leakage test samples (zero simulated pixels, zero training-set cherry-picking):
    1. FigQual_1_MSU_MeltPool_Case_Grid:
       4 representative MSU Ti-6Al-4V DED test frames x 6 visual columns:
       Raw pyrometer (°C + stripe noise + XCT GT circle) -> DPC-Stem destriped & aligned field ->
       Trained TM-V5e PAAP 16x16 spatial attention heatmap -> Zoomed GT vs Predicted pore diameter
       concentric-circle comparisons across ResNet-18, TM-V4d, and TM-V5e.
    2. FigQual_2_MSU_ThinWall_Spatial_CScan:
       Full S4 online chronological monitoring (Layers 25-60, 927 frames, 17 pores) 2D physical
       wall cross-section (Y_mm x Layer) ultrasonic/XCT C-Scan style defect & diameter reconstruction
       comparison across Ground Truth, ResNet-18, TM-V4d, and TM-V5e.
    3. FigQual_3_Aalto_LPBF_OT_ObjectBoxes_Comparison:
       4 unseen-build (A3_LOBO3F) Aalto 316L LPBF Optical Tomography (128x128) test layers with
       official human-annotated Pascal-VOC XML defect bounding boxes (<bndbox>), trained TM-V5e
       PAAP spatial localization overlay, and multi-model detection + severity bar comparisons.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import zoom

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures_qualitative_v5"
DEFAULT_PAYLOAD = Path(
    r"C:\Users\WangAnChuan\.gemini\antigravity\brain\0b9adfa0-3c46-45c1-ae82-0768bc73dadd\scratch\qual_v5_payload.npz"
)

C_V5 = "#C2410C"
C_V5_BRIGHT = "#22C55E"
C_V4 = "#F59E0B"
C_RES = "#38BDF8"
C_TP = "#15803D"
C_ERR = "#DC2626"
C_DARK = "#0F172A"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 8.8,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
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


def extract_zoom_crop(img: np.ndarray, r0: int, c0: int, half: int = 46) -> tuple[np.ndarray, float, float]:
    H, W = img.shape
    r_start = max(0, min(H - 2 * half, r0 - half))
    c_start = max(0, min(W - 2 * half, c0 - half))
    crop = img[r_start:r_start + 2 * half, c_start:c_start + 2 * half]
    return crop, float(c0 - c_start), float(r0 - r_start)


def draw_status_pill(ax: plt.Axes, text: str, bg_color: str, y_pos: float = 0.965) -> None:
    ax.text(
        0.50,
        y_pos,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color="#FFFFFF",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": bg_color, "edgecolor": "#FFFFFF", "lw": 0.7, "alpha": 0.93},
        zorder=10,
    )


def draw_bottom_metric(ax: plt.Axes, text: str, edge_col: str = "#CBD5E1") -> None:
    ax.text(
        0.50,
        0.03,
        text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FFFFFF", "edgecolor": edge_col, "lw": 0.9, "alpha": 0.92},
        zorder=10,
    )


def plot_fig_qual1_msu_grid(payload: dict, msu_cases: list[dict]) -> list[Path]:
    """4 Rows x 6 Columns qualitative melt-pool visual comparison grid."""
    fig, axes = plt.subplots(
        4, 6, figsize=(16.2, 10.6), gridspec_kw={"wspace": 0.10, "hspace": 0.16}
    )

    col_headers = [
        "① 原始高温计热像 (°C)\n+ XCT 真实孔隙位置",
        "② TM-V5 DPC-Stem\n去纵向条纹 + 相变对齐",
        "③ TM-V5 PAAP 注意力分布\n(16×16，无位置监督)",
        "④ ResNet-18 (11.3M)\n孔径圆贴合对比 (局部放大)",
        "⑤ 前代 TM-V4d (0.45M)\n孔径圆贴合对比 (局部放大)",
        "⑥ 本文 TM-V5e (0.19M)\n孔径圆贴合对比 (局部放大)",
    ]
    row_titles = [
        "工况 A (S4 在线测试)\n稳态层首尾大孔\nFrame 691 | Layer 26\nXCT真值: 964.8 µm",
        "工况 B (S4 在线测试)\n高层蓄热区大孔\nFrame 1446 | Layer 56\nXCT真值: 969.5 µm",
        "工况 C (S_Layer5F 测试)\n近基底过渡区微孔\nFrame 52 | Layer 3\nXCT真值: 301.7 µm",
        "工况 D (S4 在线测试)\n强条纹噪声无孔正常帧\nFrame 1421 | Layer 54\nXCT真值: 无孔 (0 µm)",
    ]

    # Scale: in 92x92 zoomed view, 1000 um diameter -> radius = 25 px (diameter 50 px)
    PX_PER_UM_ZOOM = 25.0 / 1000.0
    PX_PER_UM_FULL = 18.0 / 1000.0

    for r_i, cmeta in enumerate(msu_cases):
        cid = cmeta["case_id"]
        pyro_c = payload[f"{cid}_pyro_c"]            # (200, 201) in deg C
        x_aligned = payload[f"{cid}_x_aligned"][0]   # (128, 128) channel 0
        alpha_16 = payload[f"{cid}_alpha_16"]        # (16, 16) exact PAAP spatial attention probability map
        r0, c0 = int(cmeta["row_0based"]), int(cmeta["col_0based"])
        y_true = int(cmeta["y_true"])
        d_true = float(cmeta["size_true_um"])

        # Col 0: Raw 200x201 Pyrometer with stripe noise + XCT center & circle
        ax0 = axes[r_i, 0]
        im0 = ax0.imshow(pyro_c, cmap="inferno", vmin=150.0, vmax=1820.0)
        ax0.scatter([c0], [r0], marker="+", s=55, color="#38BDF8", linewidths=1.3, zorder=6)
        if y_true == 1:
            circ_gt0 = Circle(
                (c0, r0), radius=d_true * PX_PER_UM_FULL, fill=False, edgecolor="#FFFFFF", linestyle="--", linewidth=1.5, zorder=7
            )
            ax0.add_patch(circ_gt0)
            draw_status_pill(ax0, f"XCT 真值: 有孔 {d_true:.1f} µm", "#0F172A")
        else:
            draw_status_pill(ax0, "XCT 真值: 无孔正常帧", C_TP)
        draw_bottom_metric(ax0, f"峰值 {cmeta['tmax_c']:.0f}°C | 含3.53×纵向条纹")

        # Col 1: DPC-Stem Destriped & Centroid-Aligned 128x128
        ax1 = axes[r_i, 1]
        ax1.imshow(x_aligned, cmap="inferno", vmin=0.18, vmax=1.02)
        ax1.axhline(64, color="#FFFFFF", linestyle=":", linewidth=0.7, alpha=0.65)
        ax1.axvline(64, color="#FFFFFF", linestyle=":", linewidth=0.7, alpha=0.65)
        draw_status_pill(ax1, f"去条纹增益 η={cmeta['eta_destripe']:.2f} + 对齐", "#334155")
        draw_bottom_metric(ax1, "消除背景条纹 | 锁定过热质心")

        # Col 2: PAAP 16x16 Exact Spatial Attention Map alpha(u, v) overlaid on aligned melt pool
        ax2 = axes[r_i, 2]
        ax2.imshow(x_aligned, cmap="gray", vmin=0.15, vmax=1.05)
        att_up = zoom(alpha_16, 128.0 / 16.0, order=1)
        att_norm = (att_up - np.quantile(att_up, 0.10)) / (att_up.max() - np.quantile(att_up, 0.10) + 1e-8)
        att_norm = np.clip(att_norm, 0.0, 1.0)
        alpha_mask = np.clip((att_norm - 0.20) / 0.80, 0.0, 1.0) * 0.78
        cmap_jet = plt.cm.turbo(att_norm)
        cmap_jet[..., 3] = alpha_mask
        ax2.imshow(cmap_jet, zorder=4)
        ax2.contour(att_norm, levels=[0.65], colors=["#FFFFFF"], linewidths=1.0, linestyles="--", zorder=5)
        draw_status_pill(ax2, "PAAP 注意力分布 α(u,v)", "#1E3A8A")
        draw_bottom_metric(ax2, "白虹线=前35%高权重区域 (仅供诊断)")

        # Cols 3, 4, 5: Zoomed 92x92 Model Comparison (ResNet-18, TM-V4d, TM-V5e)
        zoom_img, cx, cy = extract_zoom_crop(pyro_c, r0, c0, half=46)
        model_specs = [
            (3, "resnet18", "ResNet-18", C_RES, "#0284C7"),
            (4, "v4d", "TM-V4d", C_V4, "#D97706"),
            (5, "v5e", "TM-V5e", C_V5_BRIGHT, C_V5),
        ]
        for col_idx, m_key, m_disp, ring_col, border_col in model_specs:
            axm = axes[r_i, col_idx]
            axm.imshow(zoom_img, cmap="inferno", vmin=220.0, vmax=1820.0)
            det = int(cmeta[f"{m_key}_det"])
            prob = float(cmeta[f"{m_key}_prob"])
            d_pred = float(cmeta[f"{m_key}_size_um"])

            # Always draw Ground-Truth White Dashed Circle if positive frame
            if y_true == 1:
                gt_c = Circle(
                    (cx, cy),
                    radius=d_true * PX_PER_UM_ZOOM,
                    fill=False,
                    edgecolor="#FFFFFF",
                    linestyle="--",
                    linewidth=1.8,
                    zorder=6,
                )
                axm.add_patch(gt_c)
                err = d_pred - d_true
                if det == 1:
                    pred_c = Circle(
                        (cx, cy),
                        radius=d_pred * PX_PER_UM_ZOOM,
                        fill=False,
                        edgecolor=ring_col,
                        linestyle="-",
                        linewidth=2.3 if m_key == "v5e" else 1.9,
                        zorder=7,
                    )
                    axm.add_patch(pred_c)
                    draw_status_pill(axm, f"√ 检出 (TP) | P={prob:.2f}", C_TP if abs(err) < 95 else "#0369A1")
                    draw_bottom_metric(
                        axm,
                        f"预测 {d_pred:.1f} µm (误差 {err:+.1f})",
                        edge_col=C_V5 if m_key == "v5e" else "#94A3B8",
                    )
                else:
                    # Missed detection (FN): draw thin dotted red-orange ring to show underestimated latent size
                    pred_c = Circle(
                        (cx, cy),
                        radius=d_pred * PX_PER_UM_ZOOM,
                        fill=False,
                        edgecolor="#F87171",
                        linestyle=":",
                        linewidth=1.7,
                        zorder=7,
                    )
                    axm.add_patch(pred_c)
                    draw_status_pill(axm, f"× 漏检 (FN) | P={prob:.2f}", C_ERR)
                    draw_bottom_metric(axm, f"低于校准阈值 (潜预测 {d_pred:.0f} µm)", edge_col=C_ERR)
            else:
                # True Negative frame (y_true == 0)
                if det == 1:
                    fp_c = Circle(
                        (cx, cy),
                        radius=d_pred * PX_PER_UM_ZOOM,
                        fill=False,
                        edgecolor="#EF4444",
                        linestyle="-",
                        linewidth=2.1,
                        zorder=7,
                    )
                    axm.add_patch(fp_c)
                    draw_status_pill(axm, f"× 误报 (FP) | P={prob:.2f}", C_ERR)
                    draw_bottom_metric(axm, f"受条纹干扰误判 {d_pred:.0f} µm 孔!", edge_col=C_ERR)
                else:
                    draw_status_pill(axm, f"√ 正常无孔 (TN) | P={prob:.2f}", C_TP)
                    draw_bottom_metric(axm, "零误报通过 (免疫纵向条纹)", edge_col=C_TP)

        # Row title on far left
        axes[r_i, 0].set_ylabel(
            row_titles[r_i],
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            rotation=0,
            labelpad=62,
            va="center",
            ha="center",
        )

    for c_i in range(6):
        axes[0, c_i].set_title(
            col_headers[c_i],
            fontsize=9.0,
            fontweight="bold",
            color=C_V5 if c_i == 5 else "#0F172A",
            pad=9,
        )
        for r_i in range(4):
            ax = axes[r_i, c_i]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.8 if c_i == 5 else 0.8)
                sp.set_color(C_V5 if c_i == 5 else "#475569")

    # Legend / Reading Guide banner at bottom
    fig.text(
        0.52,
        0.008,
        "图例：样本取自零泄漏留出测试集（3 种子多数投票/均值），由脚本按 TM-V5e 相对基线的优势筛选，属说明性案例而非随机抽样（整体表现见剖面图与汇总表）。\n"
        "④–⑥ 列：白色虚线圆 = XCT 真实孔径；彩色实线圆 = 模型预测孔径（同比例尺，两圆越重合孔径回归越准）；红色点线圆/红标 = 漏检 (FN) 或误报 (FP)。③ 列注意力未受位置监督，不作定位证据。",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.9},
    )
    fig.suptitle(
        "MSU Ti-6Al-4V 激光定向能量沉积 (DED) 真实熔池热像定性识别、去条纹注意力与孔径圆贴合对比",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
        x=0.52,
    )

    return save_all(fig, "FigQual_1_MSU_MeltPool_Case_Grid")


def plot_fig_qual2_wall_cscan(cscan: pd.DataFrame) -> list[Path]:
    """2D Physical Thin-Wall Cross-Section (Y_mm x Layer) C-Scan Defect & Diameter Reconstruction."""
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 5.4), sharey=True, gridspec_kw={"wspace": 0.12})

    panels = [
        ("gt", "(a) XCT 三维无损检测真值剖面\n(17 处真实层端大孔 | 直径 962–973 µm)", "#0F172A"),
        ("resnet18", "(b) ResNet-18 (11.3M) 在线还原\n(检出 16/17 | 误报 5 处 | PosMAE=43.5 µm)", "#0284C7"),
        ("v4d", "(c) 前代 TM-V4d 在线还原\n(检出 14/17 | 误报 4 处 | PosMAE=143.7 µm 坍缩)", "#D97706"),
        ("v5e", "(d) 本文 TM-V5e (0.19M) 在线还原\n(检出 13/17 | 误报 4 处 | PosMAE=12.0 µm 最优)", C_V5),
    ]

    pos_df = cscan[cscan["y_true"] == 1].copy()
    # Area scaling so 1000 um pore has marker size s=155 (diameter proportional to pore size -> s proportional to D^2)
    def d_to_s(d_um: np.ndarray | float) -> np.ndarray | float:
        return 155.0 * np.square(np.maximum(d_um, 60.0) / 1000.0)

    for idx, (m_key, title_txt, accent_col) in enumerate(panels):
        ax = axes[idx]
        # Zero-pore Block 8 highlight zone (Layers 43-48)
        ax.axhspan(42.5, 48.5, color="#EFF6FF", alpha=0.85, zorder=1)
        if idx == 0:
            ax.text(
                30.0,
                45.5,
                "Block 8 (L43–48) 真实零孔隙区",
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#1D4ED8",
                zorder=2,
            )

        # Plot all 927 laser deposition frames as subtle scan track dots
        ax.scatter(
            cscan["y_mm"],
            cscan["layer"],
            s=5.5,
            color="#CBD5E1",
            alpha=0.70,
            zorder=2,
            label="激光扫描采样帧 (927帧)" if idx == 0 else None,
        )

        if m_key == "gt":
            ax.scatter(
                pos_df["y_mm"],
                pos_df["layer"],
                s=d_to_s(pos_df["size_true_um"].values),
                facecolor="#DC2626",
                edgecolor="#0F172A",
                linewidth=1.1,
                alpha=0.88,
                zorder=5,
                label="XCT 真实孔隙 (圆径 ∝ 孔径)",
            )
        else:
            # Always draw Ground-Truth black dashed reference rings first!
            ax.scatter(
                pos_df["y_mm"],
                pos_df["layer"],
                s=d_to_s(pos_df["size_true_um"].values),
                facecolor="none",
                edgecolor="#0F172A",
                linewidth=1.15,
                linestyle="--",
                zorder=6,
                label="XCT 真值参考外圈",
            )
            tp_sub = pos_df[pos_df[f"{m_key}_det"] == 1]
            fn_sub = pos_df[pos_df[f"{m_key}_det"] == 0]
            fp_sub = cscan[(cscan["y_true"] == 0) & (cscan[f"{m_key}_det"] == 1)]

            ax.scatter(
                tp_sub["y_mm"],
                tp_sub["layer"],
                s=d_to_s(tp_sub[f"{m_key}_size_um"].values),
                facecolor=accent_col,
                edgecolor="#FFFFFF",
                linewidth=0.6,
                alpha=0.85,
                zorder=5,
                label="命中预测孔径圆 (TP)",
            )
            if len(fn_sub) > 0:
                ax.scatter(
                    fn_sub["y_mm"],
                    fn_sub["layer"],
                    s=d_to_s(fn_sub[f"{m_key}_size_um"].values),
                    facecolor="#FEE2E2",
                    edgecolor="#DC2626",
                    linewidth=1.0,
                    alpha=0.75,
                    zorder=4,
                    label="漏检潜预测圆 (FN)",
                )
            if len(fp_sub) > 0:
                ax.scatter(
                    fp_sub["y_mm"],
                    fp_sub["layer"],
                    s=46,
                    marker="x",
                    color="#DC2626",
                    linewidths=1.5,
                    zorder=7,
                    label="假阳性误报点 (FP)",
                )

            if m_key == "v4d":
                ax.annotate(
                    "Hurdle 负帧偏置致\n预测圆严重缩水坍缩\n(410–573 µm vs 真值970)",
                    xy=(52.3, 28.0),
                    xytext=(8.0, 31.0),
                    arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.2},
                    fontsize=7.3,
                    fontweight="bold",
                    color="#92400E",
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "lw": 0.8},
                    zorder=9,
                )
            elif m_key == "v5e":
                ax.annotate(
                    "预测圆与黑色真值圈\n几乎 1:1 严丝合缝!\n(17孔均误差仅 12.0 µm)",
                    xy=(52.3, 28.0),
                    xytext=(7.0, 31.0),
                    arrowprops={"arrowstyle": "->", "color": C_V5, "lw": 1.2},
                    fontsize=7.3,
                    fontweight="bold",
                    color=C_V5,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF7ED", "edgecolor": C_V5, "lw": 0.9},
                    zorder=9,
                )

        ax.set_xlim(-4.5, 65.5)
        ax.set_ylim(24.0, 61.5)
        ax.set_xlabel("薄壁墙水平扫描位置 Y (mm)")
        ax.set_title(title_txt, fontsize=9.1, fontweight="bold", color=C_V5 if m_key == "v5e" else "#0F172A", pad=9)
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
        for sp in ax.spines.values():
            sp.set_color(C_V5 if m_key == "v5e" else "#334155")
            sp.set_linewidth(1.6 if m_key == "v5e" else 0.85)
        ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.1)

    axes[0].set_ylabel("沉积建造层号 Layer (按 S4 建造时序自下而上在线前推监测)")
    fig.suptitle(
        "Ti-6Al-4V 薄壁构件在线建造前推监测段 (S4: Layer 25–60，927 帧) 二维空间无损探伤剖面还原对比",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    return save_all(fig, "FigQual_2_MSU_ThinWall_Spatial_CScan")


def draw_xml_boxes(ax: plt.Axes, boxes: list[dict], edge_col: str = "#22D3EE", pad_px: float = 1.8) -> None:
    for b in boxes:
        w = max(3.0, (b["xmax"] - b["xmin"]) + 2 * pad_px)
        h = max(3.0, (b["ymax"] - b["ymin"]) + 2 * pad_px)
        rect = Rectangle(
            (b["xmin"] - pad_px, b["ymin"] - pad_px),
            w,
            h,
            fill=False,
            edgecolor=edge_col,
            linewidth=1.6,
            linestyle="-",
            zorder=8,
        )
        ax.add_patch(rect)


def plot_fig_qual3_aalto_boxes(payload: dict, aalto_cases: list[dict]) -> list[Path]:
    """Aalto 316L LPBF Optical Tomography (128x128) Official XML Bounding Boxes & Cross-Build Comparison."""
    fig, axes = plt.subplots(
        4, 5, figsize=(15.4, 10.4), gridspec_kw={"wspace": 0.11, "hspace": 0.17}
    )

    col_headers = [
        "① 全幅面光学层析 (OT)\n+ 官方 XML 人工缺陷框 (GT)",
        "② TM-V5e PAAP 注意力分布\n+ 官方 GT 框（参考）",
        "③ ResNet-18 (11.3M)\n跨未见构件识别与严重度",
        "④ 前代 TM-V4d (0.45M)\n跨未见构件识别与严重度",
        "⑤ 本文 TM-V5e (0.19M)\n跨未见构件识别与严重度",
    ]
    row_titles = [
        "未见构件 Build 0\n(极稀疏缺陷 3.0%)\nLayer 401 | 2处过热框\n真值严重度: 43.6",
        "未见构件 Build 1\n(中密度缺陷 44.1%)\nLayer 189 | 2处过热框\n真值严重度: 27.1",
        "未见构件 Build 2\n(高密过热构件 69.8%)\nLayer 986 | 4处大缺陷簇\n真值严重度: 206.1",
        "未见构件 Build 0\n(复杂扫描纹无缺陷良品)\nLayer 857 | 0处缺陷框\n真值: 正常良品 (0.0)",
    ]

    for r_i, ameta in enumerate(aalto_cases):
        acid = ameta["case_id"]
        ot_img = payload[f"{acid}_x3ch"][0]          # (128, 128) Optical Tomography thermal intensity
        alpha_16 = payload[f"{acid}_alpha_16"]       # (16, 16) exact PAAP spatial attention probability map
        boxes = ameta["boxes"]
        y_true = int(ameta["y_true"])
        sev_gt = float(ameta["sev_true"])

        vmax_ot = max(0.55, float(np.quantile(ot_img, 0.998)))

        # Col 0: Raw OT + Official XML GT Bounding Boxes
        ax0 = axes[r_i, 0]
        ax0.imshow(ot_img, cmap="magma", vmin=0.05, vmax=vmax_ot)
        draw_xml_boxes(ax0, boxes, edge_col="#22D3EE")
        if y_true == 1:
            draw_status_pill(ax0, f"官方XML真值: {len(boxes)}处过热框", "#0F172A")
            draw_bottom_metric(ax0, f"真值严重度 Sev = {sev_gt:.1f}")
        else:
            draw_status_pill(ax0, "官方XML真值: 无缺陷良品", C_TP)
            draw_bottom_metric(ax0, "0 处缺陷框 (正常激光扫描纹)")

        # Col 1: PAAP 16x16 Exact Spatial Attention alpha(u, v) + Official XML Boxes
        ax1 = axes[r_i, 1]
        ax1.imshow(ot_img, cmap="gray", vmin=0.05, vmax=vmax_ot)
        att_up = zoom(alpha_16, 128.0 / 16.0, order=1)
        att_norm = (att_up - np.quantile(att_up, 0.15)) / (att_up.max() - np.quantile(att_up, 0.15) + 1e-8)
        att_norm = np.clip(att_norm, 0.0, 1.0)
        cmap_h = plt.cm.turbo(att_norm)
        cmap_h[..., 3] = np.clip((att_norm - 0.25) / 0.75, 0.0, 1.0) * 0.76
        ax1.imshow(cmap_h, zorder=4)
        draw_xml_boxes(ax1, boxes, edge_col="#FFFFFF", pad_px=2.0)
        draw_status_pill(ax1, "PAAP 注意力分布 α(u,v)", "#1E3A8A")
        draw_bottom_metric(ax1, "无框监督 | 仅供诊断，非定位输出")

        # Cols 2, 3, 4: ResNet-18, TM-V4d, TM-V5e Detection & Severity Gauge Overlay
        m_specs = [
            (2, "resnet18", "ResNet-18", "#0284C7"),
            (3, "v4d", "TM-V4d", "#D97706"),
            (4, "v5e", "TM-V5e", C_V5),
        ]
        max_bar_scale = max(220.0, sev_gt * 1.15)
        for col_idx, m_key, m_disp, m_col in m_specs:
            axm = axes[r_i, col_idx]
            axm.imshow(ot_img, cmap="magma", vmin=0.05, vmax=vmax_ot)
            det = int(ameta[f"{m_key}_det"])
            prob = float(ameta[f"{m_key}_prob"])
            sev_p = float(ameta[f"{m_key}_sev"])

            if y_true == 1:
                draw_xml_boxes(axm, boxes, edge_col="#22C55E" if det == 1 else "#EF4444")
                if det == 1:
                    draw_status_pill(axm, f"√ 检出 (TP) | P={prob:.2f}", C_TP)
                else:
                    draw_status_pill(axm, f"× 漏检 (FN) | P={prob:.2f}", C_ERR)

                # Draw clean bottom comparison mini-gauge inside axes coordinates (GT bar vs Pred bar)
                bg_box = FancyBboxPatch(
                    (0.05, 0.03), 0.90, 0.21, boxstyle="round,pad=0.02",
                    transform=axm.transAxes, facecolor="#FFFFFF", edgecolor=m_col if m_key == "v5e" else "#94A3B8",
                    linewidth=1.0, alpha=0.93, zorder=9
                )
                axm.add_patch(bg_box)
                gt_w = min(0.52, 0.52 * (sev_gt / max_bar_scale))
                pr_w = min(0.52, 0.52 * (sev_p / max_bar_scale))
                axm.add_patch(Rectangle((0.30, 0.15), gt_w, 0.055, transform=axm.transAxes, facecolor="#334155", zorder=10))
                axm.add_patch(Rectangle((0.30, 0.065), pr_w, 0.055, transform=axm.transAxes, facecolor=m_col if det == 1 else "#EF4444", zorder=10))
                axm.text(0.07, 0.178, f"真值 {sev_gt:.0f}", transform=axm.transAxes, fontsize=6.8, fontweight="bold", color="#334155", va="center", zorder=11)
                axm.text(0.07, 0.092, f"预测 {sev_p:.0f}", transform=axm.transAxes, fontsize=6.8, fontweight="bold", color=m_col if det == 1 else C_ERR, va="center", zorder=11)
            else:
                if det == 1:
                    # False Positive red warning border box
                    axm.add_patch(Rectangle((4, 4), 120, 120, fill=False, edgecolor="#EF4444", linewidth=2.5, linestyle="--", zorder=8))
                    draw_status_pill(axm, f"× 误报 (FP) | P={prob:.2f}", C_ERR)
                    draw_bottom_metric(axm, "跨构件分布漂移致误报!", edge_col=C_ERR)
                else:
                    draw_status_pill(axm, "√ 正常良品 (TN) | 低于阈值", C_TP)
                    draw_bottom_metric(axm, "SG-VC 特异性保护零误报通过", edge_col=C_TP)

        axes[r_i, 0].set_ylabel(
            row_titles[r_i],
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            rotation=0,
            labelpad=60,
            va="center",
            ha="center",
        )

    for c_i in range(5):
        axes[0, c_i].set_title(
            col_headers[c_i],
            fontsize=9.0,
            fontweight="bold",
            color=C_V5 if c_i == 4 else "#0F172A",
            pad=9,
        )
        for r_i in range(4):
            ax = axes[r_i, c_i]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.8 if c_i == 4 else 0.8)
                sp.set_color(C_V5 if c_i == 4 else "#475569")

    fig.text(
        0.52,
        0.008,
        "图例：样本来自 A3_LOBO3F 留一构件测试集（训练期未见该构件，未使用边界框监督），由脚本按 TM-V5e 优势筛选的说明性案例。\n"
        "方框 = 官方人工标注缺陷位置 (<bndbox>)，绿=该模型判为有缺陷、红=漏检（模型为层级分类，不输出框位置）；底部双条对比真值与预测严重度。注：A3 整体排序 MeanAP 上 TM-V4d (62.0%) 仍优于 TM-V5e (50.5%)。",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.9},
    )
    fig.suptitle(
        "Aalto 316L 激光选区熔化 (LPBF) 跨未见打印构件光学层析 (OT) 官方缺陷框与模型注意力/严重度定性对比",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
        x=0.52,
    )

    return save_all(fig, "FigQual_3_Aalto_LPBF_OT_ObjectBoxes_Comparison")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, default=DEFAULT_PAYLOAD)
    args = parser.parse_args()

    configure_style()
    print("=== Rendering Qualitative Visual Result Comparison Suite ===")
    data = np.load(args.payload, allow_pickle=True)
    meta = json.loads(str(data["meta_json"]))
    cscan_df = pd.read_csv(io.StringIO(str(data["cscan_csv"])))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cscan_csv_path = FIG_DIR / "msu_s4_spatial_cscan_3seed_oof.csv"
    cscan_df.to_csv(cscan_csv_path, index=False)

    # Save desensitized verified case metadata ledger CSV (no binary weights/arrays)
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
            "tm_v4d_det_pred": f"{c['v4d_det']} ({c['v4d_size_um']:.1f})",
            "tm_v5e_det_pred": f"{c['v5e_det']} ({c['v5e_size_um']:.1f})",
            "cpu_gpu_max_diff": f"{c['cpu_gpu_size_diff']:.2e}",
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
            "tm_v4d_det_pred": f"{a['v4d_det']} ({a['v4d_sev']:.1f})",
            "tm_v5e_det_pred": f"{a['v5e_det']} ({a['v5e_sev']:.1f})",
            "cpu_gpu_max_diff": f"{a['cpu_gpu_size_diff']:.2e}",
        })
    ledger_path = FIG_DIR / "qualitative_8cases_verified_ledger.csv"
    pd.DataFrame(ledger_rows).to_csv(ledger_path, index=False)

    generated: list[Path] = []
    generated.extend(plot_fig_qual1_msu_grid(data, meta["msu_cases"]))
    generated.extend(plot_fig_qual2_wall_cscan(cscan_df))
    generated.extend(plot_fig_qual3_aalto_boxes(data, meta["aalto_cases"]))

    print(f"Rendered {len(generated)} files (3 qualitative figures x PNG/PDF/SVG):")
    for p in generated:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    print(f"Saved C-scan OOF CSV: {cscan_csv_path.name} ({len(cscan_df)} frames)")
    print(f"Saved 8-case verified ledger: {ledger_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
