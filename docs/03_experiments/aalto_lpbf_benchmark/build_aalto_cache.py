import os, glob, time, json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

BASE = "/root/autodl-tmp/supplementary_datasets/aalto_lpbf_ot/original/Original Images and manual labels"
OUT_DIR = "/root/autodl-tmp/aalto_lpbf_benchmark"
IMG_SIZE = 128

def extract_one(item):
    bid, layer, ot_path, pb_path, xml_path = item
    # 1. OT image -> 128x128 RGB + 19D coordinate-free thermal descriptors
    with Image.open(ot_path) as im:
        im_small = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        rgb = np.asarray(im_small, dtype=np.float32) / 255.0  # (128,128,3)

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rb_diff = r - b

    # Gradients on 128x128 luminance
    gx = np.diff(lum, axis=1, prepend=lum[:, :1])
    gy = np.diff(lum, axis=0, prepend=lum[:1, :])
    gmag = np.sqrt(gx * gx + gy * gy)

    # Local high-pass anomaly via box blur (5x5 approximated by PIL)
    lum_u8 = Image.fromarray(np.clip(lum * 255.0, 0, 255).astype(np.uint8))
    blur = np.asarray(lum_u8.filter(ImageFilter.BoxBlur(4)), dtype=np.float32) / 255.0
    hp = lum - blur

    l_mean = float(np.mean(lum))
    l_std = float(np.std(lum))
    l_max = float(np.max(lum))
    q50, q90, q95, q99, q995, q999 = [float(x) for x in np.percentile(lum, [50, 90, 95, 99, 99.5, 99.9])]
    f100 = float(np.mean(lum > (100.0 / 255.0)))
    f150 = float(np.mean(lum > (150.0 / 255.0)))
    f200 = float(np.mean(lum > (200.0 / 255.0)))
    rb_mean = float(np.mean(rb_diff))
    rb_p99 = float(np.percentile(rb_diff, 99))
    g_mean = float(np.mean(gmag))
    g_p99 = float(np.percentile(gmag, 99))
    hp_max = float(np.max(hp))
    hp_p99 = float(np.percentile(hp, 99))
    skew = float(np.mean(((lum - l_mean) / (l_std + 1e-6)) ** 3))

    f19 = [
        l_mean, l_std, l_max,
        q50, q90, q95, q99, q995, q999,
        f100, f150, f200,
        rb_mean, rb_p99,
        g_mean, g_p99,
        hp_max, hp_p99, skew
    ]

    # 2. PB image -> 8D powder-bed descriptors
    with Image.open(pb_path) as pim:
        pim_s = pim.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        pb = np.asarray(pim_s, dtype=np.float32) / 255.0
    pgx = np.diff(pb, axis=1, prepend=pb[:, :1])
    pgy = np.diff(pb, axis=0, prepend=pb[:1, :])
    pgmag = np.sqrt(pgx * pgx + pgy * pgy)
    pb_q05, pb_q25, pb_q75, pb_q95 = [float(x) for x in np.percentile(pb, [5, 25, 75, 95])]
    f8_pb = [
        float(np.mean(pb)), float(np.std(pb)),
        pb_q05, pb_q95, pb_q75 - pb_q25,
        float(np.mean(pgmag)), float(np.percentile(pgmag, 99)),
        float(np.mean(pb < 0.25))
    ]

    # 3. Labels from XML (strictly n_boxes >= 1 -> positive)
    n_boxes, tot_area = 0, 0
    if xml_path is not None and os.path.exists(xml_path):
        root = ET.parse(xml_path).getroot()
        objs = root.findall("object")
        n_boxes = len(objs)
        for o in objs:
            bb = o.find("bndbox")
            w = max(0, int(float(bb.find("xmax").text)) - int(float(bb.find("xmin").text)))
            h = max(0, int(float(bb.find("ymax").text)) - int(float(bb.find("ymin").text)))
            tot_area += w * h
    y = 1 if n_boxes >= 1 else 0
    # Normalized equivalent defect diameter in [0, 1]
    y_sev = float(np.sqrt(tot_area) / 2000.0) if y == 1 else 0.0

    # CHW float16 image tensor
    img_chw = np.transpose(rgb, (2, 0, 1)).astype(np.float16)
    return (bid, layer, y, y_sev, n_boxes, tot_area, img_chw, np.array(f19 + f8_pb, dtype=np.float32))

def main():
    t0 = time.time()
    ot_imgs = sorted(glob.glob(os.path.join(BASE, "OT", "*.jpg")))
    pb_imgs = sorted(glob.glob(os.path.join(BASE, "PB", "*.jpg")))
    ot_xmls = {os.path.splitext(os.path.basename(x))[0]: x for x in glob.glob(os.path.join(BASE, "OT_label", "*.xml"))}

    pb_map = {}
    for p in pb_imgs:
        toks = os.path.splitext(os.path.basename(p))[0].split("_")
        pb_map[(toks[0], int(toks[1]))] = p

    items = []
    for p in ot_imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        toks = stem.split("_")
        bid, layer = toks[0], int(toks[1])
        if (bid, layer) not in pb_map:
            continue
        items.append((bid, layer, p, pb_map[(bid, layer)], ot_xmls.get(stem, None)))

    # Sort deterministically by (build_id, layer)
    items.sort(key=lambda x: (x[0], x[1]))
    print(f"Processing {len(items)} aligned OT+PB layers across {len(set(x[0] for x in items))} builds...")

    n_workers = min(os.cpu_count() or 4, 8)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(extract_one, items, chunksize=32))

    bids = [r[0] for r in results]
    build_names = sorted(list(set(bids)))
    build_to_idx = {b: i for i, b in enumerate(build_names)}
    build_idx = np.array([build_to_idx[b] for b in bids], dtype=np.int64)
    layers = np.array([r[1] for r in results], dtype=np.int64)
    y = np.array([r[2] for r in results], dtype=np.int64)
    y_sev = np.array([r[3] for r in results], dtype=np.float32)
    n_boxes = np.array([r[4] for r in results], dtype=np.int64)
    tot_area = np.array([r[5] for r in results], dtype=np.int64)
    imgs = np.stack([r[6] for r in results], axis=0)  # (N, 3, 128, 128) float16
    feats = np.stack([r[7] for r in results], axis=0) # (N, 27) float32

    # Assign 10 contiguous layer blocks across the 3 builds for protocol A2:
    # Build 0 (999 layers) -> blocks 0..3 (4 blocks)
    # Build 1 (271 layers) -> blocks 4..5 (2 blocks)
    # Build 2 (1366 layers) -> blocks 6..9 (4 blocks)
    block_id = np.zeros(len(results), dtype=np.int64)
    alloc = {0: (0, 4), 1: (4, 2), 2: (6, 4)}
    for b_i, (start_blk, n_blk) in alloc.items():
        idxs = np.where(build_idx == b_i)[0]
        chunks = np.array_split(idxs, n_blk)
        for j, ch in enumerate(chunks):
            block_id[ch] = start_blk + j

    feat_names = [
        "ot_mean", "ot_std", "ot_max",
        "ot_q50", "ot_q90", "ot_q95", "ot_q99", "ot_q995", "ot_q999",
        "ot_f100", "ot_f150", "ot_f200",
        "ot_rb_mean", "ot_rb_p99",
        "ot_grad_mean", "ot_grad_p99",
        "ot_hp_max", "ot_hp_p99", "ot_skew",
        "pb_mean", "pb_std", "pb_q05", "pb_q95", "pb_iqr",
        "pb_grad_mean", "pb_grad_p99", "pb_dark_frac"
    ]

    cache = {
        "imgs": torch.from_numpy(imgs),           # (N, 3, 128, 128) float16
        "feats_27d": torch.from_numpy(feats),     # (N, 27) float32
        "y": torch.from_numpy(y),                 # (N,) int64
        "y_sev": torch.from_numpy(y_sev),         # (N,) float32
        "build_idx": torch.from_numpy(build_idx), # (N,) int64
        "layers": torch.from_numpy(layers),       # (N,) int64
        "block_id": torch.from_numpy(block_id),   # (N,) int64
        "n_boxes": torch.from_numpy(n_boxes),
        "tot_area": torch.from_numpy(tot_area),
        "build_names": build_names,
        "feat_names": feat_names,
    }
    out_pt = os.path.join(OUT_DIR, "aalto_ot_pb_cache_128.pt")
    torch.save(cache, out_pt)

    # Save tabular CSV & split audit
    df = pd.DataFrame(feats, columns=feat_names)
    df.insert(0, "build_name", bids)
    df.insert(1, "build_idx", build_idx)
    df.insert(2, "layer", layers)
    df.insert(3, "block_id", block_id)
    df.insert(4, "y", y)
    df.insert(5, "y_sev", y_sev)
    df.insert(6, "n_boxes", n_boxes)
    df.to_csv(os.path.join(OUT_DIR, "aalto_tabular_27d.csv"), index=False)

    # Block summary audit
    blk_rows = []
    for blk in range(10):
        m = block_id == blk
        b_i = int(build_idx[m][0])
        blk_rows.append({
            "block_id": blk,
            "build_idx": b_i,
            "build_name": build_names[b_i],
            "n_samples": int(m.sum()),
            "n_pos": int(y[m].sum()),
            "pos_rate_pct": round(float(y[m].mean() * 100), 2),
            "layer_min": int(layers[m].min()),
            "layer_max": int(layers[m].max()),
        })
    blk_df = pd.DataFrame(blk_rows)
    blk_df.to_csv(os.path.join(OUT_DIR, "aalto_block_audit.csv"), index=False)

    print(f"\nDONE in {time.time()-t0:.1f}s | Cache: {out_pt} ({os.path.getsize(out_pt)/1024/1024:.1f} MB)")
    print(f"Total samples={len(y)}, Pos={int(y.sum())} ({y.mean()*100:.2f}%), Sev(pos) range=[{y_sev[y==1].min():.4f}, {y_sev[y==1].max():.4f}]")
    print("\n=== A2 Contiguous Block Audit ===")
    print(blk_df.to_string(index=False))

if __name__ == "__main__":
    main()
