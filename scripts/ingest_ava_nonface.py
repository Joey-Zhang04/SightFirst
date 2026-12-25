import concurrent.futures
import json
import math
import os
import random
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

OUT_DIR = Path("./data/ava_nonface")
CAND_DIR = OUT_DIR / "candidates"
IMG_DIR = OUT_DIR / "images"
OUT_JSON = OUT_DIR / "ava_nonface_400.json"
OUT_MD = OUT_DIR / "ava_nonface_report.md"
SWIFT_BIN = Path("./scripts/detect_faces_bin")

HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=trojblue/AVA-aesthetics-10pct-min50-10bins"
    "&config=default&split=validation&offset={offset}&length={length}"
)


def fetch_page(offset: int, length: int = 100) -> list:
    url = HF_ROWS_URL.format(offset=offset, length=length)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
                return data.get("rows", [])
        except Exception as e:
            if attempt == 2:
                print(f"  WARN page offset={offset} failed: {e}", flush=True)
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def compute_hist_stats(counts: list) -> dict:
    # counts is length-10 list for integer scores 1..10
    scores = np.arange(1, len(counts) + 1, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(c))
    if total <= 0:
        return None
    probs = c / total
    mean = float(np.sum(scores * probs))
    var = float(np.sum(probs * (scores - mean) ** 2))
    # Sample std correction
    std = math.sqrt(var * (total / max(1.0, total - 1.0)))
    # Expanded array for exact median & IQR
    expanded = np.repeat(scores, c.astype(int))
    q25, med, q75 = np.percentile(expanded, [25, 50, 75])
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log(nz)))
    return {
        "total_votes": int(total),
        "rating_counts": [int(x) for x in counts],
        "unweighted_mean": round(mean, 4),
        "unweighted_std": round(std, 4),
        "unweighted_median": round(float(med), 3),
        "unweighted_iqr": round(float(q75 - q25), 3),
        "entropy": round(entropy, 4),
        "pomp_mean": round((mean - 1.0) / 9.0, 4),
    }


def download_one(item):
    img_id = item["image_id"]
    url = item["image_src"]
    dest = CAND_DIR / f"ava_{img_id}.jpg"
    if dest.exists() and dest.stat().st_size > 1000:
        return img_id, str(dest)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                buf = r.read()
                if len(buf) > 1000:
                    dest.write_bytes(buf)
                    return img_id, str(dest)
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return img_id, None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Fetching 1,800 AVA validation rows metadata from Hugging Face Datasets Server...", flush=True)
    all_rows = []
    offsets = list(range(0, 1800, 100))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for page_rows in ex.map(fetch_page, offsets):
            all_rows.extend(page_rows)
    print(f"   Fetched {len(all_rows)} rows.", flush=True)

    parsed = []
    seen_ids = set()
    for r in all_rows:
        row = r.get("row", {})
        iid = str(row.get("image_id", ""))
        if not iid or iid in seen_ids:
            continue
        counts = row.get("rating_counts") or []
        img_obj = row.get("image") or {}
        src = img_obj.get("src", "")
        if len(counts) != 10 or not src:
            continue
        st = compute_hist_stats(counts)
        if not st or st["total_votes"] < 50:
            continue
        seen_ids.add(iid)
        parsed.append({
            "image_id": iid,
            "image_src": src,
            "width": img_obj.get("width", 0),
            "height": img_obj.get("height", 0),
            **st,
        })

    print(f"   Valid AVA candidates (votes >= 50, 10-bin dist): {len(parsed)}", flush=True)

    # Stratify into 3 mean tiers (tertiles) x 2 std extremes (bottom 120 & top 120 per tertile -> ~720 candidates)
    means = np.array([x["unweighted_mean"] for x in parsed])
    t1, t2 = np.percentile(means, [33.3, 66.7])

    tiers = {
        "low_mean": [x for x in parsed if x["unweighted_mean"] <= t1],
        "mid_mean": [x for x in parsed if t1 < x["unweighted_mean"] <= t2],
        "high_mean": [x for x in parsed if x["unweighted_mean"] > t2],
    }

    cand_pool = []
    for tname, tlist in tiers.items():
        tlist.sort(key=lambda x: x["unweighted_std"])
        # Pick 125 lowest-std (high consensus) and 125 highest-std (high disagreement) per tier
        n_pick = min(125, len(tlist) // 2)
        for x in tlist[:n_pick]:
            cand_pool.append({**x, "mean_tier": tname, "disagreement_group": "high_consensus"})
        for x in tlist[-n_pick:]:
            cand_pool.append({**x, "mean_tier": tname, "disagreement_group": "high_disagreement"})

    print(f"2) Downloading {len(cand_pool)} stratified AVA candidate images...", flush=True)
    path_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for iid, lp in ex.map(download_one, cand_pool):
            if lp:
                path_map[iid] = lp
    print(f"   Downloaded {len(path_map)}/{len(cand_pool)} images.", flush=True)

    print("3) Running native Apple Vision face detection to filter pure NON-FACE (face_count == 0) photography...", flush=True)
    img_paths = list(path_map.values())
    proc = subprocess.run(
        [str(SWIFT_BIN)],
        input=json.dumps(img_paths).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    face_rows = json.loads(proc.stdout.decode("utf-8"))
    face_by_path = {r["path"]: r for r in face_rows}

    non_face_cands = []
    face_filtered_out = 0
    for x in cand_pool:
        lp = path_map.get(x["image_id"])
        if not lp:
            continue
        fr = face_by_path.get(lp, {})
        if not fr.get("ok"):
            continue
        if fr.get("face_count", 0) == 0:
            non_face_cands.append({**x, "cand_path": lp, "img_width": fr["width"], "img_height": fr["height"]})
        else:
            face_filtered_out += 1

    print(f"   Pure non-face photos (face_count==0): {len(non_face_cands)} | Excluded with faces: {face_filtered_out}", flush=True)

    # Select final 400 balanced across 3 mean tiers x 2 disagreement groups (~67 per cell)
    final_items = []
    target_per_cell = [
        ("low_mean", "high_consensus", 67),
        ("low_mean", "high_disagreement", 67),
        ("mid_mean", "high_consensus", 67),
        ("mid_mean", "high_disagreement", 67),
        ("high_mean", "high_consensus", 66),
        ("high_mean", "high_disagreement", 66),
    ]
    used_ids = set()
    for mt, dg, quota in target_per_cell:
        cell = [x for x in non_face_cands if x["mean_tier"] == mt and x["disagreement_group"] == dg]
        # Sort to maximize clean contrast: lowest std for high_consensus, highest std for high_disagreement
        cell.sort(key=lambda x: x["unweighted_std"], reverse=(dg == "high_disagreement"))
        picked = cell[:quota]
        for x in picked:
            used_ids.add(x["image_id"])
            final_items.append(x)

    # Top up if any cell fell slightly short of 400
    if len(final_items) < 400:
        leftover = [x for x in non_face_cands if x["image_id"] not in used_ids]
        for x in leftover[: 400 - len(final_items)]:
            final_items.append(x)

    # Move final images into IMG_DIR and clean up unused candidates
    unified_items = []
    all_means = np.array([x["unweighted_mean"] for x in final_items], dtype=np.float64)
    mu, sd = float(np.mean(all_means)), float(np.std(all_means, ddof=1))
    sorted_means = np.sort(all_means)

    for x in final_items:
        src = Path(x["cand_path"])
        dst = IMG_DIR / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        m = x["unweighted_mean"]
        z = round((m - mu) / sd, 3) if sd > 1e-6 else 0.0
        pct = round(float(np.sum(sorted_means <= m)) / len(sorted_means), 3)
        unified_items.append({
            "item_id": f"ava_{x['image_id']}",
            "domain": "photography_non_face",
            "source_dataset": "AVA (trojblue/AVA-aesthetics-10pct-min50-10bins)",
            "primary_image_path": str(dst),
            "width": x["img_width"],
            "height": x["img_height"],
            "face_count": 0,
            "scale_min": 1,
            "scale_max": 10,
            "scale_rubric": [
                "1分: 摄影美学极差（构图/光线/画质明显缺陷）",
                "5分: 普通日常摄影水准（中规中矩）",
                "10分: 顶级艺术摄影作品（构图、光影与视觉冲击力俱佳）",
            ],
            "mean_tier": x["mean_tier"],
            "disagreement_group": x["disagreement_group"],
            "ratings": {
                "n_valid": x["total_votes"],
                "rating_counts_1_to_10": x["rating_counts"],
                "unweighted_mean": x["unweighted_mean"],
                "unweighted_std": x["unweighted_std"],
                "unweighted_median": x["unweighted_median"],
                "unweighted_iqr": x["unweighted_iqr"],
                "entropy": x["entropy"],
                "pomp_mean": x["pomp_mean"],
            },
            "within_domain_zscore": z,
            "within_domain_percentile": pct,
        })

    # Clean up candidates dir to save disk space
    shutil.rmtree(CAND_DIR, ignore_errors=True)

    # Construct 200 balanced within-domain Pairwise pairs (|diff| >= 0.5, stratified by consensus/disagreement & margin)
    rng = random.Random(42)
    hc_items = [it for it in unified_items if it["disagreement_group"] == "high_consensus"]
    hd_items = [it for it in unified_items if it["disagreement_group"] == "high_disagreement"]

    def sample_pairs(pool, target_n, group_tag):
        cands = []
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                diff = abs(pool[i]["ratings"]["unweighted_mean"] - pool[j]["ratings"]["unweighted_mean"])
                if diff >= 0.5:
                    cands.append((pool[i], pool[j], diff))
        rng.shuffle(cands)
        cands.sort(key=lambda x: x[2])
        if len(cands) > target_n:
            step = len(cands) / float(target_n)
            chosen = [cands[int(k * step)] for k in range(target_n)]
        else:
            chosen = cands
        out_pairs = []
        for a, b, diff in chosen:
            if rng.random() < 0.5:
                ia, ib = a, b
            else:
                ia, ib = b, a
            out_pairs.append({
                "pair_id": f"ava_{ia['item_id'][4:]}_{ib['item_id'][4:]}",
                "domain": "photography_non_face",
                "pair_group": group_tag,
                "scale_min": 1,
                "scale_max": 10,
                "item_a_id": ia["item_id"],
                "item_b_id": ib["item_id"],
                "image_a_path": ia["primary_image_path"],
                "image_b_path": ib["primary_image_path"],
                "human_mean_a": ia["ratings"]["unweighted_mean"],
                "human_mean_b": ib["ratings"]["unweighted_mean"],
                "human_std_a": ia["ratings"]["unweighted_std"],
                "human_std_b": ib["ratings"]["unweighted_std"],
                "pair_avg_std": round((ia["ratings"]["unweighted_std"] + ib["ratings"]["unweighted_std"]) / 2.0, 4),
                "human_margin": round(diff, 4),
                "human_winner": "A" if ia["ratings"]["unweighted_mean"] > ib["ratings"]["unweighted_mean"] else "B",
            })
        return out_pairs

    pairs = sample_pairs(hc_items, 100, "high_consensus") + sample_pairs(hd_items, 100, "high_disagreement")

    payload = {
        "dataset_name": "AVA_NonFace_CrossDomain_400",
        "domain": "photography_non_face",
        "scale_min": 1,
        "scale_max": 10,
        "total_items": len(unified_items),
        "total_pairwise_pairs": len(pairs),
        "items": unified_items,
        "within_domain_pairwise": pairs,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write Markdown summary report
    hc_stds = [it["ratings"]["unweighted_std"] for it in hc_items]
    hd_stds = [it["ratings"]["unweighted_std"] for it in hd_items]
    votes = [it["ratings"]["n_valid"] for it in unified_items]
    lines = [
        "# 跨领域非人脸主观审美对照集构建报告（AVA Photography Non-Face 400）\n",
        "## 1. 数据集概况",
        f"- **数据源**：公开摄影美学数据集 AVA（`trojblue/AVA-aesthetics-10pct-min50-10bins`，原生 `1–10` 分制完整 10-bin 人类评分分布）",
        f"- **纯非人脸质检**：已用 Apple Vision 全量检测并严格保留 `face_count == 0`（从候选集中剔除 {face_filtered_out} 张含人脸照片，确保 100% 风景/建筑/静物/艺术摄影）",
        f"- **最终规模**：**{len(unified_items)} 张**纯非人脸摄影作品 + **{len(pairs)} 对**同领域清晰分差 Pairwise（`|Δ| ≥ 0.5`，100 对高共识 + 100 对高分歧）",
        f"- **人类评分密度**：平均每张图 **{np.mean(votes):.1f}** 人独立打分（最小 {min(votes)} 人，最大 {max(votes)} 人）",
        "",
        "## 2. 分层分布（均值三分位 × 分歧度两分组）\n",
        "| 均值档 | 高共识组 (High Consensus) | 高分歧组 (High Disagreement) | 合计 |",
        "|---|---:|---:|---:|",
    ]
    for mt in ("low_mean", "mid_mean", "high_mean"):
        c_hc = sum(1 for it in unified_items if it["mean_tier"] == mt and it["disagreement_group"] == "high_consensus")
        c_hd = sum(1 for it in unified_items if it["mean_tier"] == mt and it["disagreement_group"] == "high_disagreement")
        lines.append(f"| `{mt}` | {c_hc} | {c_hd} | {c_hc + c_hd} |")
    lines.extend([
        "",
        "## 3. 高共识组 vs 高分歧组人类标准差对比\n",
        f"- **高共识组（n={len(hc_items)}）**：人类 Std 均值 = **`{np.mean(hc_stds):.3f}`**（范围 `{min(hc_stds):.3f}–{max(hc_stds):.3f}`）",
        f"- **高分歧组（n={len(hd_items)}）**：人类 Std 均值 = **`{np.mean(hd_stds):.3f}`**（范围 `{min(hd_stds):.3f}–{max(hd_stds):.3f}`）",
        f"- **统一 Schema 文件**：`{OUT_JSON}`",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"DONE! Saved {len(unified_items)} non-face AVA items + {len(pairs)} pairs to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
