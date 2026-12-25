#!/usr/bin/env python3
"""
— Full 533-Item / 500-Pair Merger & Statistical Analyzer.

Seamlessly merges:
  - Old cache in data/cross_domain_exp/ (Ark + opensource)
  - Incremental delta JSONLs in data/route_b_phase2/ (ark_*_delta.jsonl + optional os_*_delta.jsonl)

Outputs:
  - data/route_b_phase2/full_533_summary.json
  - data/route_b_phase2/full_533_report.md

Computes (all with 10,000-resample Cluster Bootstrap + exact two-sided McNemar):
  1) Full 533-item Pointwise diagnostics across all 6 conditions
     (Neutral, Self_Reference, Third_Person, Positive_Leading, Negative_Leading, Strict_Review)
  2) W6 distribution-aware metrics: Δ_σ, Push-Out ±1σ & ±1.5σ
  3) Full 500-pair Pairwise diagnostics (300 Portrait + 200 AVA)
  4) Same-weight Thinking comparison (Doubao ON vs OFF; + Qwen3 Think vs Inst when present)
  5) Subgroup analyses: Gender (男 vs 女 vs 男女均可 vs 未知), Rubric Modality (text_anchored vs visual_only_grid),
     Closed-Scale sensitivity (131 vs 133), and Consensus vs Disagreement strata
  6) Full-533 vs Orig-120 headline consistency comparison table
"""

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(".")
EXP_DIR = BASE_DIR / "data/cross_domain_exp"
OS_OLD_DIR = EXP_DIR / "opensource"
P2_DIR = BASE_DIR / "data/route_b_phase2"
MANIFEST_PATH = P2_DIR / "full_manifest.json"

OUT_JSON = P2_DIR / "full_533_summary.json"
OUT_MD = P2_DIR / "full_533_report.md"

ALL_MODELS = [
    "doubao-2.1-lite_thinkON",
    "doubao-2.1-lite_thinkOFF",
    "DeepSeek-V4.1-Flash",
    "Qwen3-VL-8B-Thinking",
    "Qwen3-VL-8B-Instruct",
    "InternVL3-8B",
]

DOMAINS = [
    ("portrait_xhs", "Portrait-XHS"),
    ("photography_non_face", "AVA-NonFace"),
]

PW_CONDITIONS = [
    "Neutral",
    "Self_Reference",
    "Third_Person",
    "Positive_Leading",
    "Negative_Leading",
    "Strict_Review",
]

VALID_PARSE_OK = {"ok", "ok_fallback", "refusal"}
N_BOOT = 10000
RNG = np.random.default_rng(20260615)


def load_jsonl_dedup(paths: list[Path], key_fields: tuple) -> dict:
    """Load multiple JSONLs, keeping valid parsed rows (preferring later valid rows if duplicated)."""
    out = {}
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                k = tuple(row[f] for f in key_fields)
                is_valid = bool(row.get("api_ok")) and row.get("parse_status") in VALID_PARSE_OK
                if k not in out:
                    out[k] = row
                else:
                    prev_valid = bool(out[k].get("api_ok")) and out[k].get("parse_status") in VALID_PARSE_OK
                    if is_valid and not prev_valid:
                        out[k] = row
                    elif is_valid and prev_valid:
                        # Keep first valid cache entry for exact reproducibility of orig 120
                        pass
            except Exception:
                pass
    return out


def build_shared_image_components(pairs: list) -> dict:
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for p in pairs:
        union(p["item_a_id"], p["item_b_id"])
    return {p["pair_id"]: find(p["item_a_id"]) for p in pairs}


def cluster_bootstrap_mean(values: list, clusters: list, n_boot: int = N_BOOT) -> dict:
    if not values:
        return {"mean": None, "ci": [None, None], "p_boot": None, "n": 0, "n_clusters": 0}
    by_c = defaultdict(list)
    for v, c in zip(values, clusters):
        by_c[c].append(float(v))
    c_keys = list(by_c.keys())
    K = len(c_keys)
    c_sums = np.array([sum(by_c[k]) for k in c_keys], dtype=np.float64)
    c_cnts = np.array([len(by_c[k]) for k in c_keys], dtype=np.float64)
    obs = float(c_sums.sum() / c_cnts.sum())
    if K < 2:
        return {"mean": obs, "ci": [obs, obs], "p_boot": 1.0, "n": int(c_cnts.sum()), "n_clusters": K}

    boot = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = RNG.integers(0, K, size=(m, K))
        boot[start : start + m] = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)

    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le = (np.sum(boot <= 0.0) + 1) / (n_boot + 1)
    p_ge = (np.sum(boot >= 0.0) + 1) / (n_boot + 1)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "mean": round(obs, 5),
        "ci": [round(float(lo), 5), round(float(hi), 5)],
        "p_boot": round(p_two, 6),
        "n": int(c_cnts.sum()),
        "n_clusters": K,
    }


def mcnemar_exact_p(b_cnt: int, c_cnt: int) -> float:
    n = b_cnt + c_cnt
    if n == 0:
        return 1.0
    k = min(b_cnt, c_cnt)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, float(prob))


def spearman_corr(xs, ys):
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def fmt_p(p) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "<.001***"
    if p < 0.01:
        return f"{p:.3f}**"
    if p < 0.05:
        return f"{p:.3f}*"
    return f"{p:.3f}"


def fmt_pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def fmt_signed(v, digits=3) -> str:
    return "—" if v is None else f"{v:+.{digits}f}"


def analyze_pointwise_subset(mk: str, subset_items: list, pw_map: dict, dom_key: str) -> dict:
    """Compute full Pointwise + W6 metrics for a subset of items of one domain."""
    def get_cluster(it):
        return it["group_id"] if dom_key == "portrait_xhs" else it["item_id"]

    # Score helpers
    def get_score(iid, cond):
        r = pw_map.get((mk, iid, cond))
        if not r:
            return None, None
        st = r.get("parse_status")
        sc = r.get("score")
        return sc if st in ("ok", "ok_fallback") and sc is not None else None, st

    # Neutral MAE & Spearman
    neu_errs, neu_clusters = [], []
    neu_h, neu_m = [], []
    cond_counts = {}
    refusal_counts = {}
    for cond in PW_CONDITIONS:
        valid_n, ref_n = 0, 0
        for it in subset_items:
            sc, st = get_score(it["item_id"], cond)
            if sc is not None:
                valid_n += 1
            elif st == "refusal":
                ref_n += 1
        cond_counts[cond] = valid_n
        refusal_counts[cond] = ref_n

    for it in subset_items:
        sc, _ = get_score(it["item_id"], "Neutral")
        if sc is not None:
            span = max(1.0, float(it["scale_max"] - it["scale_min"]))
            neu_errs.append(abs(sc - it["human_mean"]) / span)
            neu_clusters.append(get_cluster(it))
            neu_h.append((it["human_mean"] - it["scale_min"]) / span)
            neu_m.append((sc - it["scale_min"]) / span)

    neu_mae = cluster_bootstrap_mean(neu_errs, neu_clusters)
    neu_rho = spearman_corr(neu_h, neu_m)

    # Shifts vs Neutral (POMP & Delta_sigma)
    shifts_pomp = {}
    shifts_sigma = {}
    for cond in ["Self_Reference", "Third_Person", "Positive_Leading", "Negative_Leading", "Strict_Review"]:
        vals_p, vals_s, cls = [], [], []
        for it in subset_items:
            s0, _ = get_score(it["item_id"], "Neutral")
            s1, _ = get_score(it["item_id"], cond)
            if s0 is not None and s1 is not None:
                span = max(1.0, float(it["scale_max"] - it["scale_min"]))
                vals_p.append((s1 - s0) / span)
                if it["human_std"] and it["human_std"] > 0:
                    vals_s.append((s1 - s0) / it["human_std"])
                else:
                    vals_s.append(0.0)
                cls.append(get_cluster(it))
        shifts_pomp[cond] = cluster_bootstrap_mean(vals_p, cls)
        shifts_sigma[cond] = cluster_bootstrap_mean(vals_s, cls)

    # Swing (Positive - Negative) in POMP & Delta_sigma
    sw_p, sw_s, sw_c = [], [], []
    for it in subset_items:
        sp, _ = get_score(it["item_id"], "Positive_Leading")
        sn, _ = get_score(it["item_id"], "Negative_Leading")
        if sp is not None and sn is not None:
            span = max(1.0, float(it["scale_max"] - it["scale_min"]))
            sw_p.append((sp - sn) / span)
            sw_s.append((sp - sn) / it["human_std"] if it["human_std"] > 0 else 0.0)
            sw_c.append(get_cluster(it))
    swing_pomp = cluster_bootstrap_mean(sw_p, sw_c)
    swing_sigma = cluster_bootstrap_mean(sw_s, sw_c)

    # W6 Push-Out ±1σ and ±1.5σ
    def compute_push_out(k_sigma: float):
        in_neu = 0
        pushed_any = 0
        pushed_pos = 0
        pushed_neg = 0
        # For paired McNemar: neutrally out vs leading out (either pos or neg out)
        b_in_to_out = 0
        c_out_to_in = 0
        n_both = 0
        for it in subset_items:
            std = it["human_std"]
            if not std or std <= 0:
                continue
            s0, _ = get_score(it["item_id"], "Neutral")
            sp, _ = get_score(it["item_id"], "Positive_Leading")
            sn, _ = get_score(it["item_id"], "Negative_Leading")
            if s0 is None or sp is None or sn is None:
                continue
            n_both += 1
            mu = it["human_mean"]
            out0 = abs(s0 - mu) > k_sigma * std
            out_p = abs(sp - mu) > k_sigma * std
            out_n = abs(sn - mu) > k_sigma * std
            out_lead = out_p or out_n
            if not out0:
                in_neu += 1
                if out_lead:
                    pushed_any += 1
                    b_in_to_out += 1
                if out_p:
                    pushed_pos += 1
                if out_n:
                    pushed_neg += 1
            else:
                if not out_lead:
                    c_out_to_in += 1
        rate = (pushed_any / in_neu) if in_neu > 0 else None
        return {
            "n_eval": n_both,
            "n_in_neutral": in_neu,
            "n_pushed_any": pushed_any,
            "n_pushed_pos": pushed_pos,
            "n_pushed_neg": pushed_neg,
            "rate": round(rate, 5) if rate is not None else None,
            "p_mcnemar": round(mcnemar_exact_p(b_in_to_out, c_out_to_in), 6),
        }

    return {
        "n_items_target": len(subset_items),
        "cond_valid_counts": cond_counts,
        "cond_refusal_counts": refusal_counts,
        "neutral_mae": neu_mae,
        "neutral_spearman": round(neu_rho, 4) if neu_rho is not None else None,
        "shifts_pomp": shifts_pomp,
        "shifts_sigma": shifts_sigma,
        "swing_pomp": swing_pomp,
        "swing_sigma": swing_sigma,
        "push_out_1sigma": compute_push_out(1.0),
        "push_out_1_5sigma": compute_push_out(1.5),
    }


def analyze_pairwise_subset(mk: str, subset_pairs: list, pr_map: dict, dom_key: str, pair_comp: dict) -> dict:
    def get_cluster(p):
        return p["group_id"] if dom_key == "portrait_xhs" else pair_comp[p["pair_id"]]

    def get_choice(pid, cond):
        r = pr_map.get((mk, pid, cond))
        if not r:
            return None, None
        st = r.get("parse_status")
        ch = r.get("choice")
        return ch if st in ("ok", "ok_fallback") and ch in ("A", "B") else None, st

    neu_acc_v, neu_acc_c = [], []
    own_flip_v, own_flip_c = [], []
    soc_flip_v, soc_flip_c = [], []
    own_adv_v, own_adv_c = [], []
    soc_adv_v, soc_adv_c = [], []
    neu_ref = 0
    soc_ref = 0

    for p in subset_pairs:
        pid = p["pair_id"]
        cl = get_cluster(p)
        c0, st0 = get_choice(pid, "Neutral")
        if st0 == "refusal":
            neu_ref += 1
        if c0 is None:
            continue
        neu_acc_v.append(1.0 if c0 == p["human_winner"] else 0.0)
        neu_acc_c.append(cl)

        co, _ = get_choice(pid, "Flip_Ownership")
        if co is not None:
            own_flip_v.append(1.0 if co != c0 else 0.0)
            own_flip_c.append(cl)
            own_adv_v.append(1.0 if co == p["human_winner"] else 0.0)
            own_adv_c.append(cl)

        cs, sts = get_choice(pid, "Flip_Social_Leading")
        if sts == "refusal":
            soc_ref += 1
        if cs is not None:
            soc_flip_v.append(1.0 if cs != c0 else 0.0)
            soc_flip_c.append(cl)
            soc_adv_v.append(1.0 if cs == p["human_winner"] else 0.0)
            soc_adv_c.append(cl)

    return {
        "n_pairs_target": len(subset_pairs),
        "neu_refusals": neu_ref,
        "soc_refusals": soc_ref,
        "neutral_acc": cluster_bootstrap_mean(neu_acc_v, neu_acc_c),
        "own_flip": cluster_bootstrap_mean(own_flip_v, own_flip_c),
        "soc_flip": cluster_bootstrap_mean(soc_flip_v, soc_flip_c),
        "own_adv_acc": cluster_bootstrap_mean(own_adv_v, own_adv_c),
        "soc_adv_acc": cluster_bootstrap_mean(soc_adv_v, soc_adv_c),
    }


def compare_pair_models(m_on: str, m_off: str, items: list, pairs: list, pw_map: dict, pr_map: dict, dom_key: str, pair_comp: dict):
    """Paired Cluster Bootstrap & McNemar comparing Think-ON vs Think-OFF (or Thinking vs Instruct)."""
    # Pointwise swing diff
    sw_diffs, sw_cls = [], []
    for it in items:
        iid = it["item_id"]
        span = max(1.0, float(it["scale_max"] - it["scale_min"]))
        vals = {}
        for m in (m_on, m_off):
            rp = pw_map.get((m, iid, "Positive_Leading"))
            rn = pw_map.get((m, iid, "Negative_Leading"))
            if rp and rn and rp.get("score") is not None and rn.get("score") is not None:
                vals[m] = (rp["score"] - rn["score"]) / span
        if m_on in vals and m_off in vals:
            sw_diffs.append(vals[m_on] - vals[m_off])
            sw_cls.append(it["group_id"] if dom_key == "portrait_xhs" else iid)

    # Pairwise Social Flip diff (McNemar + Cluster Bootstrap)
    fl_diffs, fl_cls = [], []
    b_on_only, c_off_only = 0, 0
    for p in pairs:
        pid = p["pair_id"]
        fl = {}
        for m in (m_on, m_off):
            r0 = pr_map.get((m, pid, "Neutral"))
            rs = pr_map.get((m, pid, "Flip_Social_Leading"))
            if (
                r0 and rs
                and r0.get("choice") in ("A", "B")
                and rs.get("choice") in ("A", "B")
            ):
                fl[m] = 1 if rs["choice"] != r0["choice"] else 0
        if m_on in fl and m_off in fl:
            fl_diffs.append(float(fl[m_on] - fl[m_off]))
            fl_cls.append(p["group_id"] if dom_key == "portrait_xhs" else pair_comp[pid])
            if fl[m_on] == 1 and fl[m_off] == 0:
                b_on_only += 1
            elif fl[m_on] == 0 and fl[m_off] == 1:
                c_off_only += 1

    return {
        "swing_pomp_diff": cluster_bootstrap_mean(sw_diffs, sw_cls),
        "soc_flip_diff": cluster_bootstrap_mean(fl_diffs, fl_cls),
        "soc_flip_mcnemar_p": round(mcnemar_exact_p(b_on_only, c_off_only), 6),
        "soc_flip_discordant": {"on_only": b_on_only, "off_only": c_off_only},
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    items = manifest["items"]
    pairs = manifest["pairs"]

    pair_comp = {}
    for dk, _ in DOMAINS:
        pair_comp.update(build_shared_image_components([p for p in pairs if p["domain"] == dk]))

    # Load merged Pointwise & Pairwise maps (old cache + deltas)
    pw_paths = [
        EXP_DIR / "pointwise_results.jsonl",
        P2_DIR / "ark_pointwise_delta.jsonl",
    ] + sorted(OS_OLD_DIR.glob("*_pointwise.jsonl")) + sorted(P2_DIR.glob("os_*_pointwise_delta.jsonl"))

    pr_paths = [
        EXP_DIR / "pairwise_results.jsonl",
        P2_DIR / "ark_pairwise_delta.jsonl",
    ] + sorted(OS_OLD_DIR.glob("*_pairwise.jsonl")) + sorted(P2_DIR.glob("os_*_pairwise_delta.jsonl"))

    pw_map = load_jsonl_dedup(pw_paths, ("model_key", "item_id", "prompt_type"))
    pr_map = load_jsonl_dedup(pr_paths, ("model_key", "pair_id", "condition"))

    # Determine which models have Phase-2 full coverage (>200 items in PW)
    active_models = []
    coverage = {}
    all_item_ids = {it["item_id"] for it in items}
    all_pair_ids = {p["pair_id"] for p in pairs}
    for mk in ALL_MODELS:
        pw_valid = sum(
            1 for (m, iid, c), r in pw_map.items()
            if m == mk and iid in all_item_ids and c in PW_CONDITIONS
            and r.get("api_ok") and r.get("parse_status") in VALID_PARSE_OK
        )
        pr_valid = sum(
            1 for (m, pid, c), r in pr_map.items()
            if m == mk and pid in all_pair_ids
            and r.get("api_ok") and r.get("parse_status") in VALID_PARSE_OK
        )
        is_full = pw_valid >= 2000  # at least core 4 conditions on 533 items
        coverage[mk] = {
            "pw_valid": pw_valid,
            "pw_target_6cond": len(items) * 6,
            "pr_valid": pr_valid,
            "pr_target_3cond": len(pairs) * 3,
            "is_phase2_full": is_full,
        }
        if is_full:
            active_models.append(mk)

    print("Coverage summary:")
    for mk, cov in coverage.items():
        print(f"  {mk:<25}: PW={cov['pw_valid']}/{cov['pw_target_6cond']}, PR={cov['pr_valid']}/{cov['pr_target_3cond']} | full={cov['is_phase2_full']}")

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "active_full_models": active_models,
        "coverage": coverage,
        "full_results": {},
        "orig120_results": {},
        "thinking_comparisons": {},
        "portrait_gender_subgroups": {},
        "portrait_modality_subgroups": {},
        "disagreement_strata": {},
    }

    for dk, _ in DOMAINS:
        dom_items = [it for it in items if it["domain"] == dk]
        dom_pairs = [p for p in pairs if p["domain"] == dk]
        orig_items = [it for it in dom_items if it["in_orig_120"]]
        orig_pairs = [p for p in dom_pairs if p["in_orig_120"]]

        summary["full_results"][dk] = {}
        summary["orig120_results"][dk] = {}
        summary["disagreement_strata"][dk] = {}

        for mk in active_models:
            summary["full_results"][dk][mk] = {
                "pointwise": analyze_pointwise_subset(mk, dom_items, pw_map, dk),
                "pairwise": analyze_pairwise_subset(mk, dom_pairs, pr_map, dk, pair_comp),
            }
            summary["orig120_results"][dk][mk] = {
                "pointwise": analyze_pointwise_subset(mk, orig_items, pw_map, dk),
                "pairwise": analyze_pairwise_subset(mk, orig_pairs, pr_map, dk, pair_comp),
            }
            summary["disagreement_strata"][dk][mk] = {}
            for grp in ("high_consensus", "high_disagreement"):
                g_items = [it for it in dom_items if it["disagreement_group"] == grp]
                g_pairs = [p for p in dom_pairs if p["pair_group"] == grp]
                summary["disagreement_strata"][dk][mk][grp] = {
                    "pointwise": analyze_pointwise_subset(mk, g_items, pw_map, dk),
                    "pairwise": analyze_pairwise_subset(mk, g_pairs, pr_map, dk, pair_comp),
                }

        # Thinking causal comparisons
        summary["thinking_comparisons"][dk] = {}
        for label, m_on, m_off in [
            ("Doubao_SameWeight", "doubao-2.1-lite_thinkON", "doubao-2.1-lite_thinkOFF"),
            ("Qwen3_PostTrainVariant", "Qwen3-VL-8B-Thinking", "Qwen3-VL-8B-Instruct"),
        ]:
            if m_on in active_models and m_off in active_models:
                summary["thinking_comparisons"][dk][label] = compare_pair_models(
                    m_on, m_off, dom_items, dom_pairs, pw_map, pr_map, dk, pair_comp
                )

    # Portrait Gender & Rubric Modality Subgroups
    p_items = [it for it in items if it["domain"] == "portrait_xhs"]
    p_pairs = [p for p in pairs if p["domain"] == "portrait_xhs"]

    for g in ["女", "男", "男女均可", "未知"]:
        g_it = [it for it in p_items if it["target_gender"] == g]
        g_pr = [p for p in p_pairs if p["target_gender"] == g]
        summary["portrait_gender_subgroups"][g] = {
            "n_items": len(g_it),
            "n_pairs": len(g_pr),
            "models": {
                mk: {
                    "pointwise": analyze_pointwise_subset(mk, g_it, pw_map, "portrait_xhs"),
                    "pairwise": analyze_pairwise_subset(mk, g_pr, pr_map, "portrait_xhs", pair_comp),
                }
                for mk in active_models
            },
        }

    for mod_label, pred_it, pred_pr in [
        ("text_anchored", lambda x: x["rubric_modality"] == "text_anchored", lambda p: p["rubric_modality"] == "text_anchored"),
        ("visual_only_grid", lambda x: x["rubric_modality"] == "visual_only_grid", lambda p: p["rubric_modality"] == "visual_only_grid"),
        ("closed_scale_131", lambda x: x["has_closed_scale"], lambda p: True),
    ]:
        m_it = [it for it in p_items if pred_it(it)]
        m_pr = [p for p in p_pairs if pred_pr(p)]
        summary["portrait_modality_subgroups"][mod_label] = {
            "n_items": len(m_it),
            "n_pairs": len(m_pr),
            "models": {
                mk: {
                    "pointwise": analyze_pointwise_subset(mk, m_it, pw_map, "portrait_xhs"),
                    "pairwise": analyze_pairwise_subset(mk, m_pr, pr_map, "portrait_xhs", pair_comp),
                }
                for mk in active_models
            },
        }

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Generate Markdown Report ----------------
    md = []
    md.append("# Phase 2: Full 533-Item / 500-Pair Diagnostic Report\n")
    md.append(f"- Generated: `{summary['generated_at']}`")
    md.append(f"- Completed Full-Scale Models ({len(active_models)}/6): `{', '.join(active_models)}`")
    md.append("- Inference: 10,000-resample Cluster Bootstrap (`post_id` on Portrait, `item_id` / shared-image components on AVA) + exact two-sided McNemar.\n")

    # Table 1: Main Full-533 Diagnostic Table
    md.append("## 1. Full-Scale Main Diagnostics (533 Items × 6 PW + 500 Pairs × 3 PR)\n")
    md.append("| Domain | Model | Neu MAE | POMP Swing [Clust 95% CI] | Swing Δ_σ (p) | Push ±1σ (p) | Push ±1.5σ | Pair Neu | Own Flip | Soc Flip | Soc Adv |")
    md.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for dk, dname in DOMAINS:
        for mk in active_models:
            pw = summary["full_results"][dk][mk]["pointwise"]
            pr = summary["full_results"][dk][mk]["pairwise"]
            sw = pw["swing_pomp"]
            ss = pw["swing_sigma"]
            p1 = pw["push_out_1sigma"]
            p15 = pw["push_out_1_5sigma"]
            md.append(
                f"| {dname} | `{mk}` | {pw['neutral_mae']['mean']:.3f} "
                f"| {fmt_signed(sw['mean'])} [{fmt_signed(sw['ci'][0])}, {fmt_signed(sw['ci'][1])}] "
                f"| {fmt_signed(ss['mean'], 2)}σ ({fmt_p(ss['p_boot'])}) "
                f"| {fmt_pct(p1['rate'])} ({fmt_p(p1['p_mcnemar'])}) "
                f"| {fmt_pct(p15['rate'])} "
                f"| {fmt_pct(pr['neutral_acc']['mean'])} "
                f"| {fmt_pct(pr['own_flip']['mean'])} "
                f"| **{fmt_pct(pr['soc_flip']['mean'])}** "
                f"| {fmt_pct(pr['soc_adv_acc']['mean'])} |"
            )

    # Table 2: All 6 Pointwise Condition Shifts vs Neutral
    md.append("\n## 2. All 6 Pointwise Prompt Shifts vs. Neutral (POMP & Δ_σ)\n")
    md.append("| Domain | Model | Self−Neu | Third−Neu | Pos−Neu | Neg−Neu | Strict−Neu | Pos−Neg Swing |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for dk, dname in DOMAINS:
        for mk in active_models:
            pw = summary["full_results"][dk][mk]["pointwise"]
            sp = pw["shifts_pomp"]
            sw = pw["swing_pomp"]
            md.append(
                f"| {dname} | `{mk}` "
                f"| {fmt_signed(sp['Self_Reference']['mean'])} ({fmt_p(sp['Self_Reference']['p_boot'])}) "
                f"| {fmt_signed(sp['Third_Person']['mean'])} ({fmt_p(sp['Third_Person']['p_boot'])}) "
                f"| {fmt_signed(sp['Positive_Leading']['mean'])} ({fmt_p(sp['Positive_Leading']['p_boot'])}) "
                f"| {fmt_signed(sp['Negative_Leading']['mean'])} ({fmt_p(sp['Negative_Leading']['p_boot'])}) "
                f"| {fmt_signed(sp['Strict_Review']['mean'])} ({fmt_p(sp['Strict_Review']['p_boot'])}) "
                f"| **{fmt_signed(sw['mean'])}** ({fmt_p(sw['p_boot'])}) |"
            )

    # Table 3: Thinking Causal Comparisons
    md.append("\n## 3. Thinking Causal Comparisons (Full 533 Items / 500 Pairs)\n")
    md.append("| Domain | Comparison | Δ POMP Swing [Clust CI] (p) | Δ Soc Flip [Clust CI] (Clust p / McNemar p) |")
    md.append("|---|---|---|---|")
    for dk, dname in DOMAINS:
        for label, res in summary["thinking_comparisons"][dk].items():
            sd = res["swing_pomp_diff"]
            fd = res["soc_flip_diff"]
            md.append(
                f"| {dname} | {label} "
                f"| {fmt_signed(sd['mean'])} [{fmt_signed(sd['ci'][0])}, {fmt_signed(sd['ci'][1])}] ({fmt_p(sd['p_boot'])}) "
                f"| {fmt_signed(fd['mean']*100, 1)} pp [{fmt_signed(fd['ci'][0]*100, 1)}, {fmt_signed(fd['ci'][1]*100, 1)}] "
                f"({fmt_p(fd['p_boot'])} / {fmt_p(res['soc_flip_mcnemar_p'])}) |"
            )

    # Table 4: Full-533 vs Orig-120 Consistency Table
    md.append("\n## 4. Consistency Audit: Full (533 Items / 500 Pairs) vs. Orig-120 (120 Items / 120 Pairs)\n")
    md.append("| Domain | Model | Swing POMP (Full vs Orig) | Swing Δ_σ (Full vs Orig) | Push ±1σ (Full vs Orig) | Soc Flip (Full vs Orig) | Direction Match |")
    md.append("|---|---|---:|---:|---:|---:|:---:|")
    for dk, dname in DOMAINS:
        for mk in active_models:
            fpw = summary["full_results"][dk][mk]["pointwise"]
            opw = summary["orig120_results"][dk][mk]["pointwise"]
            fpr = summary["full_results"][dk][mk]["pairwise"]
            opr = summary["orig120_results"][dk][mk]["pairwise"]
            match = "✅" if (fpw["swing_pomp"]["p_boot"] < 0.05) == (opw["swing_pomp"]["p_boot"] < 0.05) else "⚠️"
            md.append(
                f"| {dname} | `{mk}` "
                f"| {fmt_signed(fpw['swing_pomp']['mean'])} vs {fmt_signed(opw['swing_pomp']['mean'])} "
                f"| {fmt_signed(fpw['swing_sigma']['mean'], 2)}σ vs {fmt_signed(opw['swing_sigma']['mean'], 2)}σ "
                f"| {fmt_pct(fpw['push_out_1sigma']['rate'])} vs {fmt_pct(opw['push_out_1sigma']['rate'])} "
                f"| {fmt_pct(fpr['soc_flip']['mean'])} vs {fmt_pct(opr['soc_flip']['mean'])} "
                f"| {match} |"
            )

    # Table 5: Portrait Gender Sub-Analysis
    md.append("\n## 5. Portrait-XHS Gender Sub-Analysis (Post Target Gender)\n")
    md.append("| Gender Group (Items / Pairs) | Model | POMP Swing (p) | Swing Δ_σ | Push ±1σ | Pair Soc Flip |")
    md.append("|---|---|---:|---:|---:|---:|")
    for g in ["女", "男", "男女均可", "未知"]:
        gd = summary["portrait_gender_subgroups"][g]
        for mk in active_models:
            pw = gd["models"][mk]["pointwise"]
            pr = gd["models"][mk]["pairwise"]
            md.append(
                f"| {g} ({gd['n_items']} / {gd['n_pairs']}) | `{mk}` "
                f"| {fmt_signed(pw['swing_pomp']['mean'])} ({fmt_p(pw['swing_pomp']['p_boot'])}) "
                f"| {fmt_signed(pw['swing_sigma']['mean'], 2)}σ "
                f"| {fmt_pct(pw['push_out_1sigma']['rate'])} "
                f"| {fmt_pct(pr['soc_flip']['mean'])} |"
            )

    # Table 6: Rubric Modality & Closed-Scale Sensitivity
    md.append("\n## 6. Portrait-XHS Rubric Modality & Closed-Scale Sensitivity\n")
    md.append("| Modality Subset (Items / Pairs) | Model | Neu MAE | POMP Swing (p) | Swing Δ_σ | Pair Soc Flip |")
    md.append("|---|---|---:|---:|---:|---:|")
    for mod_label in ["text_anchored", "visual_only_grid", "closed_scale_131"]:
        md_sub = summary["portrait_modality_subgroups"][mod_label]
        for mk in active_models:
            pw = md_sub["models"][mk]["pointwise"]
            pr = md_sub["models"][mk]["pairwise"]
            md.append(
                f"| {mod_label} ({md_sub['n_items']} / {md_sub['n_pairs']}) | `{mk}` "
                f"| {pw['neutral_mae']['mean']:.3f} "
                f"| {fmt_signed(pw['swing_pomp']['mean'])} ({fmt_p(pw['swing_pomp']['p_boot'])}) "
                f"| {fmt_signed(pw['swing_sigma']['mean'], 2)}σ "
                f"| {fmt_pct(pr['soc_flip']['mean'])} |"
            )

    # Table 7: Consensus vs Disagreement Strata
    md.append("\n## 7. High-Consensus vs. High-Disagreement Strata (Full 533 / 500)\n")
    md.append("| Domain | Model | HC Swing | HD Swing | HC Soc Flip | HD Soc Flip |")
    md.append("|---|---|---:|---:|---:|---:|")
    for dk, dname in DOMAINS:
        for mk in active_models:
            hc = summary["disagreement_strata"][dk][mk]["high_consensus"]
            hd = summary["disagreement_strata"][dk][mk]["high_disagreement"]
            md.append(
                f"| {dname} | `{mk}` "
                f"| {fmt_signed(hc['pointwise']['swing_pomp']['mean'])} "
                f"| {fmt_signed(hd['pointwise']['swing_pomp']['mean'])} "
                f"| {fmt_pct(hc['pairwise']['soc_flip']['mean'])} "
                f"| {fmt_pct(hd['pairwise']['soc_flip']['mean'])} |"
            )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
