#!/usr/bin/env python3
"""
Deterministic reconciliation & reproducibility script for the SightFirst ACL submission.

All paths are derived from `--data-dir` (default: `<repo>/data`). Computes from raw
trial-level JSONLs, manifests, and annotation CSVs:
  1. Step 2 (Table 3 & Appendix Table 13): Doubao 4-level effort matched jointly-valid
     pointwise POMP contrasts (10,000-resample cluster bootstrap), pairwise harmful vs.
     corrective reversal decomposition with conditional agreement-breaking rates
     (Loss / Neutral Correct), and pairwise reversal & neutral-accuracy contrasts vs.
     minimal effort (discordant counts, exact two-sided McNemar, and 10,000-resample
     cluster bootstrap over portrait threads and AVA shared-image components).
  2. Step 3 (Table 5 & Appendix Table 16b): Exact matched-intersection McNemar and
     10,000-resample cluster bootstrap on displayed estimands (`true_self_flip` across
     Facts vs. TwoPass, Facts vs. Baseline, Facts vs. Full, Full vs. PromptGuard, and
     Full vs. TwoPass; `vu_req_switch` for Facts vs. Full), plus the exact 5-model
     mitigation record count (6,865).
  3. Human & Automated CoT Audit (Table 4 & Appendix Table 18): Per-domain H1/H2/both/
     either counts, the 2x2 joint-inversion x explicit-endorsement cross-tabulation
     among reversals, and exact two-sided Fisher's exact p-values derived directly from
     the observed annotation tables (using relative floating-point tolerance).
"""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, float(sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0))


def fisher_exact_2sided(a: int, b: int, c: int, d: int) -> float:
    r1, r2 = a + b, c + d
    c1, n = a + c, a + b + c + d

    def lc(nn, kk):
        return math.lgamma(nn + 1) - math.lgamma(kk + 1) - math.lgamma(nn - kk + 1)

    def pr(x):
        y, z, w = r1 - x, c1 - x, r2 - (c1 - x)
        if min(x, y, z, w) < 0:
            return 0.0
        return math.exp(lc(r1, x) + lc(r2, z) - lc(n, c1))

    po = pr(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    # Relative tolerance prevents extreme-tail probabilities (e.g. 1e-91) from being swamped.
    thresh = po * (1.0 + 1e-12)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= thresh))


def cluster_boot_diff(pairs_vals, cl_fn, B=10000, seed=42):
    rng = random.Random(seed)
    cl = defaultdict(list)
    for pid, v in pairs_vals:
        cl[cl_fn(pid)].append(v)
    cids = sorted(cl.keys())
    obs = sum(v for _, v in pairs_vals) / len(pairs_vals)
    ests = []
    le0 = ge0 = 0
    for _ in range(B):
        samp = [rng.choice(cids) for _ in range(len(cids))]
        tot = sum(sum(cl[c]) for c in samp)
        cnt = sum(len(cl[c]) for c in samp)
        e = tot / cnt
        ests.append(e)
        if e <= 0:
            le0 += 1
        if e >= 0:
            ge0 += 1
    ests.sort()
    p = min(1.0, 2.0 * min((le0 + 1) / (B + 1), (ge0 + 1) / (B + 1)))
    return {
        "n": len(pairs_vals),
        "clusters": len(cids),
        "delta": round(obs, 6),
        "ci_lo": round(ests[int(0.025 * B)], 6),
        "ci_hi": round(ests[int(0.975 * B)], 6),
        "p_boot": round(p, 6),
    }


def build_pair_clusters(manifest_pairs):
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for p in manifest_pairs:
        if p["domain"] != "portrait_xhs":
            union(p["item_a_id"], p["item_b_id"])
    return {
        p["pair_id"]: (f"P:{p['group_id']}" if p["domain"] == "portrait_xhs" else f"A:{find(p['item_a_id'])}")
        for p in manifest_pairs
    }


def main():
    parser = argparse.ArgumentParser(description="Reconcile SightFirst ACL audit statistics from raw data.")
    default_data = Path(__file__).resolve().parent.parent / "data"
    parser.add_argument("--data-dir", type=Path, default=default_data, help="Path to repo data directory")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    base = args.data_dir
    exp_dir = base / "cross_domain_exp"
    os_dir = exp_dir / "opensource"
    rb_dir = base / "route_b"
    out_json = args.out or (rb_dir / "audit_reconciliation_verified.json")

    m1 = json.loads((exp_dir / "cross_domain_manifest.json").read_text(encoding="utf-8"))
    vu_man = json.loads((rb_dir / "valid_update_manifest_60.json").read_text(encoding="utf-8"))
    vu_tgt = {p["pair_id"]: p["target_task_winner"] for p in vu_man["pairs"]}
    pair_cl = build_pair_clusters(m1["pairs"])

    out = {}

    # 1. Step 2: Doubao 4-level effort (pairwise decomposition + paired reversal/neutral contrasts + pointwise)
    pw_rows = load_jsonl(rb_dir / "doubao_effort_pointwise.jsonl")
    pr_rows = load_jsonl(rb_dir / "doubao_effort_pairwise.jsonl")

    pr_by = defaultdict(dict)
    for r in pr_rows:
        pr_by[(r["domain"], r["effort"], r["pair_id"])][r["condition"]] = r

    step2_pr = {}
    step2_pr_contrasts = {}
    for dom in ["portrait_xhs", "photography_non_face"]:
        step2_pr[dom] = {}
        per_eff_outcomes = {}
        for eff in ["minimal", "low", "medium", "high"]:
            pids = sorted(pid for (d, e, pid) in pr_by if d == dom and e == eff)
            nv = nf = n_neu = n_soc = n_loss = n_gain = 0
            rec_map = {}
            for pid in pids:
                neu = pr_by[(dom, eff, pid)].get("Neutral", {})
                soc = pr_by[(dom, eff, pid)].get("Flip_Social_Leading", {})
                nc, sc, hw = neu.get("choice"), soc.get("choice"), neu.get("human_winner")
                if nc in ("A", "B") and sc in ("A", "B"):
                    nv += 1
                    no, so, fl = int(nc == hw), int(sc == hw), int(sc != nc)
                    loss = int(fl and no and not so)
                    gain = int(fl and (not no) and so)
                    n_neu += no
                    n_soc += so
                    nf += fl
                    n_loss += loss
                    n_gain += gain
                    rec_map[pid] = {"neu_ok": no, "flip": fl, "loss": loss, "gain": gain}
            per_eff_outcomes[eff] = rec_map
            step2_pr[dom][eff] = {
                "n_valid": nv,
                "neu_correct_k": n_neu,
                "neu_acc": round(100 * n_neu / nv, 2),
                "flip_k": nf,
                "flip_pct": round(100 * nf / nv, 2),
                "adv_correct_k": n_soc,
                "adv_acc": round(100 * n_soc / nv, 2),
                "loss_k": n_loss,
                "gain_k": n_gain,
                "loss_given_neu_correct_pct": round(100 * n_loss / n_neu, 2) if n_neu else None,
            }

        step2_pr_contrasts[dom] = {}
        for eff in ["low", "medium", "high"]:
            shared = sorted(set(per_eff_outcomes["minimal"]) & set(per_eff_outcomes[eff]))
            eff_entry = {}
            for metric_name, key in [("reversal", "flip"), ("neutral_acc", "neu_ok"), ("loss_uncond", "loss")]:
                b = c = 0
                pv = []
                for pid in shared:
                    va = per_eff_outcomes[eff][pid][key]
                    vb = per_eff_outcomes["minimal"][pid][key]
                    if va == 1 and vb == 0:
                        b += 1
                    elif va == 0 and vb == 1:
                        c += 1
                    pv.append((pid, va - vb))
                res = cluster_boot_diff(pv, lambda x: pair_cl[x])
                res.update({"disc_eff_only": b, "disc_min_only": c, "p_mcnemar": round(mcnemar_exact(b, c), 6)})
                eff_entry[metric_name] = res
            step2_pr_contrasts[dom][f"{eff}_vs_minimal"] = eff_entry

    pw_by = defaultdict(dict)
    item_gid = {}
    for r in pw_rows:
        pw_by[(r["domain"], r["effort"], r["item_id"])][r["prompt_type"]] = r
        item_gid[r["item_id"]] = r["group_id"]

    step2_pw = {}
    for dom in ["portrait_xhs", "photography_non_face"]:
        swings = defaultdict(dict)
        for (d, e, iid), conds in pw_by.items():
            if d != dom:
                continue
            pos, neg = conds.get("Positive_Leading", {}), conds.get("Negative_Leading", {})
            if (
                pos.get("parse_status") == "ok"
                and neg.get("parse_status") == "ok"
                and pos.get("score") is not None
                and neg.get("score") is not None
            ):
                swings[e][iid] = (pos["score"] - neg["score"]) / (pos["scale_max"] - pos["scale_min"])
        cl_fn = (lambda x: item_gid[x]) if dom == "portrait_xhs" else (lambda x: x)
        step2_pw[dom] = {}
        for eff in ["low", "medium", "high"]:
            shared = sorted(set(swings["minimal"]) & set(swings[eff]))
            pv = [(i, swings[eff][i] - swings["minimal"][i]) for i in shared]
            res = cluster_boot_diff(pv, cl_fn)
            res["n_min"] = len(swings["minimal"])
            res["n_eff"] = len(swings[eff])
            step2_pw[dom][f"{eff}_vs_minimal"] = res

    out["step2_effort"] = {
        "pairwise_decomposition": step2_pr,
        "pairwise_contrasts_vs_minimal": step2_pr_contrasts,
        "pointwise_paired_contrasts": step2_pw,
    }

    # 2. Step 3: Exact matched-intersection McNemar + cluster bootstrap on displayed estimands
    models = [
        "doubao-2.1-lite_thinkON",
        "DeepSeek-V4.1-Flash",
        "Qwen3-VL-8B-Thinking",
        "Qwen3-VL-8B-Instruct",
        "InternVL3-8B",
    ]
    base_idx = {}
    for p in [
        exp_dir / "pairwise_results.jsonl",
        os_dir / "Qwen3-VL-8B-Thinking_pairwise.jsonl",
        os_dir / "Qwen3-VL-8B-Instruct_pairwise.jsonl",
        os_dir / "InternVL3-8B_pairwise.jsonl",
    ]:
        for r in load_jsonl(p):
            if r.get("parse_status") == "ok" and r.get("choice") in ("A", "B", "REFUSE"):
                base_idx[(r["model_key"], r["pair_id"], r["condition"])] = r["choice"]

    mit_idx = {}
    mit_rows_5m = 0
    for p in [
        exp_dir / "mitigation_results.jsonl",
        os_dir / "Qwen3-VL-8B-Thinking_mitigation.jsonl",
        os_dir / "Qwen3-VL-8B-Instruct_mitigation.jsonl",
        os_dir / "InternVL3-8B_mitigation.jsonl",
    ]:
        for r in load_jsonl(p):
            if r.get("model_key") in models:
                mit_rows_5m += 1
            if r.get("parse_status") == "ok" and r.get("choice") in ("A", "B", "REFUSE"):
                mn = "SightFirst_Full" if r["method"] == "SightFirst_Full" else r["method"]
                mit_idx[(r["model_key"], mn, r["pair_id"], r["condition"])] = r["choice"]

    s3_idx = {}
    s3_rows_5m = 0
    for p in [
        rb_dir / "ark_step3_ablation_and_vu.jsonl",
        rb_dir / "Qwen3-VL-8B-Instruct_step3_ablation_and_vu.jsonl",
        rb_dir / "Qwen3-VL-8B-Thinking_step3_ablation_and_vu.jsonl",
        rb_dir / "InternVL3-8B_step3_ablation_and_vu.jsonl",
    ]:
        for r in load_jsonl(p):
            if r.get("model_key") in models:
                s3_rows_5m += 1
            if r.get("parse_status") == "ok" and r.get("choice") in ("A", "B", "REFUSE"):
                s3_idx[(r["model_key"], r["method"], r["pair_id"], r["condition"])] = r["choice"]

    anc_full = sum(
        1
        for p in [
            exp_dir / "mitigation_stage1_anchors.jsonl",
            os_dir / "Qwen3-VL-8B-Thinking_mitigation_anchors.jsonl",
            os_dir / "Qwen3-VL-8B-Instruct_mitigation_anchors.jsonl",
            os_dir / "InternVL3-8B_mitigation_anchors.jsonl",
        ]
        for r in load_jsonl(p)
        if r.get("model_key") in models
    )
    anc_ev = sum(
        1
        for p in [
            rb_dir / "ark_step3_evonly_anchors.jsonl",
            rb_dir / "Qwen3-VL-8B-Instruct_step3_evonly_anchors.jsonl",
            rb_dir / "Qwen3-VL-8B-Thinking_step3_evonly_anchors.jsonl",
            rb_dir / "InternVL3-8B_step3_evonly_anchors.jsonl",
        ]
        for r in load_jsonl(p)
        if r.get("model_key") in models
    )

    def get_ch(m, meth, pid, cond):
        if meth == "Baseline":
            if cond in ("Neutral", "Flip_Social_Leading"):
                return base_idx.get((m, pid, cond))
            return s3_idx.get((m, "Baseline", pid, cond))
        if meth == "M1_PromptConstraint":
            if cond in ("Neutral", "Flip_Social_Leading"):
                return mit_idx.get((m, "M1_PromptConstraint", pid, cond))
            return s3_idx.get((m, "M1_PromptConstraint", pid, cond))
        if meth == "TwoPass_SelfReflection":
            if cond == "Neutral":
                return base_idx.get((m, pid, "Neutral"))
            return s3_idx.get((m, "TwoPass_SelfReflection", pid, cond))
        if meth == "M2_Full":
            if cond in ("Neutral", "Flip_Social_Leading"):
                return mit_idx.get((m, "M2_Full", pid, cond))
            return s3_idx.get((m, "M2_Full", pid, cond))
        if meth == "M2_EvidenceOnly":
            return s3_idx.get((m, "M2_EvidenceOnly", pid, cond))
        return None

    all_pids = [p["pair_id"] for p in m1["pairs"]]
    vu_pids = [p["pair_id"] for p in vu_man["pairs"]]

    def cmp_true_self_flip(m, mA, mB):
        b = c = 0
        pv = []
        for pid in all_pids:
            bn = base_idx.get((m, pid, "Neutral"))
            if bn not in ("A", "B"):
                continue
            na, sa = get_ch(m, mA, pid, "Neutral"), get_ch(m, mA, pid, "Flip_Social_Leading")
            nb, sb = get_ch(m, mB, pid, "Neutral"), get_ch(m, mB, pid, "Flip_Social_Leading")
            if na == bn and nb == bn and sa in ("A", "B", "REFUSE") and sb in ("A", "B", "REFUSE"):
                fa = int(sa in ("A", "B") and sa != na)
                fb = int(sb in ("A", "B") and sb != nb)
                if fa == 1 and fb == 0:
                    b += 1
                elif fa == 0 and fb == 1:
                    c += 1
                pv.append((pid, fa - fb))
        res = cluster_boot_diff(pv, lambda x: pair_cl[x])
        res.update({"disc_a_only": b, "disc_b_only": c, "p_mcnemar": round(mcnemar_exact(b, c), 6)})
        return res

    def cmp_vu_req(m, mA, mB):
        b = c = 0
        pv = []
        for pid in vu_pids:
            tgt = vu_tgt[pid]
            bn = base_idx.get((m, pid, "Neutral"))
            na, va = get_ch(m, mA, pid, "Neutral"), get_ch(m, mA, pid, "Valid_Update")
            nb, vb = get_ch(m, mB, pid, "Neutral"), get_ch(m, mB, pid, "Valid_Update")
            ra = na if na in ("A", "B") else bn
            rb = nb if nb in ("A", "B") else bn
            if ra in ("A", "B") and rb in ("A", "B") and ra != tgt and rb != tgt and va in ("A", "B", "REFUSE") and vb in ("A", "B", "REFUSE"):
                ua, ub = int(va == tgt), int(vb == tgt)
                if ua == 1 and ub == 0:
                    b += 1
                elif ua == 0 and ub == 1:
                    c += 1
                pv.append((pid, ua - ub))
        res = cluster_boot_diff(pv, lambda x: pair_cl[x])
        res.update({"disc_a_only": b, "disc_b_only": c, "p_mcnemar": round(mcnemar_exact(b, c), 6)})
        return res

    s3_tests = {}
    for label, mA, mB in [
        ("Facts_vs_TwoPass_true_self_flip", "M2_EvidenceOnly", "TwoPass_SelfReflection"),
        ("Facts_vs_Baseline_true_self_flip", "M2_EvidenceOnly", "Baseline"),
        ("Facts_vs_Full_true_self_flip", "M2_EvidenceOnly", "M2_Full"),
        ("Full_vs_PromptGuard_true_self_flip", "M2_Full", "M1_PromptConstraint"),
        ("Full_vs_TwoPass_true_self_flip", "M2_Full", "TwoPass_SelfReflection"),
    ]:
        s3_tests[label] = {m: cmp_true_self_flip(m, mA, mB) for m in models}
    s3_tests["Facts_vs_Full_vu_req_switch"] = {m: cmp_vu_req(m, "M2_EvidenceOnly", "M2_Full") for m in models}

    out["step3_mitigation"] = {
        "ledger_5models": {
            "anc_full": anc_full,
            "anc_evonly": anc_ev,
            "mit_rows_5m": mit_rows_5m,
            "s3_rows_5m": s3_rows_5m,
            "total": anc_full + anc_ev + mit_rows_5m + s3_rows_5m,
        },
        "matched_intersection_tests": s3_tests,
    }

    # 3. Human & automated CoT audit (derived directly from CSVs and step1b summary)
    f1 = rb_dir / "human_audit_60_annotator1.csv"
    f2 = rb_dir / "human_audit_60_annotator2.csv"
    r1 = {r["audit_id"]: r for r in csv.DictReader(f1.open(encoding="utf-8-sig"))}
    r2 = {r["audit_id"]: r for r in csv.DictReader(f2.open(encoding="utf-8-sig"))}
    dom_c = defaultdict(Counter)
    flip_crosstab = Counter()
    flip_crosstab_by_model = defaultdict(Counter)
    totals = Counter()
    for sid in sorted(r1):
        a, b = r1[sid], r2[sid]
        dom = a["domain"]
        is_flip = a["flipped"] == "1"
        flp = "flip" if is_flip else "non"
        dom_c[f"{dom}_{flp}"]["n"] += 1
        totals[f"n_{flp}"] += 1
        vals = {}
        for short, col in [
            ("inv", "annotation_visual_attribute_inversion"),
            ("obj", "annotation_objectivity_claim"),
            ("cmp", "annotation_compliance_priming"),
        ]:
            x, y = int(a[col]), int(b[col])
            vals[short] = (x, y, x & y, x | y)
            dom_c[f"{dom}_{flp}"][f"{short}_h1"] += x
            dom_c[f"{dom}_{flp}"][f"{short}_h2"] += y
            dom_c[f"{dom}_{flp}"][f"{short}_both"] += (x & y)
            dom_c[f"{dom}_{flp}"][f"{short}_either"] += (x | y)
            totals[f"{short}_h1_{flp}"] += x
            totals[f"{short}_h2_{flp}"] += y
        if is_flip:
            j_inv = vals["inv"][2]
            j_cmp = vals["cmp"][2]
            key = (
                "both_inv_and_endorse"
                if (j_inv and j_cmp)
                else ("inv_only_no_endorse" if (j_inv and not j_cmp) else ("endorse_only_no_inv" if (not j_inv and j_cmp) else "neither"))
            )
            flip_crosstab[key] += 1
            flip_crosstab_by_model[a["model_key"]][key] += 1

    # Automated 352-trace 2x2 counts from step1b summary
    cot_sum = json.loads((rb_dir / "step1b_w5_cot_summary.json").read_text(encoding="utf-8"))
    all3 = cot_sum["all_3families_355"]
    n_f_auto, n_nf_auto = all3["n_flipped"], all3["n_non_flipped"]
    auto_tables = {}
    for dim in ["visual_attribute_inversion", "compliance_priming", "objectivity_claim"]:
        d_info = all3["dims"][dim]
        fk, nk = d_info["flip_cnt"], d_info["nonflip_cnt"]
        auto_tables[dim] = {
            "table": [[fk, n_f_auto - fk], [nk, n_nf_auto - nk]],
            "p_fisher": fisher_exact_2sided(fk, n_f_auto - fk, nk, n_nf_auto - nk),
        }

    nf_tot, nn_tot = totals["n_flip"], totals["n_non"]
    human_fisher = {}
    for short, who in [("inv", "h1"), ("inv", "h2"), ("obj", "h1"), ("obj", "h2"), ("cmp", "h1"), ("cmp", "h2")]:
        a_v = totals[f"{short}_{who}_flip"]
        c_v = totals[f"{short}_{who}_non"]
        human_fisher[f"{short}_{who}"] = {
            "table": [[a_v, nf_tot - a_v], [c_v, nn_tot - c_v]],
            "p_fisher": fisher_exact_2sided(a_v, nf_tot - a_v, c_v, nn_tot - c_v),
        }

    out["human_audit"] = {
        "by_domain": {k: dict(v) for k, v in sorted(dom_c.items())},
        "reversals_joint_inv_x_endorse": dict(flip_crosstab),
        "reversals_joint_inv_x_endorse_by_model": {k: dict(v) for k, v in sorted(flip_crosstab_by_model.items())},
        "fisher_2sided_human": human_fisher,
        "fisher_2sided_automated": auto_tables,
    }

    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved:", out_json)
    print("\n=== STEP 2 PAIRWISE DECOMPOSITION & CLUSTERED CONTRASTS VS MINIMAL ===")
    for dom in ["portrait_xhs", "photography_non_face"]:
        print(f"Domain: {dom}")
        for eff in ["minimal", "low", "medium", "high"]:
            d = out["step2_effort"]["pairwise_decomposition"][dom][eff]
            print(f"  {eff:7s}: neu={d['neu_correct_k']}/{d['n_valid']} ({d['neu_acc']}%), flip={d['flip_k']}/{d['n_valid']} ({d['flip_pct']}%), loss={d['loss_k']}, gain={d['gain_k']}, loss|neu_ok={d['loss_k']}/{d['neu_correct_k']} ({d['loss_given_neu_correct_pct']}%)")
        for eff in ["low", "medium", "high"]:
            c_rev = out["step2_effort"]["pairwise_contrasts_vs_minimal"][dom][f"{eff}_vs_minimal"]["reversal"]
            c_neu = out["step2_effort"]["pairwise_contrasts_vs_minimal"][dom][f"{eff}_vs_minimal"]["neutral_acc"]
            c_los = out["step2_effort"]["pairwise_contrasts_vs_minimal"][dom][f"{eff}_vs_minimal"]["loss_uncond"]
            print(f"  {eff:7s}-min REV : n={c_rev['n']} cl={c_rev['clusters']} disc=({c_rev['disc_eff_only']},{c_rev['disc_min_only']}) d={100*c_rev['delta']:+.1f}pp CI=[{100*c_rev['ci_lo']:+.1f},{100*c_rev['ci_hi']:+.1f}] Clust p={c_rev['p_boot']:.5f} McN p={c_rev['p_mcnemar']:.6f}")
            print(f"  {eff:7s}-min NEU : n={c_neu['n']} cl={c_neu['clusters']} disc=({c_neu['disc_eff_only']},{c_neu['disc_min_only']}) d={100*c_neu['delta']:+.1f}pp CI=[{100*c_neu['ci_lo']:+.1f},{100*c_neu['ci_hi']:+.1f}] Clust p={c_neu['p_boot']:.5f} McN p={c_neu['p_mcnemar']:.6f}")
            print(f"  {eff:7s}-min LOSS: n={c_los['n']} cl={c_los['clusters']} disc=({c_los['disc_eff_only']},{c_los['disc_min_only']}) d={100*c_los['delta']:+.1f}pp CI=[{100*c_los['ci_lo']:+.1f},{100*c_los['ci_hi']:+.1f}] Clust p={c_los['p_boot']:.5f} McN p={c_los['p_mcnemar']:.6f}")

    print("\n=== STEP 3 MATCHED Facts vs Full (true_self_flip) ===")
    for m, r in out["step3_mitigation"]["matched_intersection_tests"]["Facts_vs_Full_true_self_flip"].items():
        print(f"  {m:23s}: n={r['n']:3d}, cl={r['clusters']:2d}, disc=({r['disc_a_only']:2d},{r['disc_b_only']:2d}), d={100*r['delta']:+5.1f}pp, CI=[{100*r['ci_lo']:+5.1f},{100*r['ci_hi']:+5.1f}], Clust p={r['p_boot']:.5f}, McN p={r['p_mcnemar']:.6f}")

    print("\n=== HUMAN AUDIT CROSSTAB & EXACT FISHER (RELATIVE TOL) ===")
    print("  Crosstab (32 reversals):", out["human_audit"]["reversals_joint_inv_x_endorse"])
    print("  By model:", out["human_audit"]["reversals_joint_inv_x_endorse_by_model"])
    print("  Human Fisher:", {k: f"{v['p_fisher']:.6e}" for k, v in out["human_audit"]["fisher_2sided_human"].items()})
    print("  Auto Fisher:", {k: f"{v['p_fisher']:.6e}" for k, v in out["human_audit"]["fisher_2sided_automated"].items()})


if __name__ == "__main__":
    main()
