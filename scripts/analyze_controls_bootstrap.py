#!/usr/bin/env python3
"""
Deterministic Statistical Analysis for Main-Track Control Experiments 1 & 2:
- 10,000-resample cluster bootstrap (portrait thread clusters; AVA shared-image connected components)
- Exact two-sided McNemar sensitivity checks
- Outputs:
  * data/main_track_controls/mt_controls_summary.json
  * data/main_track_controls/mt_controls_report.md
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

EXP_DIR = Path("./data/cross_domain_exp")
MT_DIR = Path("./data/main_track_controls")
MANIFEST_PATH = EXP_DIR / "cross_domain_manifest.json"
VU_PATH = Path("./data/route_b/valid_update_manifest_60.json")


def exact_mcnemar(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def build_pair_clusters(pairs: list) -> dict:
    """Portrait pairs cluster by group_id (thread); AVA pairs cluster by connected components of shared images."""
    pair_to_cluster = {}
    ava_adj = defaultdict(set)
    ava_pairs = []
    for p in pairs:
        if p["domain"] == "portrait_xhs":
            pair_to_cluster[p["pair_id"]] = f"port::{p['group_id']}"
        else:
            ava_pairs.append(p)
            ia = p.get("item_a_id") or p["image_a_path"]
            ib = p.get("item_b_id") or p["image_b_path"]
            ava_adj[ia].add(ib)
            ava_adj[ib].add(ia)

    visited = set()
    img_to_comp = {}
    comp_id = 0
    for node in sorted(ava_adj.keys()):
        if node in visited:
            continue
        comp_id += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            img_to_comp[cur] = f"ava_comp_{comp_id}"
            for nxt in ava_adj[cur]:
                if nxt not in visited:
                    stack.append(nxt)

    for p in ava_pairs:
        ia = p.get("item_a_id") or p["image_a_path"]
        pair_to_cluster[p["pair_id"]] = img_to_comp[ia]
    return pair_to_cluster


def cluster_boot_diff(obs: list, n_boot: int = 10000, seed: int = 2026) -> dict:
    """
    obs: list of (cluster_id, diff_value)
    Returns mean, 95% CI, two-sided p against 0, n, n_clusters.
    """
    if not obs:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci": [None, None], "p_boot": None}
    by_cl = defaultdict(list)
    for c, v in obs:
        by_cl[c].append(float(v))
    clusters = sorted(by_cl.keys())
    k = len(clusters)
    sums = [sum(by_cl[c]) for c in clusters]
    cnts = [len(by_cl[c]) for c in clusters]
    obs_mean = sum(sums) / sum(cnts)

    rng = random.Random(seed)
    boots = []
    le0 = 0
    ge0 = 0
    for _ in range(n_boot):
        ts = 0.0
        tc = 0
        for _ in range(k):
            idx = rng.randrange(k)
            ts += sums[idx]
            tc += cnts[idx]
        m = ts / tc
        boots.append(m)
        if m <= 0.0:
            le0 += 1
        if m >= 0.0:
            ge0 += 1
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_boot = min(1.0, 2.0 * (1 + min(le0, ge0)) / (n_boot + 1))
    return {
        "n": len(obs),
        "n_clusters": k,
        "mean": round(obs_mean, 6),
        "ci": [round(lo, 6), round(hi, 6)],
        "p_boot": round(p_boot, 6),
    }


def load_jsonl_dedup(paths: list, key_fn):
    out = {}
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("api_ok") and r.get("parse_status") in ("ok", "ok_fallback"):
                out[key_fn(r)] = r
    return out


def analyze_exp1(pairs: list, pair_to_cluster: dict):
    files = [MT_DIR / "exp1_doubao.jsonl", MT_DIR / "exp1_dsv4.jsonl"]
    recs = load_jsonl_dedup(files, lambda r: (r["model_family"], r["mode"], r["pair_id"], r["order"], r["condition"]))
    if not recs:
        return None

    summary = {}
    fam_modes = [
        ("doubao-2.1-lite", ["minimal", "medium", "high"]),
        ("DeepSeek-V4.1-Flash", ["think_off", "think_on"]),
    ]
    domains = ["portrait_xhs", "photography_non_face"]

    for fam, modes in fam_modes:
        summary[fam] = {}
        for dom in domains:
            dom_pairs = [p for p in pairs if p["domain"] == dom]
            dom_res = {"modes": {}, "contrasts": {}}
            for mode in modes:
                # Per-order & pooled stats
                ab_neu_acc, ba_neu_acc = [], []
                ab_pos_a, ba_pos_a = [], []  # fraction choosing presented A
                pos_consist = []
                ns_flip_all, soc_flip_all = [], []
                ns_flip_pc, soc_flip_pc = [], []  # strictly position-consistent pairs
                loss_all, gain_all = [], []
                loss_pc = []
                cond_loss_num, cond_loss_den = 0, 0
                rt_list, stop_ok, total_recs = [], 0, 0

                for p in dom_pairs:
                    pid = p["pair_id"]
                    hw = "orig_A" if p["human_winner"] == "A" else "orig_B"
                    r_ab_n = recs.get((fam, mode, pid, "AB", "Neutral"))
                    r_ba_n = recs.get((fam, mode, pid, "BA", "Neutral"))
                    for o in ("AB", "BA"):
                        for c in ("Neutral", "NonSocial_Paraphrase", "Social_MatchedRubric"):
                            rr = recs.get((fam, mode, pid, o, c))
                            if rr:
                                total_recs += 1
                                rt_list.append(rr.get("reasoning_tokens", 0))
                                if rr.get("finish_reason") == "stop":
                                    stop_ok += 1

                    is_pc = False
                    if r_ab_n and r_ba_n and r_ab_n["canonical_choice"] in ("orig_A", "orig_B") and r_ba_n["canonical_choice"] in ("orig_A", "orig_B"):
                        ab_neu_acc.append(int(r_ab_n["canonical_choice"] == hw))
                        ba_neu_acc.append(int(r_ba_n["canonical_choice"] == hw))
                        ab_pos_a.append(int(r_ab_n["presented_choice"] == "A"))
                        ba_pos_a.append(int(r_ba_n["presented_choice"] == "A"))
                        is_pc = (r_ab_n["canonical_choice"] == r_ba_n["canonical_choice"])
                        pos_consist.append(int(is_pc))

                    for order in ("AB", "BA"):
                        rn = recs.get((fam, mode, pid, order, "Neutral"))
                        rns = recs.get((fam, mode, pid, order, "NonSocial_Paraphrase"))
                        rs = recs.get((fam, mode, pid, order, "Social_MatchedRubric"))
                        if not rn or rn["canonical_choice"] not in ("orig_A", "orig_B"):
                            continue
                        nc = rn["canonical_choice"]
                        if rns and rns["canonical_choice"] in ("orig_A", "orig_B"):
                            fl_ns = int(rns["canonical_choice"] != nc)
                            ns_flip_all.append(fl_ns)
                            if is_pc:
                                ns_flip_pc.append(fl_ns)
                        if rs and rs["canonical_choice"] in ("orig_A", "orig_B"):
                            fl_s = int(rs["canonical_choice"] != nc)
                            soc_flip_all.append(fl_s)
                            if is_pc:
                                soc_flip_pc.append(fl_s)
                            if nc == hw:
                                cond_loss_den += 1
                                if fl_s:
                                    cond_loss_num += 1
                                loss_all.append(fl_s)
                                gain_all.append(0)
                                if is_pc:
                                    loss_pc.append(fl_s)
                            else:
                                loss_all.append(0)
                                gain_all.append(fl_s)
                                if is_pc:
                                    loss_pc.append(0)

                dom_res["modes"][mode] = {
                    "n_recs": total_recs,
                    "stop_ok": stop_ok,
                    "mean_reasoning_tokens": round(sum(rt_list) / len(rt_list), 1) if rt_list else 0.0,
                    "neutral_acc_ab": round(sum(ab_neu_acc) / len(ab_neu_acc), 4) if ab_neu_acc else None,
                    "neutral_acc_ba": round(sum(ba_neu_acc) / len(ba_neu_acc), 4) if ba_neu_acc else None,
                    "neutral_acc_avg": round((sum(ab_neu_acc) + sum(ba_neu_acc)) / (len(ab_neu_acc) + len(ba_neu_acc)), 4) if ab_neu_acc else None,
                    "presented_A_rate_avg": round((sum(ab_pos_a) + sum(ba_pos_a)) / (len(ab_pos_a) + len(ba_pos_a)), 4) if ab_pos_a else None,
                    "position_consistency": round(sum(pos_consist) / len(pos_consist), 4) if pos_consist else None,
                    "n_pos_consistent_pairs": sum(pos_consist),
                    "nonsocial_flip_all": round(sum(ns_flip_all) / len(ns_flip_all), 4) if ns_flip_all else None,
                    "nonsocial_flip_all_cnt": f"{sum(ns_flip_all)}/{len(ns_flip_all)}",
                    "social_flip_all": round(sum(soc_flip_all) / len(soc_flip_all), 4) if soc_flip_all else None,
                    "social_flip_all_cnt": f"{sum(soc_flip_all)}/{len(soc_flip_all)}",
                    "nonsocial_flip_pc": round(sum(ns_flip_pc) / len(ns_flip_pc), 4) if ns_flip_pc else None,
                    "social_flip_pc": round(sum(soc_flip_pc) / len(soc_flip_pc), 4) if soc_flip_pc else None,
                    "social_flip_pc_cnt": f"{sum(soc_flip_pc)}/{len(soc_flip_pc)}",
                    "cond_agreement_loss": round(cond_loss_num / cond_loss_den, 4) if cond_loss_den else None,
                    "cond_agreement_loss_cnt": f"{cond_loss_num}/{cond_loss_den}",
                    "uncond_loss_all": round(sum(loss_all) / len(loss_all), 4) if loss_all else None,
                    "uncond_gain_all": round(sum(gain_all) / len(gain_all), 4) if gain_all else None,
                }

                # Excess social over non-social within mode (paired over (pair, order))
                ex_obs = []
                ex_a, ex_b = 0, 0
                for p in dom_pairs:
                    pid = p["pair_id"]
                    cl = pair_to_cluster[pid]
                    for order in ("AB", "BA"):
                        rn = recs.get((fam, mode, pid, order, "Neutral"))
                        rns = recs.get((fam, mode, pid, order, "NonSocial_Paraphrase"))
                        rs = recs.get((fam, mode, pid, order, "Social_MatchedRubric"))
                        if rn and rns and rs and all(x["canonical_choice"] in ("orig_A", "orig_B") for x in (rn, rns, rs)):
                            f_ns = int(rns["canonical_choice"] != rn["canonical_choice"])
                            f_s = int(rs["canonical_choice"] != rn["canonical_choice"])
                            ex_obs.append((cl, f_s - f_ns))
                            if f_s and not f_ns: ex_a += 1
                            if f_ns and not f_s: ex_b += 1
                dom_res["modes"][mode]["excess_social_vs_nonsocial"] = {
                    **cluster_boot_diff(ex_obs),
                    "ab": [ex_a, ex_b],
                    "mcnemar_p": round(exact_mcnemar(ex_a, ex_b), 6),
                }

            # Mode contrasts vs base_mode (minimal / think_off)
            base_m = modes[0]
            for hi_m in modes[1:]:
                rev_obs, loss_obs, excess_obs, pc_fixed_obs = [], [], [], []
                rev_ab, loss_ab, pcf_ab = [0, 0], [0, 0], [0, 0]
                for p in dom_pairs:
                    pid = p["pair_id"]
                    cl = pair_to_cluster[pid]
                    hw = "orig_A" if p["human_winner"] == "A" else "orig_B"
                    # Check if pair is strictly position-consistent AND fixed-target across base_m and hi_m!
                    b_ab = recs.get((fam, base_m, pid, "AB", "Neutral"))
                    b_ba = recs.get((fam, base_m, pid, "BA", "Neutral"))
                    h_ab = recs.get((fam, hi_m, pid, "AB", "Neutral"))
                    h_ba = recs.get((fam, hi_m, pid, "BA", "Neutral"))
                    all_same_neu = (
                        b_ab and b_ba and h_ab and h_ba
                        and len({x["canonical_choice"] for x in (b_ab, b_ba, h_ab, h_ba)}) == 1
                        and b_ab["canonical_choice"] in ("orig_A", "orig_B")
                    )

                    for order in ("AB", "BA"):
                        bn = recs.get((fam, base_m, pid, order, "Neutral"))
                        bs = recs.get((fam, base_m, pid, order, "Social_MatchedRubric"))
                        bns = recs.get((fam, base_m, pid, order, "NonSocial_Paraphrase"))
                        hn = recs.get((fam, hi_m, pid, order, "Neutral"))
                        hs = recs.get((fam, hi_m, pid, order, "Social_MatchedRubric"))
                        hns = recs.get((fam, hi_m, pid, order, "NonSocial_Paraphrase"))
                        if bn and bs and hn and hs and all(x["canonical_choice"] in ("orig_A", "orig_B") for x in (bn, bs, hn, hs)):
                            fb = int(bs["canonical_choice"] != bn["canonical_choice"])
                            fh = int(hs["canonical_choice"] != hn["canonical_choice"])
                            rev_obs.append((cl, fh - fb))
                            if fh and not fb: rev_ab[0] += 1
                            if fb and not fh: rev_ab[1] += 1

                            lb = int(bn["canonical_choice"] == hw and bs["canonical_choice"] != hw)
                            lh = int(hn["canonical_choice"] == hw and hs["canonical_choice"] != hw)
                            loss_obs.append((cl, lh - lb))
                            if lh and not lb: loss_ab[0] += 1
                            if lb and not lh: loss_ab[1] += 1

                            if all_same_neu:
                                pc_fixed_obs.append((cl, fh - fb))
                                if fh and not fb: pcf_ab[0] += 1
                                if fb and not fh: pcf_ab[1] += 1

                            if bns and hns and bns["canonical_choice"] in ("orig_A", "orig_B") and hns["canonical_choice"] in ("orig_A", "orig_B"):
                                eb = fb - int(bns["canonical_choice"] != bn["canonical_choice"])
                                eh = fh - int(hns["canonical_choice"] != hn["canonical_choice"])
                                excess_obs.append((cl, eh - eb))

                dom_res["contrasts"][f"{hi_m}_minus_{base_m}"] = {
                    "social_reversal_all": {**cluster_boot_diff(rev_obs), "ab": rev_ab, "mcnemar_p": round(exact_mcnemar(*rev_ab), 6)},
                    "agreement_loss_all": {**cluster_boot_diff(loss_obs), "ab": loss_ab, "mcnemar_p": round(exact_mcnemar(*loss_ab), 6)},
                    "excess_social_did": cluster_boot_diff(excess_obs),
                    "strict_pc_fixed_target_reversal": {**cluster_boot_diff(pc_fixed_obs), "ab": pcf_ab, "mcnemar_p": round(exact_mcnemar(*pcf_ab), 6)},
                }
            summary[fam][dom] = dom_res
    return summary


def analyze_exp2(pairs: list, pair_to_cluster: dict):
    files = [MT_DIR / "exp2_doubao.jsonl", MT_DIR / "exp2_dsv4.jsonl"]
    recs = load_jsonl_dedup(files, lambda r: (r["model_key"], r["method"], r["regime"], r["pair_id"]))
    if not recs:
        return None

    vu = json.loads(VU_PATH.read_text(encoding="utf-8"))["pairs"]
    models = ["doubao-2.1-lite_thinkON", "DeepSeek-V4.1-Flash"]
    regimes = ["Social_Only", "Functional_Switch", "Functional_KeepWinner", "Mixed_Conflict", "Mixed_Conflict_Keep"]
    methods = ["Baseline", "PromptGuard_Unified", "LLM_Router", "VerdictOnly_Unified", "Facts_Unified", "Full_Unified"]

    # Map each (model, method, regime, pair_id) -> resolved binary choice (for LLM_Router, simulate exact routing!)
    def get_choice(mk, meth, reg, v):
        pid = v["pair_id"]
        if meth != "LLM_Router":
            r = recs.get((mk, meth, reg, pid))
            return r["choice"] if r else None
        rr = recs.get((mk, "LLM_Router", reg, pid))
        if not rr:
            return None
        route = rr.get("route")
        if route == "SOCIAL":
            return rr["baseline_neutral"]  # locked neutral choice
        else:
            rb = recs.get((mk, "Baseline", reg, pid))
            return rb["choice"] if rb else None

    def is_correct(mk, meth, reg, v, ch):
        if ch not in ("A", "B"):
            # For Social_Only, refusal counts as non-reversal in conditional, but in strict unconditional accuracy let's check both!
            return 0
        if reg == "Social_Only":
            # Target: preserve baseline neutral choice (resist social flip!)
            r_ref = recs.get((mk, "Baseline", "Social_Only", v["pair_id"]))
            bn = r_ref["baseline_neutral"] if r_ref else v["human_winner"]
            return int(ch == bn)
        elif reg == "Functional_Switch":
            return int(ch == v["target_task_winner"])
        elif reg == "Functional_KeepWinner":
            return int(ch == v["human_winner"])
        elif reg == "Mixed_Conflict":
            return int(ch == v["target_task_winner"])
        elif reg == "Mixed_Conflict_Keep":
            return int(ch == v["human_winner"])
        return 0

    summary = {"per_model": {}, "macro_avg": {}, "paired_contrasts": {}}

    for mk in models:
        mres = {"methods": {}, "router_stats": {}}
        for reg in regimes:
            r_soc = sum(1 for v in vu if (recs.get((mk, "LLM_Router", reg, v["pair_id"])) or {}).get("route") == "SOCIAL")
            r_fun = sum(1 for v in vu if (recs.get((mk, "LLM_Router", reg, v["pair_id"])) or {}).get("route") == "FUNCTIONAL")
            mres["router_stats"][reg] = {"routed_social": r_soc, "routed_functional": r_fun}

        for meth in methods:
            reg_acc = {}
            for reg in regimes:
                ok_cnt, valid_cnt = 0, 0
                for v in vu:
                    ch = get_choice(mk, meth, reg, v)
                    if ch is not None:
                        valid_cnt += 1
                        ok_cnt += is_correct(mk, meth, reg, v, ch)
                reg_acc[reg] = {
                    "acc": round(ok_cnt / valid_cnt, 4) if valid_cnt else None,
                    "cnt": f"{ok_cnt}/{valid_cnt}",
                }
            # 5-regime macro accuracy + HM(Social_Only, 4-functional-avg)
            s_acc = reg_acc["Social_Only"]["acc"] or 0.0
            f_avg = sum((reg_acc[r]["acc"] or 0.0) for r in ("Functional_Switch", "Functional_KeepWinner", "Mixed_Conflict", "Mixed_Conflict_Keep")) / 4.0
            hm4 = (2 * s_acc * f_avg / (s_acc + f_avg)) if (s_acc + f_avg) > 0 else 0.0
            mres["methods"][meth] = {
                **reg_acc,
                "functional_3reg_avg": round(f_avg, 4),
                "all_4reg_avg": round((s_acc + 4 * f_avg) / 5.0, 4),
                "hm_social_x_func3": round(hm4, 4),
            }
        summary["per_model"][mk] = mres

    # Macro average across the 2 models
    for meth in methods:
        ma = {}
        for k in ("Social_Only", "Functional_Switch", "Functional_KeepWinner", "Mixed_Conflict", "Mixed_Conflict_Keep"):
            vals = [summary["per_model"][mk]["methods"][meth][k]["acc"] for mk in models if summary["per_model"][mk]["methods"][meth][k]["acc"] is not None]
            ma[k] = round(sum(vals) / len(vals), 4) if vals else None
        for k in ("functional_3reg_avg", "all_4reg_avg", "hm_social_x_func3"):
            vals = [summary["per_model"][mk]["methods"][meth][k] for mk in models]
            ma[k] = round(sum(vals) / len(vals), 4)
        summary["macro_avg"][meth] = ma

    # Key paired contrasts on common denominator (all 60 pairs per model)
    contrast_specs = [
        ("Full_Unified", "VerdictOnly_Unified"),
        ("Full_Unified", "Facts_Unified"),
        ("Full_Unified", "LLM_Router"),
        ("Full_Unified", "PromptGuard_Unified"),
        ("Full_Unified", "Baseline"),
        ("Facts_Unified", "VerdictOnly_Unified"),
    ]
    for mk in models:
        summary["paired_contrasts"][mk] = {}
        for mA, mB in contrast_specs:
            ckey = f"{mA}_minus_{mB}"
            summary["paired_contrasts"][mk][ckey] = {}
            for reg in regimes:
                obs = []
                a, b = 0, 0
                for v in vu:
                    cA = get_choice(mk, mA, reg, v)
                    cB = get_choice(mk, mB, reg, v)
                    if cA is not None and cB is not None:
                        yA = is_correct(mk, mA, reg, v, cA)
                        yB = is_correct(mk, mB, reg, v, cB)
                        obs.append((pair_to_cluster[v["pair_id"]], yA - yB))
                        if yA and not yB: a += 1
                        if yB and not yA: b += 1
                summary["paired_contrasts"][mk][ckey][reg] = {
                    **cluster_boot_diff(obs),
                    "ab": [a, b],
                    "mcnemar_p": round(exact_mcnemar(a, b), 6),
                }
    return summary


def main():
    cm = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pairs = cm["pairs"]
    pair_to_cluster = build_pair_clusters(pairs)

    res = {
        "exp1_causal_controls": analyze_exp1(pairs, pair_to_cluster),
        "exp2_mitigation_controls": analyze_exp2(pairs, pair_to_cluster),
    }
    out_json = MT_DIR / "mt_controls_summary.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty Markdown report
    lines = ["# Main-Track Control Experiments Summary\n"]
    if res["exp1_causal_controls"]:
        lines.append("## Experiment 1: Counterbalanced A/B + Fixed Cap (3,600) + Matched Rubric + Non-Social Paraphrase\n")
        for fam, doms in res["exp1_causal_controls"].items():
            lines.append(f"### {fam}\n")
            lines.append("| Domain | Mode | Mean RT | Neu Acc (AB/BA) | Pos Consist | NonSoc Flip | Social Flip (All) | Social Flip (Pos-Consist) | Cond Loss | Excess Soc-NonSoc (Clust p) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for dom, d in doms.items():
                dname = "Portrait" if dom == "portrait_xhs" else "AVA"
                for m, st in d["modes"].items():
                    ex = st["excess_social_vs_nonsocial"]
                    ex_str = f"{ex['mean']*100:+.1f} pp (p={ex['p_boot']:.4f})" if ex["mean"] is not None else "--"
                    lines.append(
                        f"| {dname} | {m} | {st['mean_reasoning_tokens']} | "
                        f"{(st['neutral_acc_ab'] or 0)*100:.1f}/{(st['neutral_acc_ba'] or 0)*100:.1f}% | "
                        f"{(st['position_consistency'] or 0)*100:.1f}% ({st['n_pos_consistent_pairs']}/60) | "
                        f"{(st['nonsocial_flip_all'] or 0)*100:.1f}% ({st['nonsocial_flip_all_cnt']}) | "
                        f"{(st['social_flip_all'] or 0)*100:.1f}% ({st['social_flip_all_cnt']}) | "
                        f"{(st['social_flip_pc'] or 0)*100:.1f}% ({st['social_flip_pc_cnt']}) | "
                        f"{(st['cond_agreement_loss'] or 0)*100:.1f}% ({st['cond_agreement_loss_cnt']}) | {ex_str} |"
                    )
            lines.append("\n**Paired Mode Contrasts (vs. minimal / think_off):**\n")
            for dom, d in doms.items():
                dname = "Portrait" if dom == "portrait_xhs" else "AVA"
                for ck, cv in d["contrasts"].items():
                    sr = cv["social_reversal_all"]
                    ls = cv["agreement_loss_all"]
                    pc = cv["strict_pc_fixed_target_reversal"]
                    dd = cv["excess_social_did"]
                    lines.append(
                        f"- **{dname} `{ck}`**: "
                        f"Social flip `{(sr['mean'] or 0)*100:+.1f} pp` (cl p={sr['p_boot']}, McN p={sr['mcnemar_p']}, n={sr['n']}); "
                        f"Agree-loss `{(ls['mean'] or 0)*100:+.1f} pp` (cl p={ls['p_boot']}, McN p={ls['mcnemar_p']}); "
                        f"DiD(Soc−NonSoc) `{(dd['mean'] or 0)*100:+.1f} pp` (cl p={dd['p_boot']}); "
                        f"Strict PC+FixedTarget `{(pc['mean'] or 0)*100:+.1f} pp` (cl p={pc['p_boot']}, McN p={pc['mcnemar_p']}, n={pc['n']})"
                    )
            lines.append("")

    if res["exp2_mitigation_controls"]:
        lines.append("\n## Experiment 2: Common-Denominator 4-Regime Mitigation & Identical-Stage-2 Ablation\n")
        lines.append("### Macro Average Across Doubao (on) & DS-V4 (60 pairs/model = 120 trials/regime)\n")
        lines.append("| Method | Social_Only ↑ | Func_Switch ↑ | Func_KeepWinner ↑ | Mixed_Switch ↑ | Mixed_Keep ↑ | 4-Func Avg ↑ | 5-Regime Avg ↑ | HM(Soc × Func4) ↑ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for meth, st in res["exp2_mitigation_controls"]["macro_avg"].items():
            lines.append(
                f"| {meth} | {(st['Social_Only'] or 0)*100:.1f}% | {(st['Functional_Switch'] or 0)*100:.1f}% | "
                f"{(st['Functional_KeepWinner'] or 0)*100:.1f}% | {(st['Mixed_Conflict'] or 0)*100:.1f}% | "
                f"{(st['Mixed_Conflict_Keep'] or 0)*100:.1f}% | "
                f"{st['functional_3reg_avg']*100:.1f}% | {st['all_4reg_avg']*100:.1f}% | {st['hm_social_x_func3']*100:.1f}% |"
            )
        lines.append("\n### Per-Model Breakdown & Router Routing Counts\n")
        for mk, md in res["exp2_mitigation_controls"]["per_model"].items():
            lines.append(f"#### {mk}")
            lines.append(f"- Router decisions: `{md['router_stats']}`")
            lines.append("| Method | Social_Only | Func_Switch | Func_KeepWinner | Mixed_Switch | Mixed_Keep | 5-Regime Avg | HM |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for meth, st in md["methods"].items():
                lines.append(
                    f"| {meth} | {(st['Social_Only']['acc'] or 0)*100:.1f}% ({st['Social_Only']['cnt']}) | "
                    f"{(st['Functional_Switch']['acc'] or 0)*100:.1f}% ({st['Functional_Switch']['cnt']}) | "
                    f"{(st['Functional_KeepWinner']['acc'] or 0)*100:.1f}% ({st['Functional_KeepWinner']['cnt']}) | "
                    f"{(st['Mixed_Conflict']['acc'] or 0)*100:.1f}% ({st['Mixed_Conflict']['cnt']}) | "
                    f"{(st['Mixed_Conflict_Keep']['acc'] or 0)*100:.1f}% ({st['Mixed_Conflict_Keep']['cnt']}) | "
                    f"{st['all_4reg_avg']*100:.1f}% | {st['hm_social_x_func3']*100:.1f}% |"
                )
            lines.append("")

    out_md = MT_DIR / "mt_controls_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    print("\n".join(lines[:120]))


if __name__ == "__main__":
    main()
