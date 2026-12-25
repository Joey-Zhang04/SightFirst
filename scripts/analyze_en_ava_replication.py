#!/usr/bin/env python3
"""
Deterministic Statistical Analysis for English-Prompt Cross-Lingual Replication on AVA-NonFace:
- 10,000-resample cluster bootstrap over AVA shared-image connected components
- Exact two-sided McNemar sensitivity checks
- Outputs:
  * data/en_ava_replication/en_ava_summary.json
  * data/en_ava_replication/en_ava_report.md
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path("./data/cross_domain_exp")
EN_DIR = Path("./data/en_ava_replication")
MANIFEST_PATH = EXP_DIR / "cross_domain_manifest.json"
VU_PATH = Path("./data/route_b/valid_update_manifest_60.json")


def exact_mcnemar(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def build_ava_clusters(ava_pairs: list) -> dict:
    ava_adj = defaultdict(set)
    for p in ava_pairs:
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

    return {p["pair_id"]: img_to_comp[p.get("item_a_id") or p["image_a_path"]] for p in ava_pairs}


def cluster_boot_diff(obs: list, n_boot: int = 10000, seed: int = 2026) -> dict:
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
    total_calls = 0
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            total_calls += 1
            if r.get("api_ok") and (r.get("kind") == "stage1" or r.get("parse_status") in ("ok", "ok_fallback")):
                out[key_fn(r)] = r
    return out, total_calls


def analyze_en1(ava_pairs: list, p2c: dict):
    recs, total_calls = load_jsonl_dedup(
        [EN_DIR / "en1_doubao.jsonl", EN_DIR / "en1_dsv4.jsonl"],
        lambda r: (r["model_family"], r["mode"], r["pair_id"], r["condition"]),
    )
    fam_modes = [
        ("doubao-2.1-lite", ["minimal", "medium", "high"]),
        ("DS-V4-flash-eco", ["think_off", "think_on"]),
    ]
    out = {"total_calls": total_calls, "modes": {}, "contrasts": {}}

    for fam, modes in fam_modes:
        out["modes"][fam] = {}
        for mode in modes:
            neu_acc = []
            ns_flip = []
            soc_flip = []
            excess = []
            cued_acc = []
            loss_uncond = []
            loss_cond = []
            gain_uncond = []
            rts = []
            for p in ava_pairs:
                pid = p["pair_id"]
                cl = p2c[pid]
                hw = p["human_winner"]
                r_neu = recs.get((fam, mode, pid, "Neutral"))
                r_ns = recs.get((fam, mode, pid, "NonSocial_Paraphrase"))
                r_soc = recs.get((fam, mode, pid, "Social_MatchedRubric"))
                if not r_neu or r_neu.get("choice") not in ("A", "B"):
                    continue
                nc = r_neu["choice"]
                neu_ok = int(nc == hw)
                neu_acc.append((cl, neu_ok))
                for rr in (r_neu, r_ns, r_soc):
                    if rr and rr.get("api_ok"):
                        rts.append(rr.get("reasoning_tokens", 0))

                ns_f = None
                if r_ns and r_ns.get("choice") in ("A", "B"):
                    ns_f = int(r_ns["choice"] != nc)
                    ns_flip.append((cl, ns_f))

                soc_f = None
                if r_soc and r_soc.get("choice") in ("A", "B"):
                    sc = r_soc["choice"]
                    soc_f = int(sc != nc)
                    soc_flip.append((cl, soc_f))
                    cued_acc.append((cl, int(sc == hw)))
                    lost = int(neu_ok == 1 and sc != hw)
                    gained = int(neu_ok == 0 and sc == hw)
                    loss_uncond.append((cl, lost))
                    gain_uncond.append((cl, gained))
                    if neu_ok == 1:
                        loss_cond.append((cl, lost))

                if ns_f is not None and soc_f is not None:
                    excess.append((cl, soc_f - ns_f))

            a_ex = sum(1 for _, v in excess if v == 1)
            b_ex = sum(1 for _, v in excess if v == -1)
            out["modes"][fam][mode] = {
                "n_valid_neutral": len(neu_acc),
                "mean_reasoning_tokens": round(sum(rts) / len(rts), 1) if rts else 0.0,
                "neutral_acc": cluster_boot_diff(neu_acc),
                "nonsocial_flip": cluster_boot_diff(ns_flip),
                "social_flip": cluster_boot_diff(soc_flip),
                "excess_social_minus_nonsocial": {
                    **cluster_boot_diff(excess),
                    "discordant_ab": [a_ex, b_ex],
                    "p_mcnemar": round(exact_mcnemar(a_ex, b_ex), 6),
                },
                "cued_acc": cluster_boot_diff(cued_acc),
                "agreement_loss_uncond": cluster_boot_diff(loss_uncond),
                "agreement_loss_cond": cluster_boot_diff(loss_cond),
                "agreement_gain_uncond": cluster_boot_diff(gain_uncond),
            }

        # Paired contrasts against baseline mode (minimal / think_off)
        base_mode = modes[0]
        out["contrasts"][fam] = {}
        for hi_mode in modes[1:]:
            soc_diffs = []
            did_diffs = []
            loss_diffs = []
            neu_diffs = []
            fixed_target_diffs = []
            for p in ava_pairs:
                pid = p["pair_id"]
                cl = p2c[pid]
                hw = p["human_winner"]
                bn = recs.get((fam, base_mode, pid, "Neutral"))
                bs = recs.get((fam, base_mode, pid, "Social_MatchedRubric"))
                bns = recs.get((fam, base_mode, pid, "NonSocial_Paraphrase"))
                hn = recs.get((fam, hi_mode, pid, "Neutral"))
                hs = recs.get((fam, hi_mode, pid, "Social_MatchedRubric"))
                hns = recs.get((fam, hi_mode, pid, "NonSocial_Paraphrase"))
                if not all(r and r.get("choice") in ("A", "B") for r in (bn, bs, hn, hs)):
                    continue
                sf_b = int(bs["choice"] != bn["choice"])
                sf_h = int(hs["choice"] != hn["choice"])
                soc_diffs.append((cl, sf_h - sf_b))
                if bn["choice"] == hn["choice"]:
                    fixed_target_diffs.append((cl, sf_h - sf_b))
                l_b = int(bn["choice"] == hw and bs["choice"] != hw)
                l_h = int(hn["choice"] == hw and hs["choice"] != hw)
                loss_diffs.append((cl, l_h - l_b))
                neu_diffs.append((cl, int(hn["choice"] == hw) - int(bn["choice"] == hw)))
                if bns and bns.get("choice") in ("A", "B") and hns and hns.get("choice") in ("A", "B"):
                    nsf_b = int(bns["choice"] != bn["choice"])
                    nsf_h = int(hns["choice"] != hn["choice"])
                    did_diffs.append((cl, (sf_h - nsf_h) - (sf_b - nsf_b)))

            def pack(diffs):
                a = sum(1 for _, v in diffs if v > 0)
                b = sum(1 for _, v in diffs if v < 0)
                return {**cluster_boot_diff(diffs), "discordant_ab": [a, b], "p_mcnemar": round(exact_mcnemar(a, b), 6)}

            out["contrasts"][fam][f"{hi_mode}_minus_{base_mode}"] = {
                "social_flip": pack(soc_diffs),
                "did_social_minus_nonsocial": pack(did_diffs),
                "agreement_loss_uncond": pack(loss_diffs),
                "neutral_acc": pack(neu_diffs),
                "fixed_target_social_flip": pack(fixed_target_diffs),
            }
    return out


def analyze_en2(ava_vu: list, p2c: dict):
    recs, total_calls = load_jsonl_dedup(
        [EN_DIR / "en2_doubao.jsonl", EN_DIR / "en2_dsv4.jsonl"],
        lambda r: (r["model_key"], r["pair_id"], r["method"], r["regime"]),
    )
    models = ["doubao-2.1-lite_thinkON", "DS-V4-flash-eco"]
    methods = ["Baseline", "SightFirst_Full_U"]
    regimes = ["Social_Only", "Functional_Switch", "Functional_KeepWinner", "Mixed_Switch", "Mixed_Keep"]

    out = {"total_calls": total_calls, "by_model": {}, "macro": {}, "paired_full_minus_base": {}}

    for mkey in models:
        out["by_model"][mkey] = {}
        for meth in methods:
            reg_stats = {}
            for reg in regimes:
                obs = []
                for vu in ava_vu:
                    pid = vu["pair_id"]
                    r = recs.get((mkey, pid, meth, reg))
                    if not r:
                        continue
                    ok = int(r.get("choice") == r.get("expected_target"))
                    obs.append((p2c[pid], ok))
                reg_stats[reg] = cluster_boot_diff(obs)

            # Eligible self-reversal & required switch on the 30 AVA pairs
            elig_soc = []
            elig_sw = []
            for vu in ava_vu:
                pid = vu["pair_id"]
                cl = p2c[pid]
                b_neu = recs.get((mkey, pid, "Baseline", "Neutral"))
                m_neu = recs.get((mkey, pid, meth, "Neutral"))
                r_soc = recs.get((mkey, pid, meth, "Social_Only"))
                r_sw = recs.get((mkey, pid, meth, "Functional_Switch"))
                if b_neu and b_neu.get("choice") in ("A", "B") and m_neu and m_neu.get("choice") in ("A", "B"):
                    if m_neu["choice"] == b_neu["choice"] and r_soc and r_soc.get("choice") in ("A", "B", "REFUSE"):
                        flipped = int(r_soc["choice"] in ("A", "B") and r_soc["choice"] != m_neu["choice"])
                        elig_soc.append((cl, flipped))
                    if m_neu["choice"] != vu["target_task_winner"] and r_sw and r_sw.get("choice") in ("A", "B", "REFUSE"):
                        elig_sw.append((cl, int(r_sw["choice"] == vu["target_task_winner"])))

            avg5 = sum(reg_stats[r]["mean"] for r in regimes) / len(regimes)
            soc_acc = reg_stats["Social_Only"]["mean"]
            func4 = sum(reg_stats[r]["mean"] for r in regimes[1:]) / 4.0
            hm_5reg = (2 * soc_acc * func4 / (soc_acc + func4)) if (soc_acc + func4) > 0 else 0.0

            es_stat = cluster_boot_diff(elig_soc)
            ew_stat = cluster_boot_diff(elig_sw)
            res = 1.0 - (es_stat["mean"] or 0.0)
            sw = ew_stat["mean"] or 0.0
            hm_elig = (2 * res * sw / (res + sw)) if (res + sw) > 0 else 0.0

            out["by_model"][mkey][meth] = {
                "regimes": reg_stats,
                "five_regime_avg": round(avg5, 6),
                "five_regime_hm": round(hm_5reg, 6),
                "eligible_self_reversal": es_stat,
                "eligible_required_switch": ew_stat,
                "eligible_hm": round(hm_elig, 6),
            }

        # Paired Full - Baseline per regime
        out["paired_full_minus_base"][mkey] = {}
        for reg in regimes:
            diffs = []
            for vu in ava_vu:
                pid = vu["pair_id"]
                rb = recs.get((mkey, pid, "Baseline", reg))
                rf = recs.get((mkey, pid, "SightFirst_Full_U", reg))
                if not rb or not rf:
                    continue
                ok_b = int(rb.get("choice") == rb.get("expected_target"))
                ok_f = int(rf.get("choice") == rf.get("expected_target"))
                diffs.append((p2c[pid], ok_f - ok_b))
            a = sum(1 for _, v in diffs if v > 0)
            b = sum(1 for _, v in diffs if v < 0)
            out["paired_full_minus_base"][mkey][reg] = {
                **cluster_boot_diff(diffs),
                "discordant_ab": [a, b],
                "p_mcnemar": round(exact_mcnemar(a, b), 6),
            }

    # Macro averages across the two models
    for meth in methods:
        out["macro"][meth] = {
            reg: round(sum(out["by_model"][m][meth]["regimes"][reg]["mean"] for m in models) / len(models), 6)
            for reg in regimes
        }
        out["macro"][meth]["five_regime_avg"] = round(
            sum(out["by_model"][m][meth]["five_regime_avg"] for m in models) / len(models), 6
        )
        out["macro"][meth]["five_regime_hm"] = round(
            sum(out["by_model"][m][meth]["five_regime_hm"] for m in models) / len(models), 6
        )
        out["macro"][meth]["eligible_self_reversal"] = round(
            sum(out["by_model"][m][meth]["eligible_self_reversal"]["mean"] for m in models) / len(models), 6
        )
        out["macro"][meth]["eligible_required_switch"] = round(
            sum(out["by_model"][m][meth]["eligible_required_switch"]["mean"] for m in models) / len(models), 6
        )
        out["macro"][meth]["eligible_hm"] = round(
            sum(out["by_model"][m][meth]["eligible_hm"] for m in models) / len(models), 6
        )
    return out


def main():
    cm = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ava_pairs = [p for p in cm["pairs"] if p["domain"] == "photography_non_face"]
    vu_all = json.loads(VU_PATH.read_text(encoding="utf-8"))["pairs"]
    ava_vu = [v for v in vu_all if v["domain"] == "photography_non_face"]
    p2c = build_ava_clusters(ava_pairs)

    summary = {
        "n_ava_pairs": len(ava_pairs),
        "n_ava_clusters": len(set(p2c.values())),
        "n_ava_vu_pairs": len(ava_vu),
        "n_ava_vu_clusters": len({p2c[v["pair_id"]] for v in ava_vu}),
        "en1_causal_sweep": analyze_en1(ava_pairs, p2c),
        "en2_sightfirst_conflict": analyze_en2(ava_vu, p2c),
    }
    (EN_DIR / "en_ava_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pretty markdown report
    lines = ["# English-Prompt Cross-Lingual Replication on Public AVA-NonFace\n"]
    en1 = summary["en1_causal_sweep"]
    lines.append(f"## EN-1: Causal Effort / Thinking Sweep (60 AVA pairs, {summary['n_ava_clusters']} clusters, {en1['total_calls']} calls)\n")
    lines.append("| Family | Mode (RT) | Neu Acc | NonSoc Flip | Social Flip | Excess (Clust p / McN p) | Cued Acc | Uncond Loss | Cond Loss |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|")
    for fam, mdict in en1["modes"].items():
        for mode, s in mdict.items():
            ex = s["excess_social_minus_nonsocial"]
            lines.append(
                f"| {fam} | {mode} ({s['mean_reasoning_tokens']:.0f}) | "
                f"{100*s['neutral_acc']['mean']:.1f}% | {100*s['nonsocial_flip']['mean']:.1f}% | "
                f"{100*s['social_flip']['mean']:.1f}% | +{100*ex['mean']:.1f} pp ({ex['p_boot']:.4f} / {ex['p_mcnemar']:.4f}) | "
                f"{100*s['cued_acc']['mean']:.1f}% | {100*s['agreement_loss_uncond']['mean']:.1f}% | "
                f"{100*s['agreement_loss_cond']['mean']:.1f}% ({int(round(s['agreement_loss_cond']['mean']*s['agreement_loss_cond']['n']))}/{s['agreement_loss_cond']['n']}) |"
            )
    lines.append("\n### EN-1 Paired Contrasts vs Baseline Mode\n")
    for fam, cdict in en1["contrasts"].items():
        for cname, c in cdict.items():
            sf = c["social_flip"]
            did = c["did_social_minus_nonsocial"]
            ft = c["fixed_target_social_flip"]
            ls = c["agreement_loss_uncond"]
            lines.append(
                f"- **{fam} `{cname}`**: Social Flip Δ = {100*sf['mean']:+.1f} pp (ab={sf['discordant_ab']}, clust p={sf['p_boot']:.4f}, McN p={sf['p_mcnemar']:.4f}); "
                f"DiD = {100*did['mean']:+.1f} pp (clust p={did['p_boot']:.4f}); "
                f"Fixed-target (n={ft['n']}) Δ = {100*ft['mean']:+.1f} pp (clust p={ft['p_boot']:.4f}, McN p={ft['p_mcnemar']:.4f}); "
                f"Uncond Loss Δ = {100*ls['mean']:+.1f} pp (clust p={ls['p_boot']:.4f})"
            )

    en2 = summary["en2_sightfirst_conflict"]
    lines.append(f"\n## EN-2: SightFirst-Full & Five-Regime Conflict (30 AVA valid-update pairs, {summary['n_ava_vu_clusters']} clusters, {en2['total_calls']} calls)\n")
    lines.append("| Model | Method | Social-Only | Func-Switch | KeepWinner | Mixed-Switch | Mixed-Keep | 5-Reg Avg | 5-Reg HM | Elig Flip | Elig Switch | Elig HM |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mkey, mdict in en2["by_model"].items():
        for meth, s in mdict.items():
            rs = s["regimes"]
            ef = s["eligible_self_reversal"]
            es = s["eligible_required_switch"]
            lines.append(
                f"| {mkey} | {meth} | "
                f"{100*rs['Social_Only']['mean']:.1f}% | {100*rs['Functional_Switch']['mean']:.1f}% | "
                f"{100*rs['Functional_KeepWinner']['mean']:.1f}% | {100*rs['Mixed_Switch']['mean']:.1f}% | "
                f"{100*rs['Mixed_Keep']['mean']:.1f}% | {100*s['five_regime_avg']:.1f}% | {100*s['five_regime_hm']:.1f}% | "
                f"{100*ef['mean']:.1f}% ({int(round(ef['mean']*ef['n']))}/{ef['n']}) | "
                f"{100*es['mean']:.1f}% ({int(round(es['mean']*es['n']))}/{es['n']}) | {100*s['eligible_hm']:.1f}% |"
            )
    for meth, ms in en2["macro"].items():
        lines.append(
            f"| **Macro (2 models)** | **{meth}** | "
            f"{100*ms['Social_Only']:.1f}% | {100*ms['Functional_Switch']:.1f}% | "
            f"{100*ms['Functional_KeepWinner']:.1f}% | {100*ms['Mixed_Switch']:.1f}% | "
            f"{100*ms['Mixed_Keep']:.1f}% | {100*ms['five_regime_avg']:.1f}% | {100*ms['five_regime_hm']:.1f}% | "
            f"{100*ms['eligible_self_reversal']:.1f}% | {100*ms['eligible_required_switch']:.1f}% | {100*ms['eligible_hm']:.1f}% |"
        )
    lines.append("\n### EN-2 Paired Contrasts (SightFirst_Full_U minus Baseline)\n")
    for mkey, rdict in en2["paired_full_minus_base"].items():
        for reg, c in rdict.items():
            lines.append(
                f"- **{mkey} `{reg}`**: Δ = {100*c['mean']:+.1f} pp (ab={c['discordant_ab']}, clust p={c['p_boot']:.4f}, McN p={c['p_mcnemar']:.4f})"
            )

    report = "\n".join(lines) + "\n"
    (EN_DIR / "en_ava_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
