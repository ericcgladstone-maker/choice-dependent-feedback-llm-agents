"""Expenditure scenarios and anticipated precision for the main evaluation (decision log 10.27 to 10.30). No model calls.

Inputs are feasibility measurements only: per-world costs from the block reports, and seed-level SDs of the paired
contrasts from the four feasibility seeds per family and format. Rules (r3 section 17): n = ceil((1.96 SD / h)^2);
the cap uses the upper bound of the pilot SD's 80% interval. Two readings of that bound are computed, because the
spec's text (two-sided, chi-square 0.10 quantile) and the earlier planning figures in the log (chi-square 0.20
quantile) differ. Assumptions that are not measurements are labeled in ASSUMPTIONS.
Usage: PYTHONPATH=src python3 scripts/evaluation_budget.py OUT_JSON OUT_MD
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

A = Path("analysis/feasibility")
SEEDS = (1001, 1002, 1003, 1004)
CHI2_3 = {"two_sided_80": 0.5844, "one_sided_80": 1.0052}   # chi-square quantiles 0.10 and 0.20, 3 df
H_PRIMARY = 0.006
REF_MAX = -0.0119      # largest reference-learner psi_SR at the selected point (change-aware), r3 section 9.1
CONTINGENCY = 0.15


def reports(pat):
    return {s: json.loads((A / pat.format(s)).read_text()) for s in SEEDS}


def unit_costs(rep):
    br = [r["own_cost"] for rs in rep.values() for r in rs if not r["world"].startswith("prefix-")]
    pf = [r["own_cost"] for rs in rep.values() for r in rs if r["world"].startswith("prefix-")]
    return float(np.mean(br)), float(np.mean(pf))


def G(rep):
    out = {}
    for s, rs in rep.items():
        g = {}
        for r in rs:
            if r["world"].startswith("prefix-") or r["world"].endswith("-r1"):
                continue
            g[r["world"][:2]] = r["metrics"]["G"]
        out[s] = g
    return out


def psi(g):
    return np.array([(g[s]["W4"] - g[s]["W1"]) - (g[s]["W5"] - g[s]["W2"]) for s in SEEDS]), \
        np.array([g[s]["W4"] - g[s]["W5"] for s in SEEDS])


rep = {"H-s": reports("claude-haiku-5-5-s{}-report.json"), "T-s": reports("gpt-6.1-terra-s{}-report.json"),
       "H-p": reports("tally/haiku-phase-s{}-report.json")}
cost = {k: unit_costs(v) for k, v in rep.items()}
ratio = (cost["H-p"][0] / cost["H-s"][0], cost["H-p"][1] / cost["H-s"][1])
cost["T-p"] = (cost["T-s"][0] * ratio[0], cost["T-s"][1] * ratio[1])
g = {k: G(v) for k, v in rep.items()}
sr, a = {}, {}
for k in g:
    sr[k], a[k] = psi(g[k])

# departure and exploration, W5 - W4 per seed
dep = json.loads(Path("analysis/evaluation_planning/departure_all_feasibility.json").read_text())
ph_worlds = {r["world"] for rs in rep["H-p"].values() for r in rs}
fam = lambda x: ("H-p" if x["world"] in ph_worlds else "H-s") if x["model"] == "claude-haiku-5-5" else "T-s"
DK = {"omit_any": "departure: share of choosers ever omitting F", "omit_count_mean": "departure: omissions of F per chooser",
      "novel_peers_eq_all": "exploration: peers outside the round-L set", "first_ever_peers_eq_all": "exploration: first-ever peers"}
dd = {f: {k: [] for k in DK} for f in ("H-s", "H-p", "T-s")}
for f in dd:
    for s in SEEDS:
        w = {x["cell"]: x for x in dep if fam(x) == f and x["seed"] == s and x["replicate"] == 0}
        for k in DK:
            dd[f][k].append((w["W5"][k] or 0.0) - (w["W4"][k] or 0.0))
sd = lambda v: float(np.std(v, ddof=1))
SD = {
    "psi_SR": {"H": sd(sr["H-s"]), "T": sd(sr["T-s"]), "H-phase": sd(sr["H-p"])},
    "psi_A": {"H": sd(a["H-s"]), "T": sd(a["T-s"]), "H-phase": sd(a["H-p"])},
    "theta_format_psi_SR": {"H": sd(sr["H-p"] - sr["H-s"]), "T": math.sqrt(2) * sd(sr["T-s"])},
    "theta_format_psi_A": {"H": sd(a["H-p"] - a["H-s"]), "T": math.sqrt(2) * sd(a["T-s"])},
}
for k in DK:
    SD[k] = {"H": sd(dd["H-s"][k]), "T": sd(dd["T-s"][k]), "H-phase": sd(dd["H-p"][k]),
             "theta_format_H": sd(np.array(dd["H-p"][k]) - np.array(dd["H-s"][k]))}
MEAN = {"psi_SR": {"H": float(sr["H-s"].mean()), "T": float(sr["T-s"].mean()), "H-phase": float(sr["H-p"].mean())},
        "psi_A": {"H": float(a["H-s"].mean()), "T": float(a["T-s"].mean()), "H-phase": float(a["H-p"].mean())},
        **{k: {"H": float(np.mean(dd["H-s"][k])), "T": float(np.mean(dd["T-s"][k])), "H-phase": float(np.mean(dd["H-p"][k]))}
           for k in DK}}

n_for = lambda s, h: math.ceil((1.96 * s / h) ** 2)
cons = lambda s, q: s * math.sqrt(3 / CHI2_3[q])
hw = lambda s, n: 1.96 * s / math.sqrt(n)

# block costs: four core cells share two prefixes
core = lambda f: 4 * cost[f][0] + 2 * cost[f][1]
MOD = {  # Haiku session-format modules: (branches, own prefixes, branch cost multiplier)
    "F cells W3, W6": (2, 0, 1.0),
    "no-reversal W1n, W4n": (2, 2, 1.0),
    "announced WA1, WA4": (2, 2, 1.0),
    "chooser-specific audits WI1, WI4": (2, 2, 1.0),
    "popularity WP4S, WP4F": (2, 1, 1.10),
}
VALID = {"reason-free W4": (1, 1, 1.0), "two-call W4": (1, 1, 1.6), "elicited private judgment W4": (1, 1, 1.25)}
mod_cost = lambda spec: spec[0] * cost["H-s"][0] * spec[2] + spec[1] * cost["H-s"][1]

SCEN = {
    "economical": {"h_T": 0.015, "modules": {"F cells W3, W6": 20, "no-reversal W1n, W4n": 30, "announced WA1, WA4": 30},
                   "validation_seeds": 10, "rolling": False,
                   "deferred": ["chooser-specific audits WI1, WI4", "popularity WP4S, WP4F", "rolling tally"]},
    "balanced": {"h_T": 0.010, "modules": {"F cells W3, W6": 20, "no-reversal W1n, W4n": 30, "announced WA1, WA4": 30,
                                           "chooser-specific audits WI1, WI4": 30, "popularity WP4S, WP4F": 30},
                 "validation_seeds": 10, "rolling": False, "deferred": ["rolling tally"]},
    "comprehensive": {"h_T": 0.006, "modules": {m: "n_H" for m in MOD}, "validation_seeds": 20, "rolling": True,
                      "deferred": []},
}

out = {"inputs": {"unit_costs": {k: {"branch": v[0], "prefix": v[1]} for k, v in cost.items()},
                  "core_block_cost": {k: core(k) for k in cost}, "sd": SD, "mean_feasibility": MEAN,
                  "h_primary": H_PRIMARY, "reference_max_psi_SR": REF_MAX, "contingency": CONTINGENCY},
       "scenarios": {}}
for q in CHI2_3:
    out["inputs"][f"conservative_sd_{q}"] = {"H": cons(SD["psi_SR"]["H"], q), "T": cons(SD["psi_SR"]["T"], q)}

for name, sc in SCEN.items():
    res = {"h_T": sc["h_T"], "deferred": sc["deferred"]}
    for basis in ("point", "two_sided_80", "one_sided_80"):
        sH = SD["psi_SR"]["H"] if basis == "point" else cons(SD["psi_SR"]["H"], basis)
        sT = SD["psi_SR"]["T"] if basis == "point" else cons(SD["psi_SR"]["T"], basis)
        nH, nT = n_for(sH, H_PRIMARY), n_for(sT, sc["h_T"])
        items = {
            "Haiku core, session (W1, W2, W4, W5)": nH * core("H-s"),
            "Haiku core, phase tally": nH * core("H-p"),
            "Terra core, session": nT * core("T-s"),
            "Terra core, phase tally (cost estimated)": nT * core("T-p"),
        }
        for m, ns in sc["modules"].items():
            items[f"Haiku module: {m} ({'n_H' if ns == 'n_H' else ns} seeds)"] = (nH if ns == "n_H" else ns) * mod_cost(MOD[m])
        for v, spec in VALID.items():
            items[f"validation: {v} ({sc['validation_seeds']} seeds)"] = sc["validation_seeds"] * mod_cost(spec)
        items["validation: LLM shadow replay, one-step problems (allowance)"] = 2.0
        if sc["rolling"]:
            items["Haiku core, rolling tally (optional extension, cost as phase)"] = nH * core("H-p")
        sub = sum(items.values())
        res[basis] = {"n_H": nH, "n_T": nT, "items": items, "subtotal": sub, "total_with_contingency": sub * (1 + CONTINGENCY)}
    nH, nT = res["point"]["n_H"], res["point"]["n_T"]
    prec = {}
    for k in ["psi_SR", "psi_A", "theta_format_psi_SR", "theta_format_psi_A"] + list(DK):
        prec[k] = {"H": hw(SD[k]["H"], nH), "T": hw(SD[k]["T"], nT)}
        if "H-phase" in SD[k]:
            prec[k]["H-phase"] = hw(SD[k]["H-phase"], nH)
        if "theta_format_H" in SD[k]:
            prec[k]["theta_format_H"] = hw(SD[k]["theta_format_H"], nH)
    for m, ns in sc["modules"].items():
        n = nH if ns == "n_H" else ns
        prec[f"module {m}"] = {"H": hw(SD["psi_SR"]["H"], n), "note": "proxy SD: Haiku session psi_SR"}
    res["precision_at_point_n"] = prec
    out["scenarios"][name] = res

Path(sys.argv[1]).write_text(json.dumps(out, indent=1))

L = ["# Expenditure scenarios: computed tables", "",
     "Generated by `scripts/evaluation_budget.py` from feasibility measurements. Costs are in US dollars.", ""]
L += ["## Inputs", "", "| Quantity | Haiku | Terra |", "|---|---|---|"]
L.append(f"| Core block, session (4 branches, 2 prefixes) | {core('H-s'):.3f} | {core('T-s'):.3f} |")
L.append(f"| Core block, phase tally | {core('H-p'):.3f} | {core('T-p'):.3f} (estimated) |")
for k in ["psi_SR", "psi_A", "theta_format_psi_SR", "theta_format_psi_A"] + list(DK):
    tnote = " (assumed)" if k.startswith("theta") else ""
    L.append(f"| SD, {k} | {SD[k]['H']:.4f} | {SD[k]['T']:.4f}{tnote} |")
for q in CHI2_3:
    L.append(f"| Conservative SD of psi_SR, {q.replace('_', ' ')} | {cons(SD['psi_SR']['H'], q):.4f} | {cons(SD['psi_SR']['T'], q):.4f} |")
L.append("")
for name, res in out["scenarios"].items():
    L += [f"## {name.capitalize()} (Terra target h = {res['h_T']})", "",
          "| Item | Expected (point SD) | Cap, spec reading (two-sided 80%) | Cap, earlier log reading (one-sided 80%) |",
          "|---|---|---|---|"]
    for it in res["point"]["items"]:
        L.append(f"| {it} | {res['point']['items'][it]:.2f} | {res['two_sided_80']['items'][it]:.2f} | {res['one_sided_80']['items'][it]:.2f} |")
    L.append(f"| Seeds: Haiku core, Terra core | {res['point']['n_H']}, {res['point']['n_T']} | "
             f"{res['two_sided_80']['n_H']}, {res['two_sided_80']['n_T']} | {res['one_sided_80']['n_H']}, {res['one_sided_80']['n_T']} |")
    L.append(f"| Subtotal | {res['point']['subtotal']:.2f} | {res['two_sided_80']['subtotal']:.2f} | {res['one_sided_80']['subtotal']:.2f} |")
    L.append(f"| Total with {int(CONTINGENCY * 100)}% contingency | {res['point']['total_with_contingency']:.2f} | "
             f"{res['two_sided_80']['total_with_contingency']:.2f} | {res['one_sided_80']['total_with_contingency']:.2f} |")
    L += ["", f"Deferred: {', '.join(res['deferred']) or 'nothing'}.", "",
          "Anticipated 95% half-widths at the expected seed counts:", "",
          "| Outcome (W5 minus W4 for departure and exploration) | Haiku session | Haiku phase | Terra session |",
          "|---|---|---|---|"]
    P = res["precision_at_point_n"]
    for k in ["psi_SR", "psi_A"] + list(DK):
        L.append(f"| {k} | {P[k]['H']:.4f} | {P[k]['H-phase']:.4f} | {P[k]['T']:.4f} |")
    L += ["", "Format contrasts (phase minus session, paired by seed). Terra SDs are assumed, at sqrt(2) times the session SD:", "",
          "| Contrast | Haiku | Terra |", "|---|---|---|"]
    L.append(f"| theta_format on psi_SR | {P['theta_format_psi_SR']['H']:.4f} | {P['theta_format_psi_SR']['T']:.4f} |")
    L.append(f"| theta_format on psi_A | {P['theta_format_psi_A']['H']:.4f} | {P['theta_format_psi_A']['T']:.4f} |")
    for k in DK:
        L.append(f"| theta_format on {k} | {P[k]['theta_format_H']:.4f} | not estimable from feasibility |")
    L += ["", "Haiku modules (proxy SD: Haiku session psi_SR, labeled as an assumption):", "", "| Module | Half-width |", "|---|---|"]
    for k, v in P.items():
        if k.startswith("module"):
            L.append(f"| {k[7:]} | {v['H']:.4f} |")
    L.append("")
Path(sys.argv[2]).write_text("\n".join(L) + "\n")
print("\n".join(L))

# ---- final credit-optimized allocation (decision log 10.31): fixed seeds, no sequential extension ----------------
from scipy import stats  # noqa: E402

N_H, N_T, LOOKS = 157, 20, (20, 53, 100, 157)
MODS_FINAL = {"F cells W3, W6": 20, "no-reversal W1n, W4n": 30, "announced WA1, WA4": 30,
              "chooser-specific audits WI1, WI4": 30, "popularity WP4S, WP4F": 20, "popularity WP4S alone": 10}
MOD["popularity WP4S alone"] = (1, 1, 1.10)  # decision log 10.34: WP4F only on the 20 seeds shared with W6
OPENAI_CEILING = 90.0
anth = {"Haiku core, session (W1, W2, W4, W5), 157 seeds": N_H * core("H-s"),
        "Haiku core, phase tally, 157 seeds": N_H * core("H-p")}
for m, ns in MODS_FINAL.items():
    anth[f"Haiku module: {m}, {ns} seeds (nested)"] = ns * mod_cost(MOD[m])
# decision log 10.32: the two-call and elicited-private-judgment arms are not run
anth["validation: reason-free W4, 10 seeds"] = 10 * mod_cost(VALID["reason-free W4"])
anth["validation: LLM shadow replay, both tallies on fixed histories (allowance)"] = 2.0
oai = {"Terra core, session, 20 seeds": N_T * core("T-s"),
       "Terra core, phase tally, 20 seeds (cost estimated from Haiku ratio)": N_T * core("T-p")}
z, t19 = 1.96, float(stats.t.ppf(0.975, N_T - 1))
zb = float(stats.norm.ppf(1 - 0.05 / (2 * len(LOOKS))))
prec = {}
for k in ["psi_SR", "psi_A", "theta_format_psi_SR", "theta_format_psi_A"] + list(DK):
    row = {"Haiku": {f"n={n}": z * SD[k]["H"] / math.sqrt(n) for n in LOOKS},
           "Haiku_bonferroni_4_looks_n157": zb * SD[k]["H"] / math.sqrt(N_H),
           "Terra_z": z * SD[k]["T"] / math.sqrt(N_T), "Terra_t19": t19 * SD[k]["T"] / math.sqrt(N_T)}
    if "H-phase" in SD[k]:
        row["Haiku_phase_n157"] = z * SD[k]["H-phase"] / math.sqrt(N_H)
    if "theta_format_H" in SD[k]:
        row["Haiku_theta_format_n157"] = z * SD[k]["theta_format_H"] / math.sqrt(N_H)
    prec[k] = row
MOD_SEEDS = {"F cells W3, W6": 20, "no-reversal W1n, W4n": 30, "announced WA1, WA4": 30,
             "chooser-specific audits WI1, WI4": 30, "popularity WP4S - W4": 30, "popularity WP4F - W6": 20}
for m, ns in MOD_SEEDS.items():
    prec[f"module {m}"] = {"Haiku": z * SD["psi_SR"]["H"] / math.sqrt(ns), "note": "proxy SD: Haiku session psi_SR"}
final = {"n_H": N_H, "n_T": N_T, "looks": LOOKS, "anthropic_items": anth, "openai_items": oai,
         "anthropic_nominal": sum(anth.values()), "anthropic_with_contingency": sum(anth.values()) * (1 + CONTINGENCY),
         "openai_nominal": sum(oai.values()), "openai_with_contingency": sum(oai.values()) * (1 + CONTINGENCY),
         "openai_ceiling": OPENAI_CEILING, "t19": t19, "z_bonferroni_4": zb, "precision": prec,
         "feasibility_terra_means": {"psi_SR": MEAN["psi_SR"]["T"], "psi_A": MEAN["psi_A"]["T"],
                                     **{k: MEAN[k]["T"] for k in DK}}}
out["final_allocation"] = final
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
F = ["", "## Final credit-optimized allocation (decision log 10.31, validation arms revised in 10.32)", "",
     "| Item | Nominal cost |", "|---|---|"]
for k, v in anth.items():
    F.append(f"| Anthropic: {k} | {v:.2f} |")
F.append(f"| **Anthropic nominal subtotal** | **{final['anthropic_nominal']:.2f}** |")
F.append(f"| Anthropic with {int(CONTINGENCY * 100)}% contingency | {final['anthropic_with_contingency']:.2f} |")
for k, v in oai.items():
    F.append(f"| OpenAI: {k} | {v:.2f} |")
F.append(f"| **OpenAI nominal subtotal** | **{final['openai_nominal']:.2f}** |")
F.append(f"| OpenAI with {int(CONTINGENCY * 100)}% contingency (ceiling {OPENAI_CEILING:.0f}) | {final['openai_with_contingency']:.2f} |")
F += ["", f"Anticipated 95% half-widths. Terra uses t with 19 df ({t19:.3f}) as the planning value. "
      f"The Haiku look-adjusted column uses z = {zb:.3f} (Bonferroni over four looks).", "",
      "| Outcome | Haiku n=20 | n=53 | n=100 | n=157 | Haiku n=157, look-adjusted | Haiku phase n=157 | Format contrast, Haiku n=157 | Terra n=20 (t) |",
      "|---|---|---|---|---|---|---|---|---|"]
for k, r in prec.items():
    if k.startswith("module"):
        continue
    h = r["Haiku"]
    F.append(f"| {k} | {h['n=20']:.4f} | {h['n=53']:.4f} | {h['n=100']:.4f} | {h['n=157']:.4f} | "
             f"{r['Haiku_bonferroni_4_looks_n157']:.4f} | {r.get('Haiku_phase_n157', float('nan')):.4f} | "
             f"{r.get('Haiku_theta_format_n157', float('nan')):.4f} | {r['Terra_t19']:.4f} |")
for k, r in prec.items():
    if k.startswith("module"):
        F.append(f"| {k} (proxy SD) | | | | {r['Haiku']:.4f} | | | | |")
with open(sys.argv[2], "a") as fh:
    fh.write("\n".join(F) + "\n")
print("\n".join(F))
