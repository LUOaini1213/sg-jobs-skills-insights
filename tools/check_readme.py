"""Check that the result numbers quoted in README.md, the brief and docs/ match outputs/.

Each claim is rebuilt from outputs/*.json and outputs/*.csv, and the test counts from
`pytest --collect-only`. If someone edits a number in the prose, or a re-run changes a
result, the check fails and names the claim. Whitespace (line wrapping) is ignored.
    python tools/check_readme.py
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def share(x: float, n: int) -> str:
    """Percentage for a share of n items stored with 4 decimals: rounded once, from the count itself."""
    return pct(round(x * n) / n)


def ws(text: str) -> str:
    return " ".join(text.split())


def claims(m: dict, mut: dict) -> list[tuple[str, str]]:
    o = m["mapping"]["reference_official"]
    c = m["mapping"]["reference_claude"]
    h, hc = o["hybrid"], c["hybrid"]
    w = m["wages"]["models"]
    fc = m["forecast"]
    f = fc["mae_pp"]
    d = m["data"]
    agree = m["mapping"]["claude_vs_official"]
    prod = m["mapping"]["production_mapping"]
    return [
        ("n_roles", f"{d['sfw_roles']:,} job roles in {d['sfw_sectors']} sectors"),
        ("n_req", f"{d['role_skill_requirements']:,} role-skill requirements"),
        ("n_emerging", f"{d['ssg_emerging_skills_required']} skills flagged as emerging by SSG"),
        ("emerging_share", f"{pct(d['emerging_share_of_requirements'])} of all requirements"),
        ("off_n", f"{o['n']:,} roles that SingStat has coded"),
        ("off_top1", f"top-1 accuracy {pct(h['top1_5digit'])} (95% CI {pct(h['top1_5digit_ci95'][0])}–{pct(h['top1_5digit_ci95'][1])})"),
        ("off_top5", f"top-5 accuracy {pct(h['top5_5digit'])}"),
        ("off_major", f"major group right {pct(h['top1_1digit'])}"),
        ("off_tfidf", f"TF-IDF alone {pct(o['tfidf_word']['top1_5digit'])}"),
        ("off_embed", f"embeddings alone {pct(o['embed']['top1_5digit'])}"),
        ("off_majority", f"majority-class baseline {pct(o['majority_baseline_top1'])}"),
        ("cl_top1", f"{hc['top1_5digit'] * c['n']:.0f} of {c['n']} ({pct(hc['top1_5digit'])}) top-1"),
        ("agree", f"agreed with SingStat on {agree['agree']} of {agree['n_overlap']}"),
        ("ict_emerging", f"Infocomm Technology: {pct(m['sector']['highest_emerging_share']['emerging_share_of_requirements'])}"),
        ("ict_rate", f"PME vacancy rate of {m['sector']['highest_pme_vacancy_rate_2025']['pme_vacancy_rate_2025']:.1f}% in 2025"),
        ("wage_raw", f"+{w['raw']['pct_wage_per_10pp']:.1f}% (95% CI {w['raw']['pct_ci95_per_10pp'][0]:.1f} to {w['raw']['pct_ci95_per_10pp'][1]:.1f})"),
        ("wage_ctrl", f"+{w['plus_controls']['pct_wage_per_10pp']:.1f}% ({w['plus_controls']['pct_ci95_per_10pp'][0]:.1f} to {w['plus_controls']['pct_ci95_per_10pp'][1]:.1f})"),
        ("wage_within", f"+{w['within_submajor']['pct_wage_per_10pp']:.1f}% ({w['within_submajor']['pct_ci95_per_10pp'][0]:.1f} to {w['within_submajor']['pct_ci95_per_10pp'][1]:.1f})"),
        ("wage_n", f"{m['wages']['n_roles']:,} roles in {m['wages']['n_occupations']} occupations"),
        ("fc_scope", f"1–{fc['horizon_quarters']} quarters ahead, {fc['n_industries']} industries"),
        ("fc_naive", f"naive forecast MAE {f['naive']:.2f} pp"),
        ("fc_holt", f"damped Holt {f['holt_damped']:.2f} pp"),
        ("fc_mean4", f"mean of the last four quarters {f['mean_last4']:.2f} pp"),
        ("fc_snaive", f"seasonal naive {f['seasonal_naive']:.2f} pp"),
        ("mut", f"{mut['killed']}/{mut['total']} mutants killed"),
        ("mut_control", "a behaviour-preserving control mutant survives" if mut["control_survived"]
         else "control mutant was KILLED"),
        ("mut_n", f"applies {mut['total']} plausible bugs"),
        ("n_occ", f"{m['mapping']['n_ssoc_occupations']} five-digit occupations"),
        ("mapped", f"{pct(d['requirements_mapped_share'])} of requirements map"),
        ("direct", f"{m['sector']['direct_fit_sectors']} are direct"),
        ("prod_split", f"SingStat's code where one exists ({prod['official']:,}) and the "
                       f"{prod['method_for_unmapped']} prediction otherwise ({prod['predicted']:,})"),
    ]


# claims that must also appear in the brief
BRIEF = {"off_n", "off_top1", "off_top5", "agree", "ict_emerging", "ict_rate", "wage_raw", "wage_within", "fc_naive"}


def first_screen_claims(m: dict) -> list[tuple[str, str]]:
    """Numbers that must appear in the README above '## Headline results'."""
    o = m["mapping"]["reference_official"]
    w = m["wages"]["models"]
    d = m["data"]
    return [
        ("first_roles", f"{d['sfw_roles']:,} job roles in {d['sfw_sectors']} sectors"),
        ("first_top1", f"first for {pct(o['hybrid']['top1_5digit'])} of the {o['n']:,} roles SingStat has coded"),
        ("first_top5", f"top-5 {pct(o['hybrid']['top5_5digit'])}"),
        ("first_wage_raw", f"+{w['raw']['pct_wage_per_10pp']:.1f}% per 10 pp"),
        ("first_wage_within", f"+{w['within_submajor']['pct_wage_per_10pp']:.1f}% within SSOC sub-major groups"),
        ("first_labels", f"matcher's second test set ({m['mapping']['reference_claude']['n']} roles) was labelled by an AI assistant "
                         "with no human review"),
        ("first_fc", f"naive forecast (MAE {m['forecast']['mae_pp']['naive']:.2f} pp)"),
    ]


def pp(x: float) -> str:
    return f"{100 * x:+.1f} pp"


METHOD_NAMES = {
    "popularity": "global popularity", "sector_popularity": "sector popularity",
    "jaccard_knn": "Jaccard nearest roles", "idf_projection_knn": "IDF-weighted projection",
    "random_walk_rp3": "three-step random walk", "svd": "truncated SVD",
}


def _and(parts) -> str:
    parts = list(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def pooled(lp: dict, words: bool = True) -> str:
    """Difference between the two contenders over all splits, with its interval."""
    lo, hi = lp["model_minus_baseline_all_splits_ci95"]
    tail = f" over all {lp['n_splits']} splits" if words else ""
    return f"{100 * lp['model_minus_baseline_all_splits']:+.2f} pp ({100 * lo:.2f} to {100 * hi:.2f}){tail}"


def new_wage_claims(w: dict) -> list[tuple[str, str]]:
    """The pay regression on the June 2025 wage file, rebuilt from outputs/wages_june2025_release.json."""
    def gap(k: str) -> str:   # from the coefficients, so that nothing is rounded twice
        b, lo, hi = (100 * (math.exp(0.1 * x) - 1) for x in (w["models"][k]["coef"], *w["models"][k]["ci95"]))
        return f"{b:+.1f}% ({lo:.1f} to {hi:.1f})"
    return [
        ("w25_gaps", f"the gap is {gap('raw')} before controls, {gap('plus_controls')} with controls and "
                     f"{gap('within_submajor')} within sub-major groups"),
        ("w25_sample", f"Only {w['wage_titles_matching_ssoc2020']} of its {w['wage_titles']} titles match an SSOC 2020 title, "
                       f"so the sample falls to {w['n_roles']} roles in {w['n_occupations']} occupations"),
    ]


def graph_claims(gm: dict, pw: dict) -> list[tuple[str, str]]:
    """Role-skill graph numbers quoted in the README, rebuilt from outputs/graph_metrics.json."""
    g, t, c, lp, tr = gm["graph"], gm["transitions"], gm["communities"], gm["link_prediction"], gm["track_agreement"]
    h = {k: share(v["hits_at_10"], lp["held_out_edges"]) for k, v in lp["methods"].items()}
    nt = tr["roles_with_a_track_peer"]
    tm = {k: pct(v["top1_same_track"]) if k.startswith("random") else share(v["top1_same_track"], nt)
          for k, v in tr["methods"].items()}
    ds = gm["link_prediction_distinct_skill_sets"]
    dh = {k: share(v, ds["held_out_edges"]) for k, v in ds["hits_at_10"].items()}
    sens = gm["min_held_sensitivity"]
    pooled_out = lp["model_minus_baseline_all_splits_ci95"][0] > 0
    distinct_out = ds["model_minus_baseline_all_splits_ci95"][0] > 0
    off = lp["off_track_edges"]
    lo, hi = lp["model_minus_baseline_ci95"]
    return [
        ("g_size", f"{g['roles']:,} roles and {g['skills']:,} skills joined by {g['edges']:,} edges"),
        ("g_reach", f"{t['roles_with_a_reachable_role']:,} of {g['roles']:,} roles have at least one reachable role"),
        ("g_zero", f"for {t['top1_zero_additional_skills']:,} of them the closest role needs no additional skill, but "
                   f"{g['roles_with_an_identical_skill_set']} of those pairs have identical skill lists and "
                   f"{t['top1_zero_additional_but_a_higher_level']}, partly the same pairs, need a higher level in a shared skill"),
        ("g_cross", f"{t['top1_cross_sector']} closest roles are in another sector"),
        ("g_direction", f"{t['top1_direction']['down']} of the closest roles are more junior and {t['top1_direction']['up']} more senior"),
        ("g_comm", f"{c['communities']} communities against {c['sectors']} sectors (adjusted mutual information "
                   f"{c['ami_vs_sector']:.2f}; {c['across_seeds']['communities_min']}–{c['across_seeds']['communities_max']} "
                   f"communities over {c['across_seeds']['n_seeds']} seeds)"),
        ("g_whole", f"{c['sectors_kept_whole_90pct']} of {c['sectors']} sectors stay at least 90% inside one community"),
        ("g_mixed", f"{c['communities_mixing_3plus_sectors']} communities mix three or more sectors"),
        ("g_lp_n", f"{lp['held_out_edges']:,} held-out edges"),
        ("g_lp", f"Jaccard nearest roles {h['jaccard_knn']} (baseline), IDF-weighted projection {h['idf_projection_knn']}, "
                 f"three-step random walk {h['random_walk_rp3']}, truncated SVD {h['svd']}, sector popularity "
                 f"{h['sector_popularity']}, global popularity {h['popularity']}"),
        ("g_lp_diff", f"Best model minus best baseline: {pp(lp['model_minus_baseline_hits_at_10'])} "
                      f"(95% CI {100 * lo:.1f} to {100 * hi:.1f}), {lp['verdict']} on this split; "
                      f"{pooled(lp)}"),
        ("g_distinct", f"{g['roles_with_an_identical_skill_set']} of {g['roles']:,} roles have exactly the same skills as another role"),
        ("g_distinct_hits", f"({ds['roles']:,} roles): Jaccard {dh['jaccard_knn']}, IDF-weighted projection "
                            f"{dh['idf_projection_knn']}, random walk {dh['random_walk_rp3']}, SVD {dh['svd']}; best model "
                            f"minus best baseline over all {lp['n_splits']} splits {pooled(ds, False)}"),
        ("g_pooled_words", f"Over all splits together the interval {'excludes' if pooled_out else 'includes'} zero; "
                           f"without duplicate roles it {'does too' if distinct_out == pooled_out else 'does not'}."),
        ("g_sens", "With " + _and(f"{100 * r['min_share_of_target_held']:.0f}%" for r in sens) + " in place of half, the "
                   "closest role is on the same track for " + _and(share(r["top1_same_track"], nt) for r in sens) +
                   " of roles, but it is in another sector for " + _and(str(r["top1_cross_sector"]) for r in sens) + " roles"),
        ("g_best", f"The best model ({METHOD_NAMES[lp['best_model']]}) scored higher than the best baseline "
                   f"({METHOD_NAMES[lp['best_baseline']]}) in {lp['model_beats_baseline_in_splits']} of "
                   f"{lp['n_splits']} splits, " + ("but the gap is small and its 95% interval on the first split "
                                                   "includes zero" if lo <= 0 <= hi else
                                                   "and its 95% interval on the first split excludes zero")),
        ("g_off", f"{off['n']} held-out edges ({pct(off['share_of_held_out'])})"),
        ("g_off_hits", f"{share(off['hits_at_10']['jaccard_knn'], off['n'])} of them in its top 10 and the IDF-weighted projection "
                       f"{share(off['hits_at_10']['idf_projection_knn'], off['n'])}"),
        ("g_track", f"same track for {tm['fewest_additional_skills']} of roles by fewest additional skills, "
                    f"{tm['jaccard']} by plain Jaccard and {tm['idf_weighted_jaccard']} by IDF-weighted Jaccard, "
                    f"against {tm['random_role_same_sector']} for a random role in the same sector "
                    f"({nt:,} roles that share a track with another role)"),
        ("g_power", f"{pw['n_per_arm']:,} users per arm"),
    ]


def community_claims(out: Path, min_roles: int = 20) -> list[tuple[str, str]]:
    """The communities in which no sector has a majority, rebuilt from outputs/skill_communities.csv."""
    groups = []
    for r in _rows(out / "skill_communities.csv"):
        if float(r["largest_sector_share"]) < 0.5:
            parts = [p.rsplit(" (", 1) for p in r["sector_counts"].split("; ")]
            groups.append(" + ".join(name for name, n in parts if int(n.rstrip(")")) >= min_roles))
    return [("g_mixed_sectors", f"In {len(groups)} communities no sector has a majority; their sectors with at least "
                                f"{min_roles} roles each are " + "; ".join(groups) + ".")]


def first_screen_graph_claims(gm: dict) -> list[tuple[str, str]]:
    lp = gm["link_prediction"]
    h = {k: pct(v["hits_at_10"]) for k, v in lp["methods"].items()}
    ds, tr = gm["link_prediction_distinct_skill_sets"], gm["track_agreement"]
    d = {k: share(v, ds["held_out_edges"]) for k, v in ds["hits_at_10"].items()}
    tm = {k: share(tr["methods"][k]["top1_same_track"], tr["roles_with_a_track_peer"])
          for k in ("fewest_additional_skills", "jaccard")}
    return [
        ("first_graph", f"({h['jaccard_knn']} against {h['idf_projection_knn']} of held-out requirements in the top 10; "
                        f"{d['jaccard_knn']} against {d['idf_projection_knn']} when roles with identical skill lists are counted once)"),
        ("first_track", f"same published career track for {tm['fewest_additional_skills']} of roles, less often than plain "
                        f"Jaccard similarity ({tm['jaccard']})"),
    ]


def design_claims(pw: dict) -> list[tuple[str, str]]:
    """Figures quoted in docs/experiment_design.md, rebuilt from outputs/experiment_power.json."""
    a = pw["assumptions"]
    out = [
        ("d_n", f"{pw['n_per_arm']:,} users per arm ({pw['n_total']:,} in total)"),
        ("d_rates", f"p₁ = {a['baseline_rate']:.2f} and p₂ = {a['target_rate']:.2f}"),
        ("d_weeks", f"{a['weekly_eligible_users']:,} eligible users per week that is {pw['weeks_at_assumed_traffic']} weeks"),
        ("d_mde", f"to {pw['mde_pp_if_half_the_sample']:.2f} pp"),
        ("d_deff", f"{a['cluster_size']} users per employer and an intra-cluster correlation of {a['icc']:.2f} the "
                   f"design effect is {pw['design_effect']:.2f}"),
        ("d_cluster", f"{pw['n_per_arm_cluster_randomised']:,} users per arm in {pw['clusters_per_arm']:,} employers per arm"),
    ]
    out += [(f"d_grid_{i}", f"| {100 * r['baseline']:.0f}% | {100 * r['relative_lift']:.0f}% | {r['n_per_arm']:,} |")
            for i, r in enumerate(pw["sensitivity"])]
    return out


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def brief_csv_claims(m: dict, out: Path) -> list[tuple[str, str]]:
    """The brief's key points 1-4, rebuilt from the committed indicator CSVs."""
    dem = {r["sector"]: r for r in _rows(out / "sector_demand.csv")}
    prof = {r["sector"]: r for r in _rows(out / "sector_skill_profile.csv")}
    em = _rows(out / "emerging_skills.csv")

    def n(x: str) -> int:
        return int(round(float(x)))

    ict, ec, be = dem["Infocomm Technology"], dem["Early Childhood"], dem["Built Environment"]
    v25, pme25 = n(be["vacancies_2025"]), n(be["pme_vacancies_2025"])
    v19 = int(round(v25 / (1 + float(be["vacancy_growth_2019_2025_pct"]) / 100) / 100) * 100)
    s = [n(r["sectors"]) for r in em[:4]]
    pair = " and ".join(sorted(r["unique_skill"] for r in em[2:4]))
    tail = f"{pair} in {s[2]} each" if s[2] == s[3] else f"{em[2]['unique_skill']} in {s[2]}"
    return [
        ("brief_ict_pme", f"with {n(ict['pme_vacancies_2025']):,} PME vacancies"),
        ("brief_pa", f"{ec['mom_industry'].capitalize()} had {n(ec['pme_vacancies_2025']):,} PME vacancies in "
                     f"2025 (rate {float(ec['pme_vacancy_rate_2025']):.1f}%)"),
        ("brief_ec_emerging", f"only {pct(float(prof['Early Childhood']['emerging_share_of_requirements']))} "
                              "of its requirements are emerging skills"),
        ("brief_construction", f"vacancies rose from {v19:,} (2019) to {v25:,} (2025), and "
                               f"{v25 - pme25:,} of the 2025 vacancies were non-PME"),
        ("brief_cross", f"{em[0]['unique_skill']} appears in {s[0]} of the {m['data']['sfw_sectors']} sectors, "
                        f"{em[1]['unique_skill']} in {s[1]}, and {tail}"),
    ]


def test_count_claim(n_unit: int, n_data: int) -> tuple[str, str]:
    return ("tests", f"{n_unit + n_data} tests ({n_unit} unit tests on hand-computed inputs, {n_data} on the real data)")


test_count_claim.__test__ = False  # not a pytest test


def collect_test_counts() -> tuple[int, int]:
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        "tests/unit", "tests/data"], cwd=ROOT, capture_output=True, text=True)
    ids = [ln for ln in r.stdout.splitlines() if "::" in ln]
    if r.returncode != 0 or not ids:
        raise SystemExit("pytest --collect-only failed:\n" + r.stdout + r.stderr)
    norm = [i.replace("\\", "/") for i in ids]
    return sum(i.startswith("tests/unit/") for i in norm), sum(i.startswith("tests/data/") for i in norm)


def check(text: str, m: dict, mut: dict, where: str, only: set | None = None, items=None) -> list[str]:
    flat = ws(text)
    items = claims(m, mut) if items is None else items
    return [f"{where}: missing or changed [{k}] '{s}'" for k, s in items
            if (only is None or k in only) and ws(s) not in flat]


def main() -> int:
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    mut = json.loads((ROOT / "outputs" / "mutation_report.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    brief = (ROOT / "brief" / "jobs_skills_insights_brief.md").read_text(encoding="utf-8")
    head = readme.split("## Headline results", 1)[0]
    gm = json.loads((ROOT / "outputs" / "graph_metrics.json").read_text(encoding="utf-8"))
    pw = json.loads((ROOT / "outputs" / "experiment_power.json").read_text(encoding="utf-8"))
    w25 = json.loads((ROOT / "outputs" / "wages_june2025_release.json").read_text(encoding="utf-8"))
    design = (ROOT / "docs" / "experiment_design.md").read_text(encoding="utf-8")
    tests = [test_count_claim(*collect_test_counts())]
    groups = [
        (readme, "README.md", None, claims(m, mut)),
        (head, "README.md first screen", None, first_screen_claims(m)),
        (readme, "README.md", None, tests),
        (brief, "brief", BRIEF, claims(m, mut)),
        (brief, "brief", None, brief_csv_claims(m, ROOT / "outputs")),
        (readme, "README.md", None, graph_claims(gm, pw)),
        (readme, "README.md", None, new_wage_claims(w25)),
        (readme, "README.md", None, community_claims(ROOT / "outputs")),
        (head, "README.md first screen", None, first_screen_graph_claims(gm)),
        (design, "docs/experiment_design.md", None, design_claims(pw)),
    ]
    errs, total = [], 0
    for text, where, only, items in groups:
        errs += check(text, m, mut, where, only, items)
        total += len(items) if only is None else len(only)
    for e in errs:
        print(e)
    print(f"{total} README and brief claims checked, {len(errs)} problems")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
