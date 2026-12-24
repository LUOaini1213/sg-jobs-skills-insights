"""Re-run whatever the reachable sources allow and require byte-identical outputs.

Government sites differ in whether they accept connections from cloud CI runners, and publishers
replace files, so this script checks which raw files are the releases recorded in
data/sources.json and regenerates only the outputs that depend on them:
  Skills Framework files            -> outputs/sector_skill_profile.csv, the role-skill graph outputs
                                       and the experiment sample-size figures
  + MOM (data.gov.sg) tables        -> sector_demand, skill_demand_index, emerging_skills, forecast
  + SingStat SSOC files             -> TF-IDF matcher scores and mapping
  + MOM wage table                  -> full TF-IDF pipeline, including the pay regression
Prints what was and was not reproduced; exits 1 on any difference or if the Skills Framework
files are missing, and 3 if they are a newer release (then nothing can be compared).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jsi import evaluate_mapping, fetch, graph_eval, indicators, load, pipeline, power, ssoc  # noqa: E402

SFW = [load.SFW, load.UNIQUE, load.TSCMAP]
MOM = [load.VAC_N, load.VAC_RATE, load.VAC_RATE_Q]
SSOC = [ssoc.DEFS, ssoc.ALPHA]
WAGES = [load.WAGES]
GRAPH = [f"outputs/{f}" for f in ("graph_metrics.json", "role_transitions.csv", "skill_adjacency.csv",
                                  "skill_communities.csv", "link_prediction.csv", "experiment_power.json")]


def have(paths) -> bool:
    return all(fetch.is_recorded(p) for p in paths)


def main() -> int:
    if not have(SFW):
        changed = all(p.exists() for p in SFW)
        print("Skills Framework files " + ("are a newer release" if changed else "unavailable") + "; nothing to reproduce")
        return 3 if changed else 1
    for p in MOM + SSOC + WAGES:
        if not have([p]):
            print(("changed since data/sources.json: " if p.exists() else "unavailable: ") + p.name)
    if have(SFW + MOM + SSOC + WAGES):
        pipeline.run(embed=False)
        files = ["outputs/"]
        print("reproduced: full TF-IDF pipeline")
    elif have(SFW + MOM):
        pipeline.run(embed=False, indicators_only=True)
        files = [f"outputs/{f}" for f in ("sector_skill_profile.csv", "sector_demand.csv", "skill_demand_index.csv",
                                          "emerging_skills.csv", "forecast_mae_ci.csv")] + GRAPH
        if have(SSOC):
            evaluate_mapping.main([])
            files += ["outputs/mapping_eval_tfidf.json", "outputs/role_to_ssoc_tfidf.csv"]
            print("reproduced: indicators + forecast + role-skill graph + TF-IDF mapping; NOT reproduced here: wages")
        else:
            print("reproduced: indicators + forecast + role-skill graph; NOT reproduced here: SSOC mapping, wages")
    else:
        indicators.sector_skill_profile().round(4).to_csv(ROOT / "outputs" / "sector_skill_profile.csv", index=False, lineterminator="\n")
        graph_eval.run()
        power.run()
        files = ["outputs/sector_skill_profile.csv"] + GRAPH
        print("reproduced: sector skill profiles + role-skill graph; NOT reproduced here: MOM-based indicators, forecast, SSOC mapping, wages")
    r = subprocess.run(["git", "diff", "--stat", "--exit-code", "--", *files], cwd=ROOT)
    print("identical to committed outputs" if r.returncode == 0 else "DIFFERS from committed outputs")
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
