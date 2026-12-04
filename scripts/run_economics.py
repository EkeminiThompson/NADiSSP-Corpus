#!/usr/bin/env python
"""Monte-Carlo TCO/NPV (Table 4.9). The incident reduction is tied to the AUPRC measured by scripts/evaluate.py."""
import argparse
import json
import numpy as np
import _boot  # noqa: F401
from src.config import add_common_args, load_config, resolve_path
from src.evaluation.economic import run_monte_carlo, sensitivity
from src.pipeline import dump

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--auprc", type=float, default=None, help="override; default: mean target-test AUPRC from evaluation.json")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    res = resolve_path(cfg, "results_dir")
    auprc = a.auprc
    model_input = None

    evaluation_path = res / "evaluation.json"
    if evaluation_path.exists():
        ev = json.load(open(evaluation_path))
        if "summary" in ev:
            model_input = ev["summary"]["full_nadip"]["target"]["auprc"]
            if auprc is None and cfg["economics"].get("lambda_nadip_override") is None:
                auprc = float(model_input["mean"])
        elif "full_nadip" in ev:
            legacy = ev["full_nadip"]
            scores = legacy.get("by_domain", {}).get("target", legacy.get("overall", {}))
            if auprc is None and cfg["economics"].get("lambda_nadip_override") is None:
                auprc = float(scores["auprc"])
    if auprc is None and cfg["economics"].get("lambda_nadip_override") is None:
        raise FileNotFoundError("No evaluation.json with target-domain AUPRC found. Run scripts/evaluate.py first.")

    s = run_monte_carlo(cfg["economics"], auprc, cfg["seed"], out_dir=res)
    s["sensitivity_npv_musd"] = sensitivity(cfg["economics"], seed=cfg["seed"])
    s["model_performance_input"] = model_input
    if model_input and model_input.get("n", 0) > 1:
        lo = float(np.clip(model_input["ci95_low"], 0.0, 1.0))
        hi = float(np.clip(model_input["ci95_high"], 0.0, 1.0))
        if np.isfinite(lo) and np.isfinite(hi):
            s["model_performance_npv_sensitivity"] = {
                "target_auprc_ci95_low": run_monte_carlo(cfg["economics"], lo, cfg["seed"], save_runs=False)["delta"]["npv_musd"],
                "target_auprc_ci95_high": run_monte_carlo(cfg["economics"], hi, cfg["seed"], save_runs=False)["delta"]["npv_musd"],
            }
    dump(s, res / "economics_summary.json")
    d = s["delta"]
    print(f"incident model: {s['incident_model']['how']}  -> lambda_NADIP={s['incident_model']['lambda_nadip']:.2f}")
    print(f"reactive TCO USD {s['reactive']['annual_tco_musd']['mean']:.1f}M/yr, NADIP USD {s['nadip']['annual_tco_musd']['mean']:.1f}M/yr "
          f"({d['pct_tco_reduction']:.1f}% lower); 5-yr NPV USD {d['npv_musd']['mean']:.1f}M +/- {d['npv_musd']['sd']:.1f}M "
          f"(deployment capex included: USD {cfg['economics']['deployment_capex_musd']}M)")
