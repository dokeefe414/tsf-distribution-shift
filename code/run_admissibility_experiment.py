"""Controlled admissibility pilot: exact feasible windows vs local off-tangent inputs.

Execute: python code/run_admissibility_experiment.py --seeds 12
Only NumPy/Matplotlib. Outputs are generated under reports/admissibility_experiment/.
No claim that orthogonal noise is globally unreachable is made.
"""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controlled_ode_framework import (
    fit_linear_forecaster, make_windows, sample_regular, simulate,
)
from admissibility_geometry import (
    AdmissibilityConfig, sample_window, local_geometry,
    tangent_distance, off_tangent_direction,
    fit_polynomial, polynomial_predict, polynomial_gradient,
    linear_predict, linear_gradient,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "admissibility_experiment"


def save_table(path, records):
    if not records:
        raise ValueError("empty results")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def train_models(cfg: AdmissibilityConfig):
    """One training control realization; target time strictly before switch."""
    _, series = sample_regular(simulate(cfg.dynamics, onset=cfg.onset),
                               interval=cfg.interval)
    times = np.arange(len(series)) * cfg.interval
    features, targets = make_windows(series, window=cfg.window)
    mask = times[cfg.window:] < cfg.dynamics.phase_time - 2.0
    if mask.sum() < 2 * cfg.window + 5:
        raise ValueError("too few pre-regime training examples")
    return {
        "linear": fit_linear_forecaster(features[mask], targets[mask]),
        "quadratic": fit_polynomial(features[mask], targets[mask]),
    }, int(mask.sum())


def run(seeds=12, control=0.03, parameter=-0.02, near_fraction=0.1,
        output=OUT):
    cfg = AdmissibilityConfig()
    if seeds < 3 or not 0 < near_fraction < 1:
        raise ValueError("require at least three independent seeds and 0<near_fraction<1")
    if not np.isfinite([control, parameter]).all():
        raise ValueError("finite interventions required")
    if abs(control) > cfg.control_bound or abs(parameter) > cfg.parameter_bound:
        raise ValueError("interventions exceed admissible family bounds")

    models, training_count = train_models(cfg)
    records = []
    for seed in range(3000, 3000 + seeds):
        baseline, y0 = sample_window(cfg, seed=seed)
        feasible, y1 = sample_window(
            cfg, seed=seed, control_offset=control, parameter_offset=parameter
        )
        geo = local_geometry(cfg, seed=seed)
        np.testing.assert_allclose(baseline, geo["window"], atol=1e-10)
        true_change = y1 - y0
        feasible_delta = feasible - baseline
        size = float(np.linalg.norm(feasible_delta))
        if size < 1e-12:
            raise ArithmeticError("intervention produced no measurable history change")
        unit_admissible = feasible_delta / size
        off_unit = off_tangent_direction(geo)
        # Matched Euclidean size, but an off-TANGENT input is not proven
        # globally infeasible for the nonlinear reachable family.
        off_window = baseline + size * off_unit
        near_window = baseline + size * near_fraction * off_unit
        for name, coefficients in models.items():
            predict = (
                (lambda w: linear_predict(w, coefficients)) if name == "linear"
                else (lambda w: polynomial_predict(w, coefficients))
            )
            grad = (
                linear_gradient(baseline, coefficients) if name == "linear"
                else polynomial_gradient(baseline, coefficients)
            )
            p0, p_feasible = predict(baseline), predict(feasible)
            p_off, p_near = predict(off_window), predict(near_window)
            tangent_grad = float(np.linalg.norm(geo["projection"] @ grad))
            normal_grad = float(np.linalg.norm(grad - geo["projection"] @ grad))
            records.append({
                "seed": seed, "model": name,
                "generator_jacobian": geo["generator_jacobian_at_target"],
                "local_jacobian_sign": "negative" if geo["generator_jacobian_at_target"] < 0 else "nonnegative",
                "feasible_control_offset": control,
                "feasible_parameter_offset": parameter,
                "feasible_input_shift_norm": size,
                "feasible_tangent_distance": tangent_distance(feasible, geo),
                "near_off_tangent_distance": tangent_distance(near_window, geo),
                "matched_off_tangent_distance": tangent_distance(off_window, geo),
                "clean_abs_forecast_error": abs(p0-y0),
                "feasible_abs_forecast_error": abs(p_feasible-y1),
                "generator_target_response": true_change,
                "forecaster_feasible_response": p_feasible-p0,
                "feasible_response_mismatch": abs((p_feasible-p0)-true_change),
                "near_off_tangent_abs_response": abs(p_near-p0),
                "matched_off_tangent_abs_response": abs(p_off-p0),
                "local_feasible_directional_jacobian": float(grad @ unit_admissible),
                "local_off_tangent_directional_jacobian": float(grad @ off_unit),
                "tangent_gradient_norm": tangent_grad,
                "normal_gradient_norm": normal_grad,
            })
    output.mkdir(parents=True, exist_ok=True)
    save_table(output / "per_seed.csv", records)
    summary = []
    keys = [
        "clean_abs_forecast_error", "feasible_abs_forecast_error",
        "feasible_response_mismatch", "feasible_tangent_distance",
        "near_off_tangent_distance", "matched_off_tangent_distance",
        "near_off_tangent_abs_response", "matched_off_tangent_abs_response",
        "tangent_gradient_norm", "normal_gradient_norm",
    ]
    for name in models:
        subset = [r for r in records if r["model"] == name]
        summary.append({
            "model": name, "seeds": seeds,
            **{f"mean_{k}": float(np.mean([r[k] for r in subset])) for k in keys}
        })
    save_table(output / "summary.csv", summary)

    # Generator and F have different output types: compare only matched
    # next values or intervention responses. Off-tangent windows have
    # NO defined physical target and hence NO off-tangent forecast RMSE.
    plot, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = [r["model"] for r in summary]
    axes[0].bar(np.arange(len(summary)) - .17,
        [r["mean_feasible_response_mismatch"] for r in summary], width=.34,
        label="Paired response mismatch")
    axes[0].bar(np.arange(len(summary)) + .17,
        [r["mean_clean_abs_forecast_error"] for r in summary], width=.34,
        label="Clean forecast absolute error")
    axes[0].set_xticks(np.arange(len(summary)), labels)
    axes[0].set(title="Errors on generator-defined targets", ylabel="State units")
    axes[0].legend(fontsize=8)

    for r in summary:
        axes[1].scatter(
            r["mean_matched_off_tangent_distance"],
            r["mean_matched_off_tangent_abs_response"],
            label=r["model"], s=70
        )
    axes[1].set(xlabel="Distance from local tangent approximation",
                ylabel="Absolute model response (no truth label)",
                title="Matched-size off-tangent input response")
    axes[1].legend(fontsize=8)
    plot.tight_layout()
    plot.savefig(output / "admissibility_pilot.png", dpi=160)
    plt.close(plot)

    configuration = asdict(cfg)
    configuration.update({
        "training_target_count": training_count,
        "training_control_seed": cfg.dynamics.seed,
        "evaluation_seed_start": 3000,
        "evaluation_seed_end_inclusive": 3000 + seeds - 1,
        "feasible_intervention": {"control": control, "parameter": parameter},
        "near_fraction_of_feasible_shift": near_fraction,
        "interpretation": (
            "Exact feasible windows come from bounded intervention family. "
            "Off-tangent residuals are to a local affine approximation, "
            "not certified distances to globally reachable windows. "
            "No ground truth next value exists for synthetic off-tangent windows."
        )
    })
    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records)} rows; training targets {training_count}; evaluation seeds {seeds}")
    print("Outputs:", output)
    for entry in summary:
        print(f"{entry['model']}: paired mismatch "
              f"{entry['mean_feasible_response_mismatch']:.6g}, "
              f"matched off-tangent response "
              f"{entry['mean_matched_off_tangent_abs_response']:.6g}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--control", type=float, default=0.03)
    parser.add_argument("--parameter", type=float, default=-0.02)
    parser.add_argument("--near-fraction", type=float, default=0.1)
    args = parser.parse_args()
    run(seeds=args.seeds, control=args.control,
        parameter=args.parameter, near_fraction=args.near_fraction)


if __name__ == "__main__":
    main()
