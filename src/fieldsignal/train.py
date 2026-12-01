"""Command-line entry point for the end-to-end FieldSignal experiment."""
import argparse
import logging

from fieldsignal.config import DEFAULT_CONFIG
from fieldsignal.data_simulation import generate_survey_population
from fieldsignal.evaluate import run_cross_validated_evaluation, save_artifacts
from fieldsignal.propensity import estimate_stabilized_ipw


def main():
    parser = argparse.ArgumentParser(description="Run the FieldSignal simulation experiment.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument("--splits", type=int, default=DEFAULT_CONFIG.n_splits)
    parser.add_argument("--output-dir", default=str(DEFAULT_CONFIG.output_dir))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    log = logging.getLogger("fieldsignal")
    log.info("Generating semi-synthetic agricultural population...")
    population = generate_survey_population(seed=args.seed)
    n_respondents = int(population["Responded"].sum())
    log.info(
        "Population=%d | respondents=%d (%.1f%%)",
        len(population), n_respondents, 100 * population["Responded"].mean()
    )

    log.info("Estimating cross-fitted response propensities and IPW...")
    weights, diagnostics, _ = estimate_stabilized_ipw(population, seed=args.seed)
    log.info(
        "ESS=%.1f/%d (ratio=%.3f); max |SMD| %.3f -> %.3f",
        diagnostics.effective_sample_size, diagnostics.respondent_count,
        diagnostics.ess_ratio, diagnostics.max_abs_smd_before,
        diagnostics.max_abs_smd_after,
    )

    log.info("Running %d-fold evaluation...", args.splits)
    summary, extras = run_cross_validated_evaluation(
        population, weights, n_splits=args.splits, seed=args.seed
    )
    print("\nCross-validated metrics (mean and standard deviation):")
    print(summary.to_string())
    save_artifacts(summary, diagnostics, extras, weights, args.output_dir)
    log.info("Artifacts saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
