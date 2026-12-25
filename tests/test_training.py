import numpy as np
import pandas as pd

from busclf.stats import (bootstrap_interval, compare_runs, metrics_at_threshold,
                          threshold_for_sensitivity)
from busclf.train import (FINAL_CONFIG, load_model, model_path, predict_proba,
                          run_configuration, make_config, train_model)


def test_training_is_deterministic(synthetic_table):
    config = make_config({**FINAL_CONFIG, "image_size": 32, "mixup_alpha": 0.2})
    train, val = synthetic_table.iloc[:32], synthetic_table.iloc[32:]
    _, first = train_model(config, 7, train, val, num_epochs=2)
    _, second = train_model(config, 7, train, val, num_epochs=2)
    pd.testing.assert_frame_equal(first, second)


def test_run_configuration_saves_a_loadable_model(synthetic_table, tmp_path):
    train, val = synthetic_table.iloc[:32], synthetic_table.iloc[32:]
    changes = {**FINAL_CONFIG, "image_size": 32, "crop_margin": 0.25}
    result = run_configuration("tiny", changes, 1000, train, val, num_epochs=3,
                               output_dir=tmp_path)
    assert result["parameters"] == 37_754
    assert (tmp_path / "history_tiny_s1000.csv").exists()
    assert (tmp_path / "predictions_val_tiny_s1000.csv").exists()

    model, config = load_model(model_path("tiny", 1000, tmp_path))
    probabilities = predict_proba(model, val, config)
    saved = pd.read_csv(tmp_path / "predictions_val_tiny_s1000.csv")["p"].values
    np.testing.assert_allclose(probabilities, saved, atol=1e-6)


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1)
    threshold = threshold_for_sensitivity(y, p, 0.9)
    assert metrics_at_threshold(y, p, threshold)["sensitivity"] >= 0.9


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"group": np.repeat(np.arange(100), 2),
                          "y": np.repeat(rng.integers(0, 2, 100), 2)})
    table["p"] = np.clip(table["y"] * 0.4 + rng.random(len(table)) * 0.6, 0, 1)
    low, high = bootstrap_interval(table, lambda t: t["p"].mean(), n_repeats=300)
    assert low <= table["p"].mean() <= high


def test_compare_runs_detects_a_clear_difference():
    result = compare_runs([0.85, 0.86, 0.84, 0.85], [0.75, 0.76, 0.74, 0.75])
    assert result["ci_low"] > 0 and result["p_value"] < 0.01
