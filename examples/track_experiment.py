"""Example: Simulate training a model and track it with mltracker.

Run from the repo root:
    python examples/track_experiment.py

Then start the dashboard:
    python -m mltracker.cli
    open http://127.0.0.1:5000
"""
import logging
import math
import random
import tempfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

import mltracker

# ── Experiment 1: Logistic Regression ────────────────────────────────
print("\n--- Run 1: Logistic Regression ---")
with mltracker.start_run(experiment="classification", run_name="logistic_regression") as run:
    run.log_param("model", "logistic_regression")
    run.log_param("learning_rate", 0.01)
    run.log_param("max_iter", 100)
    run.log_param("solver", "lbfgs")

    # Simulate training over epochs
    for epoch in range(20):
        loss = 0.9 * math.exp(-0.15 * epoch) + random.uniform(-0.02, 0.02)
        accuracy = 1 - loss * 0.85
        run.log_metric("train_loss", round(loss, 4), step=epoch)
        run.log_metric("train_accuracy", round(accuracy, 4), step=epoch)

    # Save a fake model artifact
    model_path = Path(tempfile.mktemp(suffix=".pkl"))
    model_path.write_bytes(b"fake model weights for demo")
    mltracker.log_artifact(str(model_path))

print(f"  >Run ID: {run.run_id}")
print(f"  >Final loss: {run.latest_metric('train_loss')}")
print(f"  >Final accuracy: {run.latest_metric('train_accuracy')}")

# ── Experiment 2: Random Forest ───────────────────────────────────────
print("\n--- Run 2: Random Forest ---")
with mltracker.start_run(experiment="classification", run_name="random_forest") as run:
    run.log_param("model", "random_forest")
    run.log_param("n_estimators", 200)
    run.log_param("max_depth", 10)
    run.log_param("min_samples_split", 5)

    for epoch in range(20):
        loss = 0.7 * math.exp(-0.2 * epoch) + random.uniform(-0.01, 0.01)
        accuracy = 1 - loss * 0.75
        run.log_metric("train_loss", round(loss, 4), step=epoch)
        run.log_metric("train_accuracy", round(accuracy, 4), step=epoch)

print(f"  >Run ID: {run.run_id}")
print(f"  >Final loss: {run.latest_metric('train_loss')}")
print(f"  >Final accuracy: {run.latest_metric('train_accuracy')}")

# ── Experiment 3: Neural Network ──────────────────────────────────────
print("\n--- Run 3: Neural Network ---")
with mltracker.start_run(
    experiment="deep_learning",
    run_name="mlp_v1",
    tags={"framework": "pytorch", "dataset": "mnist"},
) as run:
    run.log_param("model", "MLP")
    run.log_param("hidden_layers", 3)
    run.log_param("hidden_size", 256)
    run.log_param("learning_rate", 0.001)
    run.log_param("batch_size", 64)
    run.log_param("epochs", 30)

    for epoch in range(30):
        train_loss = 2.3 * math.exp(-0.12 * epoch) + random.uniform(-0.05, 0.05)
        val_loss = train_loss + random.uniform(0.05, 0.15)
        accuracy = min(0.99, 1 - train_loss * 0.4)
        run.log_metric("train_loss", round(train_loss, 4), step=epoch)
        run.log_metric("val_loss", round(val_loss, 4), step=epoch)
        run.log_metric("accuracy", round(accuracy, 4), step=epoch)

print(f"  >Run ID: {run.run_id}")
print(f"  >Final accuracy: {run.latest_metric('accuracy')}")

# ── Summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("All runs complete. Start the dashboard to explore:")
print("  python -m mltracker.cli")
print("  open http://127.0.0.1:5000")
print("=" * 50)
