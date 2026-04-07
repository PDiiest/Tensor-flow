#!/usr/bin/env python3
"""
Bearing health classification + simple prognostics pipeline.

This script can:
1) Load industrial-like bearing sensor data (CSV).
2) Train an ML classifier to classify healthy vs unhealthy bearings.
3) Produce simple machine prognostic signals by tracking risk trend over time.
4) Generate demo/synthetic data if you do not yet have plant data.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split


EXPECTED_META_COLUMNS = {"bearing_id", "timestamp", "label"}


@dataclass
class TrainArtifacts:
    model: RandomForestClassifier
    feature_columns: List[str]
    threshold: float = 0.7


def generate_demo_data(rows: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Create synthetic bearing sensor data with degradation behavior."""
    rng = np.random.default_rng(seed)

    bearing_ids = [f"BRG-{i:03d}" for i in range(1, 21)]
    data = []

    for bearing_id in bearing_ids:
        age = rng.uniform(0, 1)
        degradation_rate = rng.uniform(0.002, 0.01)
        for t in range(rows // len(bearing_ids)):
            age += degradation_rate + rng.normal(0, 0.003)
            age = max(age, 0)

            rms = 1.0 + age * 4.0 + rng.normal(0, 0.2)
            kurtosis = 2.5 + age * 3.0 + rng.normal(0, 0.3)
            crest_factor = 1.5 + age * 1.8 + rng.normal(0, 0.15)
            temperature_c = 45 + age * 35 + rng.normal(0, 1.5)
            acoustic_db = 60 + age * 20 + rng.normal(0, 1.2)

            score = 0.4 * rms + 0.25 * kurtosis + 0.15 * crest_factor + 0.2 * (temperature_c / 10)
            label = int(score > 5.8)

            data.append(
                {
                    "bearing_id": bearing_id,
                    "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(hours=t),
                    "rms": rms,
                    "kurtosis": kurtosis,
                    "crest_factor": crest_factor,
                    "temperature_c": temperature_c,
                    "acoustic_db": acoustic_db,
                    "label": label,
                }
            )

    return pd.DataFrame(data)


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def validate_dataframe(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    missing = [c for c in EXPECTED_META_COLUMNS if c not in df.columns]
    feature_columns = [c for c in df.columns if c not in EXPECTED_META_COLUMNS]
    return missing, feature_columns


def train_classifier(df: pd.DataFrame, feature_columns: List[str], random_state: int = 7) -> TrainArtifacts:
    X = df[feature_columns]
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["healthy", "unhealthy"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    return TrainArtifacts(model=model, feature_columns=feature_columns)


def prognostic_report(df: pd.DataFrame, artifacts: TrainArtifacts) -> pd.DataFrame:
    """Generate a simple prognostic trend per bearing.

    Method:
    - Compute unhealthy probability at each timestamp.
    - Fit linear trend (probability over time index).
    - Estimate time-to-threshold crossing based on trend.
    """
    work = df.copy()
    work["unhealthy_risk"] = artifacts.model.predict_proba(work[artifacts.feature_columns])[:, 1]
    work = work.sort_values(["bearing_id", "timestamp"])

    rows = []
    for bearing_id, grp in work.groupby("bearing_id"):
        grp = grp.dropna(subset=["timestamp"]).copy()
        if grp.empty:
            continue

        grp["t_idx"] = np.arange(len(grp), dtype=float)
        x = grp[["t_idx"]].values
        y = grp["unhealthy_risk"].values

        lr = LinearRegression()
        lr.fit(x, y)

        slope = float(lr.coef_[0])
        current_risk = float(y[-1])

        if slope > 1e-9:
            remaining_steps = max((artifacts.threshold - current_risk) / slope, 0.0)
        else:
            remaining_steps = np.inf

        status = "AT_RISK" if current_risk >= artifacts.threshold else "MONITOR"

        rows.append(
            {
                "bearing_id": bearing_id,
                "current_unhealthy_risk": round(current_risk, 4),
                "risk_slope_per_step": round(slope, 6),
                "estimated_steps_to_threshold": None if np.isinf(remaining_steps) else round(remaining_steps, 2),
                "status": status,
            }
        )

    report = pd.DataFrame(rows).sort_values("current_unhealthy_risk", ascending=False)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bearing health classification + prognostic trend")
    parser.add_argument("--input-csv", type=Path, default=None, help="Path to plant/industrial CSV data")
    parser.add_argument("--demo", action="store_true", help="Use synthetic demo data")
    parser.add_argument("--output-report", type=Path, default=Path("bearing_prognostic_report.csv"))
    parser.add_argument("--save-demo", type=Path, default=None, help="Save generated demo data to CSV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.demo:
        df = generate_demo_data()
        if args.save_demo:
            df.to_csv(args.save_demo, index=False)
            print(f"Saved demo data to: {args.save_demo}")
    elif args.input_csv:
        df = load_data(args.input_csv)
    else:
        raise SystemExit("Please provide --input-csv <file> or use --demo")

    missing, feature_columns = validate_dataframe(df)
    if missing:
        raise SystemExit(
            f"Input data missing required columns: {missing}. Required: bearing_id,timestamp,label + sensor features"
        )
    if not feature_columns:
        raise SystemExit("No feature columns found. Add sensor columns (e.g., rms, kurtosis, temperature_c).")

    artifacts = train_classifier(df, feature_columns)
    report = prognostic_report(df, artifacts)
    report.to_csv(args.output_report, index=False)

    print("\n=== Prognostic summary (top 10) ===")
    print(report.head(10).to_string(index=False))
    print(f"\nSaved prognostic report to: {args.output_report}")


if __name__ == "__main__":
    main()
