# Bearing Health Classification & Prognostics

This project provides a practical ML starter pipeline for **industrial bearing condition monitoring**.

It performs:
- **Classification**: healthy vs unhealthy bearing state.
- **Simple prognostics**: trend-based estimate for when a bearing may cross a risk threshold.

## Data format

Input should be a CSV with at least these columns:
- `bearing_id` (string)
- `timestamp` (datetime-like)
- `label` (`0` healthy, `1` unhealthy)
- Sensor feature columns (examples: `rms`, `kurtosis`, `crest_factor`, `temperature_c`, `acoustic_db`)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run with synthetic demo data
python bearing_prognostics.py --demo --save-demo demo_bearing_data.csv

# Or run with your industrial CSV
python bearing_prognostics.py --input-csv your_data.csv --output-report report.csv
```

## Output

The script prints model metrics:
- classification report
- confusion matrix
- ROC-AUC

And writes a `bearing_prognostic_report.csv` containing:
- `current_unhealthy_risk`
- `risk_slope_per_step`
- `estimated_steps_to_threshold`
- `status` (MONITOR / AT_RISK)

## Notes for real plant deployment

- Replace synthetic labels with maintenance/work-order validated labels.
- Add domain features (band energy, envelope spectrum peaks, harmonics).
- Use time-based train/test split for strict leakage control.
- Add model monitoring and periodic retraining.
