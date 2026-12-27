import pandas as pd

from src.reporting import prediction_report


def test_prediction_report_contains_timestamp_model_and_profile(tmp_path, monkeypatch):
    import src.reporting as reporting

    monkeypatch.setattr(reporting, "REPORTS_DIR", tmp_path)
    profile = pd.DataFrame([{"age_years": 35, "credit_amount": 2500}])
    report, filename = prediction_report(
        profile,
        "Good Credit Risk",
        {"Good Credit Risk": 0.7, "Bad Credit Risk": 0.3},
        "Random Forest",
    )

    text = report.decode("utf-8")
    assert "timestamp_utc" in text
    assert "Random Forest" in text
    assert "Educational use only" in text
    assert filename.startswith("creditiq_prediction_")
    assert (tmp_path / "prediction_history.csv").exists()
