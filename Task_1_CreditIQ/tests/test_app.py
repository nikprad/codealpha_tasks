from streamlit.testing.v1 import AppTest
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_application_starts():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not app.exception


def test_prediction_page_starts():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.switch_page("app_pages/2_Credit_Risk_Assessment.py").run()
    assert not app.exception


def test_all_page_modules_start():
    pages = [
        "app_pages/1_Executive_Overview.py",
        "app_pages/2_Credit_Risk_Assessment.py",
        "app_pages/3_Dataset_Intelligence.py",
        "app_pages/4_Model_Laboratory.py",
        "app_pages/5_Explainable_AI.py",
        "app_pages/6_Risk_Analytics.py",
        "app_pages/7_Reports_Documentation.py",
    ]
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    for page in pages:
        app.switch_page(page).run()
        assert not app.exception, f"Exception while loading {page}: {app.exception}"
