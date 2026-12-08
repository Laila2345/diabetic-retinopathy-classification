from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")


def test_ui_renders_tabs_and_model_scores(small_model_path, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(small_model_path))
    monkeypatch.setenv("HISTORY_DB", str(tmp_path / "history.db"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["🔬 Analyse", "🕘 Historique", "📊 Performances du modèle"]
    page = " ".join(m.value for m in app.markdown)
    assert "RetinaScan" in page
    assert "75.7%" in page  # docs/metrics.json is shown in the model tab
