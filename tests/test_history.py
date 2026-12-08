from PIL import Image

from retina.history import History


def fake_result(grade=2, probability=0.7):
    names = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
    rest = (1 - probability) / 4
    rows = [{"grade": i, "class": n, "label": n, "probability": probability if i == grade else rest}
            for i, n in enumerate(names)]
    rows.sort(key=lambda r: r["probability"], reverse=True)
    return {"prediction": rows[0], "probabilities": rows}


def test_add_list_and_stats(tmp_path):
    store = History(tmp_path / "sub" / "history.db")
    first = store.add("a.png", fake_result(0, 0.9), Image.new("RGB", (300, 200), "red"))
    store.add("b.png", fake_result(4, 0.6))
    entries = store.list(with_thumbnails=True)
    assert [e["filename"] for e in entries] == ["b.png", "a.png"]  # newest first
    assert entries[1]["id"] == first and entries[1]["thumbnail"]
    assert entries[0]["thumbnail"] is None
    assert abs(entries[1]["probabilities"]["No_DR"] - 0.9) < 1e-6
    assert "thumbnail" not in store.list()[0]
    assert store.stats() == {"total": 2, "by_grade": {0: 1, 1: 0, 2: 0, 3: 0, 4: 1}}


def test_delete_and_clear(tmp_path):
    store = History(tmp_path / "history.db")
    ids = [store.add(f"{i}.png", fake_result()) for i in range(3)]
    assert store.delete(ids[0]) is True
    assert store.delete(ids[0]) is False
    assert store.clear() == 2
    assert store.list() == []


def test_history_persists_between_instances(tmp_path):
    path = tmp_path / "history.db"
    History(path).add("x.png", fake_result())
    assert History(path).stats()["total"] == 1
