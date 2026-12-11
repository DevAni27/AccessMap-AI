from types import SimpleNamespace

from app.services.evidence import merge_runs


def run(snippets=(), sentences=(), images=()):
    return SimpleNamespace(text_snippets=list(snippets), sentences=list(sentences), image_urls=list(images))


def test_earlier_evidence_is_kept_once_new_first():
    earlier = [run(["b", "a"], [{"text": "ramp at gate", "url": "u1"}], ["p2", "p1"]),
               run(["c"], [{"text": "ramp at gate", "url": "u1"}, {"text": "lift", "url": None}], ["p3"])]
    snips, sents, imgs, status = merge_runs(["a"], [{"text": "new", "url": "u9"}], ["p1"], {"osm": "ok"}, earlier)
    assert snips == ["a", "b", "c"]
    assert [s["text"] for s in sents] == ["new", "ramp at gate", "lift"]
    assert imgs == ["p1", "p2", "p3"]
    assert status["osm"] == "ok" and status["earlier_runs"].startswith("ok: kept 2 sentences, 2 snippets and 2 photos")


def test_first_run_changes_nothing():
    snips, sents, imgs, status = merge_runs(["a"], [], ["p"], {"osm": "ok"}, [])
    assert (snips, sents, imgs, status) == (["a"], [], ["p"], {"osm": "ok"})


def test_rows_without_sentences_are_fine():
    old = SimpleNamespace(text_snippets=["x"], sentences=None, image_urls=None)
    snips, sents, imgs, _ = merge_runs([], [], [], {}, [old])
    assert snips == ["x"] and sents == [] and imgs == []
