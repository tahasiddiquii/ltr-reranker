from ltr_reranker.cli import main


def test_demo_runs(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "nDCG gain" in out
    assert "learned weights" in out


def test_weights_shows_features(capsys):
    assert main(["weights"]) == 0
    assert "title_match" in capsys.readouterr().out


def test_eval_passes_and_writes(tmp_path):
    report = tmp_path / "r.md"
    assert main(["eval", "--report", str(report)]) == 0
    assert "gate: PASS" in report.read_text()
