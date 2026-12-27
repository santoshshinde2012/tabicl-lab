from pathlib import Path

import numpy as np
import pytest

from poc.experiments import ALL_EXPERIMENTS
from poc.experiments.qassmax import AttentionScaling
from poc.results import ResultStore

ROOT = Path(__file__).resolve().parents[1]


def test_results_round_trip(tmp_path):
    store = ResultStore(tmp_path / "results")
    store.save("x", {"a": np.float64(1.5), "b": np.arange(3)})
    assert store.load("x") == {"a": 1.5, "b": [0, 1, 2]}


def test_results_reject_what_json_cannot_hold(tmp_path):
    with pytest.raises(TypeError, match="cannot store"):
        ResultStore(tmp_path).save("x", {"a": object()})


def test_experiment_names_are_unique_and_numbered():
    names = [e.name for e in ALL_EXPERIMENTS]
    assert len(set(names)) == len(names)
    assert [n[:2] for n in names] == [f"{i:02d}" for i in range(1, len(names) + 1)]
    assert len(names) == 6


def test_attention_experiment_runs_without_downloads(fake_data, monkeypatch):
    monkeypatch.setattr("poc.experiments.qassmax.real_tabicl_on_houses", lambda: {})
    result = AttentionScaling(fake_data, threads=1).run()
    assert len(result["curve"]) == 7
    assert sum(result["houses"]["weights"]) == pytest.approx(1.0)


def test_draw_all_accepts_any_result_reader_and_figure_registry(tmp_path):
    from poc.figures import attention_scaling, draw_all

    store = ResultStore(ROOT / "results")

    class Reader:
        def load(self, name: str):
            return store.load(name)

    drawn = list(draw_all(Reader(), tmp_path, figures={"attention": attention_scaling}))
    assert drawn == [tmp_path / "attention.png"]
    assert drawn[0].stat().st_size > 0


def test_cli_list_and_run_end_to_end(tmp_path, fake_data, capsys, monkeypatch):
    from poc.__main__ import main

    main(["list"])
    listed = capsys.readouterr().out
    assert "qassmax" in listed and "robustness" in listed

    monkeypatch.setattr("poc.__main__.describe_machine", lambda: {"cpu": "test"})
    monkeypatch.setattr("poc.experiments.qassmax.real_tabicl_on_houses", lambda: {})
    store = ResultStore(tmp_path / "results")
    main(
        ["run", "qassmax"], data=fake_data, store=store, figures_dir=tmp_path / "figures", threads=1
    )
    assert (tmp_path / "results" / "00_machine.json").exists()
    assert len(store.load("01_qassmax")["curve"]) == 7


def test_every_registered_chart_is_drawn(tmp_path):
    """Every chart in the FIGURES registry is drawn and saved as a PNG in the given folder."""
    from poc.figures import FIGURES, draw_all

    store = ResultStore(ROOT / "results")
    drawn = list(draw_all(store, tmp_path))
    assert {p.name for p in drawn} == {f"{name}.png" for name in FIGURES}
    assert all(p.stat().st_size > 0 for p in drawn)
    assert len(drawn) == 7
