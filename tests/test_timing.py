"""Timing scope and invariance checks; bridge fixtures are not real Stan draws."""

import numpy as np
import pytest
from test_bridge import fake_model  # noqa: F401
from test_modern_api import _mock_model

import pystan
from pystan import _timing


def test_measurement_scopes(monkeypatch):
    clock = iter([100, 160, 200, 290])
    monkeypatch.setattr(_timing, "perf_counter_ns", lambda: next(clock))
    cpu = iter([10, 30])
    monkeypatch.setattr(_timing, "process_time_ns", lambda: next(cpu))
    with pystan.measure("job", cpu=True) as measurement:
        assert measurement.wall_seconds is None
    assert measurement.to_dict() == {
        "label": "job",
        "wall_seconds": 60 / 1e9,
        "cpu_seconds": 20 / 1e9,
        "status": "completed",
    }
    with pytest.raises(RuntimeError, match="single-use"), measurement:
        pass
    with pytest.raises(ValueError, match="failure"), pystan.measure() as failure:
        raise ValueError("failure")
    assert failure.status == "failed" and failure.wall_seconds == 90 / 1e9


def test_off_does_not_read_new_clock(monkeypatch):
    model, calls = _mock_model(monkeypatch)

    def forbidden():
        raise AssertionError("Unexpected timing clock")

    monkeypatch.setattr(_timing, "perf_counter_ns", forbidden)
    with model.bind({}, timing="off") as p:
        assert p.timing is None
        fit = p.sample(timing="off")
        assert fit.timing is None
        assert "profile" not in calls[-1][2] and "draw_timing" not in calls[-1][2]
        with p.sample(timing="off", background=True) as run:
            assert run.result().timing is None and run.timing is None
    with pytest.raises(ValueError, match="timing must be"):
        model.bind({}, timing="unknown")


def test_defaults_detail_and_persistence(monkeypatch, tmp_path):
    model, calls = _mock_model(monkeypatch)
    with model.bind({}, timing="detailed") as posterior:
        assert set(posterior.timing["phases"]) == {
            "data_snapshot_seconds",
            "native_context_seconds",
            "labels_and_wrapper_seconds",
        }
        basic = posterior.sample(seed=1)
        base = basic.to_numpy("mu", copy=True)
        assert basic.timing["level"] == "basic" and basic.timing["wall_seconds"] >= 0
        assert "phases" not in basic.timing
        assert "draw_timing" not in calls[-1][2]
        detail = posterior.sample(seed=1, timing="detailed")
        assert calls[-1][2]["profile"] is True and calls[-1][2]["draw_timing"] is True
        np.testing.assert_array_equal(detail["mu"], base)
        report = detail.timing
        assert all(t >= 0 for t in report["phases"].values())
        assert sum(report["phases"].values()) <= report["wall_seconds"]
        detail.timing["level"] = "mutated"
        assert detail.timing == report
        detail.save(tmp_path / "fit.zip")
        assert pystan.load_result(tmp_path / "fit.zip").timing == report
        posterior.sample(timing="detailed", profile=False, draw_timing=False)
        assert calls[-1][2]["profile"] is False and calls[-1][2]["draw_timing"] is False
        with posterior.optimize(timing="detailed", background=True) as run:
            fit = run.result()
            assert fit.timing["level"] == "detailed"
            assert run.timing["status"] == "completed"


@pytest.mark.bridge
def test_bridge_service_timing(fake_model, tmp_path):  # noqa: F811
    model = pystan.CompiledModel(fake_model)
    with model.bind({}, seed=1) as p:
        fit = p.sample(chains=2, warmup=4, draws=5, seed=4)
        timed = p.sample(
            chains=2, warmup=4, draws=5, seed=4, timing="detailed", profile=False, draw_timing=False
        )
        for name in fit:
            np.testing.assert_array_equal(fit[name], timed[name])
        for method, options in (
            ("optimize", {}),
            ("variational", {"draws": 5}),
            ("pathfinder", {"paths": 1, "draws": 5, "num_elbo_draws": 5}),
        ):
            fit = getattr(p, method)(seed=4, timing="detailed", **options)
            reports = fit.timing["native_services"]
            assert reports and all(r["wall_seconds"] >= 0 for r in reports)
            assert "execution_and_publication_seconds" in reports[0]["phases"]
        mode = p.optimize(seed=4, jacobian_adjustment=True)
        laplace = p.laplace(mode=mode, seed=4, draws=5, timing="detailed")
        assert laplace.timing["native_services"][0]["operation"] == "laplace"
        gq = p.generate_quantities(timed, seed=4, timing="detailed")
        assert "native_batch_seconds" in gq.timing["native_services"][0]["phases"]
        with p.checkpoint_run(
            tmp_path / "journal",
            method="sample",
            chains=1,
            warmup=2,
            init=[0.1],
            seed=4,
            timing="detailed",
        ) as run:
            run.warmup()
            run.advance(4)
            timing = run.timing
            assert timing["jobs_completed"] == 2 and timing["job_wall_seconds"] >= 0
            assert timing["active"] is None
            assert all(job["commits_seen"] >= 1 for job in timing["recent_jobs"])
            assert all(
                row["interval_seconds"] >= 0
                for job in timing["recent_jobs"]
                for row in job["recent_commits"]
            )
            assert run.result().timing["operation"] == "checkpoint_result"
            directory = run.checkpoint()
        with p.resume(directory) as run:
            assert run.timing["jobs_completed"] == 0
            assert run.timing["open"]["wall_seconds"] >= 0
