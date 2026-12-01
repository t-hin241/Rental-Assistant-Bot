import json
import os

import pytest

from scripts import kaggle_setup as ks

T4 = ks.GpuInfo(0, "Tesla T4", 14.7, (7, 5))
P100 = ks.GpuInfo(0, "Tesla P100-PCIE-16GB", 15.9, (6, 0))


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    # Keep variables the setup exports from leaking between tests.
    for key in (
        "TRAIN_DEADLINE_TS",
        "TRAIN_SEED",
        "TRAIN_JOB",
        "TRAIN_PRECISION",
        "OUTPUTS_DIR",
        "HF_HOME",
        "HF_DATASETS_CACHE",
        "HF_TOKEN",
        "WANDB_API_KEY",
        "PYTHONHASHSEED",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ks, "HF_CACHE", tmp_path / "hf_cache")


@pytest.mark.parametrize("job", ["llm", "paraphrase"])
def test_llm_jobs_refuse_p100(job):
    with pytest.raises(ks.SetupError, match="GPU T4 x2"):
        ks.check_gpus(job, [P100], allow_cpu=False)


@pytest.mark.parametrize("job", ["nlu", "smoke", "llm", "paraphrase"])
def test_t4_is_accepted_for_every_job(job):
    ks.check_gpus(job, [T4, T4], allow_cpu=False)


def test_nlu_accepts_p100():
    ks.check_gpus("nlu", [P100], allow_cpu=False)


def test_no_gpu_fails_unless_cpu_allowed():
    with pytest.raises(ks.SetupError):
        ks.check_gpus("nlu", [], allow_cpu=False)
    ks.check_gpus("nlu", [], allow_cpu=True)


def test_deadline_is_budget_after_start():
    assert ks.set_deadline(11, start=1000.0) == 1000.0 + 11 * 3600
    assert os.environ["TRAIN_DEADLINE_TS"] == str(int(1000 + 11 * 3600))
    with pytest.raises(ks.SetupError):
        ks.set_deadline(12, start=0)


def test_missing_hf_token_stops(monkeypatch):
    monkeypatch.setattr(ks, "_kaggle_secret", lambda name: None)
    with pytest.raises(ks.SetupError, match="HF_TOKEN"):
        ks.load_secrets(verify_hub=False)


def test_secrets_are_exported_but_never_printed(monkeypatch, capsys):
    secret = "hf_SUPERSECRETVALUE"
    monkeypatch.setattr(ks, "_kaggle_secret", lambda name: secret if name == "HF_TOKEN" else None)
    assert ks.load_secrets(verify_hub=False) == ["HF_TOKEN"]
    assert os.environ["HF_TOKEN"] == secret
    assert secret not in capsys.readouterr().out


def test_dry_run_writes_reports_without_secrets(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_SUPERSECRETVALUE")
    monkeypatch.setattr(ks, "detect_gpus", lambda: [])
    out = tmp_path / "outputs"
    result = ks.main(
        [
            "--job",
            "nlu",
            "--outputs-dir",
            str(out),
            "--skip-install",
            "--skip-internet-check",
            "--allow-cpu",
            "--no-verify-hub",
            "--budget-hours",
            "2",
            "--seed",
            "7",
        ]
    )
    report = json.loads((out / "env_report.json").read_text(encoding="utf-8"))
    run_env = json.loads((out / "run_env.json").read_text(encoding="utf-8"))
    assert result.precision == "fp16" and report["precision"] == "fp16"
    assert report["job"] == "nlu" and report["seed"] == 7
    assert run_env["TRAIN_SEED"] == "7" and run_env["TRAIN_PRECISION"] == "fp16"
    assert float(run_env["TRAIN_DEADLINE_TS"]) == pytest.approx(result.deadline_ts, abs=1)
    everything = (out / "env_report.json").read_text() + (out / "run_env.json").read_text()
    assert "SUPERSECRET" not in everything + capsys.readouterr().out


def test_setup_error_exits_with_message(monkeypatch, capsys):
    monkeypatch.setattr(
        ks, "check_internet", lambda: (_ for _ in ()).throw(ks.SetupError("tắt mạng"))
    )
    with pytest.raises(SystemExit):
        ks.main(["--job", "llm", "--skip-install"])
    assert "tắt mạng" in capsys.readouterr().out
