"""Deliverable of Stage 1: run 50 steps -> stop -> resume -> continue at the right step."""

import json
import shutil
from pathlib import Path

import pytest

from shared.checkpoint import (
    CHECKPOINT_DIR_IN_REPO,
    CheckpointState,
    push_checkpoint,
    resume_from_hub,
    should_stop,
)


class RepositoryNotFoundError(Exception):
    """Same class name as huggingface_hub's, which resume_from_hub recognises."""


class FakeHub:
    """Stores pushed folders on disk, per (repo, revision)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.private: dict[str, bool] = {}
        self.commits: list[str] = []

    def _dir(self, repo_id, revision):
        return self.root / repo_id.replace("/", "__") / (revision or "main")

    def create_repo(self, repo_id, *, private, exist_ok, repo_type):
        self.private[repo_id] = private

    def create_branch(self, repo_id, *, branch, exist_ok, repo_type):
        self._dir(repo_id, branch).mkdir(parents=True, exist_ok=True)

    def upload_folder(
        self,
        *,
        folder_path,
        repo_id,
        path_in_repo,
        revision,
        commit_message,
        repo_type,
        delete_patterns,
    ):
        target = self._dir(repo_id, revision) / path_in_repo
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(folder_path, target)
        self.commits.append(commit_message)

    def snapshot_download(self, *, repo_id, revision, allow_patterns, local_dir, repo_type):
        source = self._dir(repo_id, revision)
        if not source.exists():
            raise RepositoryNotFoundError(repo_id)
        shutil.copytree(source, local_dir, dirs_exist_ok=True)
        return local_dir


def toy_train(total_steps, *, workdir: Path, hub: FakeHub, stop_at=None, save_every=10):
    """A tiny resumable loop: the 'weight' is the sum of the steps run so far."""
    step, weight = 0, 0
    resumed = resume_from_hub("me/toy", workdir / "resume", "run-1", api=hub)
    if resumed is not None:
        folder, state = resumed
        step = state.global_step
        weight = json.loads((folder / "weights.json").read_text())["weight"]
    ckpt = workdir / "ckpt"
    while step < total_steps:
        step += 1
        weight += step
        if step % save_every == 0 or step == stop_at or step == total_steps:
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "weights.json").write_text(json.dumps({"weight": weight}))
            push_checkpoint(ckpt, "me/toy", "run-1", state=CheckpointState(step), api=hub)
        if step == stop_at:
            break
    return step, weight


def test_resume_continues_at_the_pushed_step(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    step, _ = toy_train(100, workdir=tmp_path / "session1", hub=hub, stop_at=50)
    assert step == 50
    step, weight = toy_train(100, workdir=tmp_path / "session2", hub=hub)
    assert step == 100
    assert weight == sum(range(1, 101))  # no step lost or repeated
    assert hub.private == {"me/toy": True}
    assert hub.commits[-1] == "checkpoint step 100"


def test_resume_without_checkpoint_returns_none(tmp_path):
    assert resume_from_hub("me/none", tmp_path, api=FakeHub(tmp_path / "hub")) is None


def test_push_error_is_wrapped_with_context(tmp_path):
    class Broken(FakeHub):
        def upload_folder(self, **kwargs):
            raise OSError("network down")

    folder = tmp_path / "c"
    folder.mkdir()
    with pytest.raises(RuntimeError, match="me/toy@main") as info:
        push_checkpoint(folder, "me/toy", api=Broken(tmp_path / "hub"))
    assert isinstance(info.value.__cause__, OSError)


def test_checkpoint_folder_name_in_repo(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    folder = tmp_path / "c"
    folder.mkdir()
    push_checkpoint(folder, "me/toy", "run-2", state=CheckpointState(7), api=hub)
    pushed = hub._dir("me/toy", "run-2") / CHECKPOINT_DIR_IN_REPO
    assert CheckpointState.read(pushed).global_step == 7


def test_should_stop(monkeypatch):
    monkeypatch.delenv("TRAIN_DEADLINE_TS", raising=False)
    assert should_stop(now=lambda: 1e12) is False
    monkeypatch.setenv("TRAIN_DEADLINE_TS", "1000")
    assert should_stop(now=lambda: 999) is False
    assert should_stop(now=lambda: 1001) is True
    monkeypatch.setenv("TRAIN_DEADLINE_TS", "soon")
    with pytest.raises(ValueError):
        should_stop()
