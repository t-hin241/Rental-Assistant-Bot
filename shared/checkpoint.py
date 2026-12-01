"""Deadline and checkpoint helpers for Kaggle jobs (Stage 1, step 5).

- `should_stop()` is True once `TRAIN_DEADLINE_TS` (set by
  `scripts/kaggle_setup.py`) has passed, so a job saves and exits before
  Kaggle cuts the session.
- `push_checkpoint()` uploads a checkpoint folder to a private HF Hub repo.
- `resume_from_hub()` downloads the latest pushed checkpoint for a new session.

`huggingface_hub` is imported lazily: services import `shared` but never call
these functions. Tests pass a fake `api` with the same methods as `HfApi`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEADLINE_ENV = "TRAIN_DEADLINE_TS"
CHECKPOINT_DIR_IN_REPO = "last-checkpoint"
STATE_FILE = "checkpoint_state.json"


def deadline_ts() -> float | None:
    raw = os.environ.get(DEADLINE_ENV)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{DEADLINE_ENV} must be a unix timestamp, got {raw!r}") from exc


def should_stop(now: Callable[[], float] = time.time, deadline: float | None = None) -> bool:
    """True when the session deadline has passed. No deadline set: never stop."""
    limit = deadline if deadline is not None else deadline_ts()
    return limit is not None and now() > limit


@dataclass(frozen=True)
class CheckpointState:
    """Progress written next to the checkpoint files, so resume knows the step."""

    global_step: int
    epoch: float = 0.0
    extra: dict[str, Any] | None = None

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        payload = {"global_step": self.global_step, "epoch": self.epoch, "extra": self.extra or {}}
        (folder / STATE_FILE).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def read(cls, folder: Path) -> CheckpointState | None:
        path = folder / STATE_FILE
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(int(data["global_step"]), float(data.get("epoch", 0.0)), data.get("extra"))


class HubApi(Protocol):
    """The subset of `huggingface_hub.HfApi` used here."""

    def create_repo(
        self, repo_id: str, *, private: bool, exist_ok: bool, repo_type: str
    ) -> Any: ...

    def create_branch(
        self, repo_id: str, *, branch: str, exist_ok: bool, repo_type: str
    ) -> Any: ...

    def upload_folder(
        self,
        *,
        folder_path: str,
        repo_id: str,
        path_in_repo: str,
        revision: str | None,
        commit_message: str,
        repo_type: str,
        delete_patterns: list[str] | None,
    ) -> Any: ...

    def snapshot_download(
        self,
        *,
        repo_id: str,
        revision: str | None,
        allow_patterns: list[str],
        local_dir: str,
        repo_type: str,
    ) -> str: ...


class _HfHubApi:
    """Adapter over `huggingface_hub` (snapshot_download is a module function)."""

    def __init__(self, token: str | None) -> None:
        from huggingface_hub import HfApi, snapshot_download

        self._api = HfApi(token=token)
        self._snapshot = snapshot_download
        self._token = token

    def create_repo(self, repo_id: str, *, private: bool, exist_ok: bool, repo_type: str) -> Any:
        return self._api.create_repo(
            repo_id, private=private, exist_ok=exist_ok, repo_type=repo_type
        )

    def create_branch(self, repo_id: str, *, branch: str, exist_ok: bool, repo_type: str) -> Any:
        return self._api.create_branch(
            repo_id, branch=branch, exist_ok=exist_ok, repo_type=repo_type
        )

    def upload_folder(self, **kwargs: Any) -> Any:
        return self._api.upload_folder(**kwargs)

    def snapshot_download(self, **kwargs: Any) -> str:
        return self._snapshot(token=self._token, **kwargs)


def _default_api() -> HubApi:
    return _HfHubApi(os.environ.get("HF_TOKEN") or None)


def push_checkpoint(
    path: Path,
    repo_id: str,
    revision: str | None = None,
    *,
    state: CheckpointState | None = None,
    api: HubApi | None = None,
) -> None:
    """Upload `path` as the repo's `last-checkpoint/` (replacing the previous one).

    The repo is created private if missing. `revision` is a branch, so separate
    runs (e.g. `run-2026-12-01`) do not overwrite each other.
    """
    if not path.is_dir():
        raise FileNotFoundError(f"checkpoint folder not found: {path}")
    if state is not None:
        state.write(path)
    else:
        state = CheckpointState.read(path)
    hub = api or _default_api()
    try:
        hub.create_repo(repo_id, private=True, exist_ok=True, repo_type="model")
        if revision and revision != "main":
            hub.create_branch(repo_id, branch=revision, exist_ok=True, repo_type="model")
        step = state.global_step if state else "?"
        hub.upload_folder(
            folder_path=str(path),
            repo_id=repo_id,
            path_in_repo=CHECKPOINT_DIR_IN_REPO,
            revision=revision,
            commit_message=f"checkpoint step {step}",
            repo_type="model",
            delete_patterns=[f"{CHECKPOINT_DIR_IN_REPO}/*"],
        )
    except Exception as exc:  # wrap with context; never swallow
        raise RuntimeError(f"push_checkpoint to {repo_id}@{revision or 'main'} failed") from exc


def resume_from_hub(
    repo_id: str,
    local_dir: Path,
    revision: str | None = None,
    *,
    api: HubApi | None = None,
) -> tuple[Path, CheckpointState] | None:
    """Download `last-checkpoint/` into `local_dir`. None when nothing was pushed yet."""
    hub = api or _default_api()
    target = local_dir / CHECKPOINT_DIR_IN_REPO
    if target.exists():
        shutil.rmtree(target)
    try:
        hub.snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=[f"{CHECKPOINT_DIR_IN_REPO}/*"],
            local_dir=str(local_dir),
            repo_type="model",
        )
    except Exception as exc:
        if _is_missing_repo(exc):
            return None
        raise RuntimeError(f"resume_from_hub {repo_id}@{revision or 'main'} failed") from exc
    state = CheckpointState.read(target)
    if state is None:
        return None
    return target, state


def _is_missing_repo(exc: Exception) -> bool:
    names = {type(e).__name__ for e in (exc, exc.__cause__) if e is not None}
    return bool(names & {"RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError"})
