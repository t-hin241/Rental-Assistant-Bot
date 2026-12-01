"""`transformers.TrainerCallback`s for Stage 5 (NLU) and Stage 7 (QLoRA).

Training-only module: imports transformers, so `services/` must never import it.
"""

from __future__ import annotations

from pathlib import Path

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from shared.checkpoint import CheckpointState, push_checkpoint, should_stop


class DeadlineCallback(TrainerCallback):
    """Save and stop cleanly once `TRAIN_DEADLINE_TS` has passed."""

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ) -> TrainerControl:
        if should_stop():
            control.should_save = True
            control.should_training_stop = True
        return control


class HubCheckpointCallback(TrainerCallback):
    """Push the latest `checkpoint-*` folder to a private HF Hub repo after each save."""

    def __init__(self, repo_id: str, revision: str | None = None) -> None:
        self.repo_id = repo_id
        self.revision = revision

    def on_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ) -> TrainerControl:
        if not state.is_world_process_zero:
            return control
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if folder.is_dir():
            push_checkpoint(
                folder,
                self.repo_id,
                self.revision,
                state=CheckpointState(global_step=state.global_step, epoch=state.epoch or 0.0),
            )
        return control
