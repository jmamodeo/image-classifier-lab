"""Read-only observations of the learner's classifier, separate from teaching examples."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import accumulate

import torch
from PIL import Image
from torch import nn

from image_classifier_lab.data import image_to_model_input
from image_classifier_lab.errors import UserFacingError
from image_classifier_lab.model import LearningMode
from image_classifier_lab.training import EpochMetrics


@dataclass(frozen=True)
class RunTrace:
    run_id: int
    mode: LearningMode
    history: tuple[EpochMetrics, ...]

    @property
    def label(self) -> str:
        return f"Run {self.run_id} · {self.mode.title}"

    @property
    def seconds(self) -> tuple[float, ...]:
        """Use the same clock as Total training time in Training History."""
        return tuple(accumulate(row.train_seconds + row.val_seconds for row in self.history))


@torch.no_grad()
def observe(
    model: nn.Module, image: Image.Image, *layers: str
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run one picture on the saved model's device and copy only the requested responses."""
    responses: dict[str, torch.Tensor] = {}

    def capture(
        name: str, _layer: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        # Later layers can change their input in place.
        responses[name] = output[0].detach().to(device="cpu", copy=True)

    handles: list[torch.utils.hooks.RemovableHandle] = []
    training = [layer for layer in model.modules() if layer.training]
    try:
        if training:
            model.eval()
        for name in layers:
            layer = model.get_submodule(name)
            handles.append(layer.register_forward_hook(partial(capture, name)))
        batch = image_to_model_input(image).to(next(model.parameters()).device)
        scores = model(batch)[0].cpu()
    except (AttributeError, RuntimeError) as exc:
        raise UserFacingError(f"Could not inspect the selected model: {exc}") from exc
    finally:
        for handle in handles:
            handle.remove()
        for layer in training:
            layer.training = True
    return scores, responses


@dataclass(frozen=True)
class Decision:
    scores: torch.Tensor
    winner: int
    connection: int
    contribution: float

    def with_strength(self, fraction: float) -> torch.Tensor:
        """Change one contribution on paper; the other inputs and bias are already in the score."""
        scores = self.scores.clone()
        scores[self.winner] += (fraction - 1) * self.contribution
        return scores


def inspect_decision(model: nn.Module, image: Image.Image) -> Decision:
    """Find the largest individual push up or down on the winning ResNet score."""
    scores, responses = observe(model, image, "avgpool")
    winner = int(scores.argmax())
    inputs = responses["avgpool"].flatten()
    weights = model.fc.weight.detach()[winner].cpu()
    contributions = inputs * weights
    index = int(contributions.abs().argmax())
    return Decision(scores, winner, index, float(contributions[index]))
