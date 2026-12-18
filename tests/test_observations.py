"""Reading the saved ResNet must leave it ready for the same prediction."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from image_classifier_lab.data import image_to_model_input
from image_classifier_lab.errors import UserFacingError
from image_classifier_lab.examples import make_shape_dataset
from image_classifier_lab.model import LearningMode, create_model
from image_classifier_lab.observations import inspect_decision, observe


def test_what_if_matches_changing_only_one_weight_and_can_be_undone() -> None:
    model = create_model(3, LearningMode.TRANSFER, weights=None).eval()
    image = make_shape_dataset(2)[1].images[0]
    original = image.tobytes()
    batch = image_to_model_input(image)
    with torch.no_grad():
        scores = model(batch)[0]
        inputs = nn.Sequential(*list(model.children())[:-1])(batch).flatten()
        weights = model.fc.weight.clone()
        winner = int(scores.argmax())
        connection = int((weights[winner] * inputs).abs().argmax())
        weights[winner, connection] *= 0.25
        expected = nn.functional.linear(inputs, weights, model.fc.bias)

    decision = inspect_decision(model, image)
    assert (decision.winner, decision.connection) == (winner, connection)
    torch.testing.assert_close(decision.with_strength(0.25), expected)
    assert torch.equal(decision.with_strength(1), scores)
    assert torch.equal(decision.scores, scores)
    assert torch.equal(model(batch)[0], scores)
    assert image.tobytes() == original
    assert not model.avgpool._forward_hooks


def test_inspecting_layers_uses_the_real_responses_without_changing_training_state() -> None:
    model = create_model(3, LearningMode.NOVEL, weights=None).eval()
    image = make_shape_dataset(2)[0].images[0]
    batch = image_to_model_input(image)
    with torch.no_grad():
        first = model.conv1(batch)
        stem = model.maxpool(model.relu(model.bn1(first)))
        later = model.layer2(model.layer1(stem))
        original = model(batch)[0]
    model.train()
    model.layer1.eval()
    flags = [layer.training for layer in model.modules()]
    state = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state()
    scores, maps = observe(model, image, "conv1", "layer2")
    assert not scores.requires_grad
    assert torch.equal(scores, original)
    assert torch.equal(maps["conv1"], first[0])
    assert torch.equal(maps["layer2"], later[0])
    assert [layer.training for layer in model.modules()] == flags
    assert not any(layer._forward_hooks for layer in model.modules())
    for name, value in model.state_dict().items():
        assert value.device == state[name].device and torch.equal(value, state[name])
    assert torch.equal(torch.get_rng_state(), rng)


def test_failed_observation_removes_its_hooks_and_restores_mixed_training_flags() -> None:
    model = nn.Sequential(nn.Conv2d(3, 1, 1), nn.Identity())
    model[0].eval()

    def fail(*_args: object) -> None:
        assert not torch.is_grad_enabled()
        raise RuntimeError("Picture failed")

    handle = model[1].register_forward_hook(fail)
    try:
        with pytest.raises(UserFacingError, match="Picture failed"):
            observe(model, make_shape_dataset(2)[0].images[0], "0")
        assert not model[0]._forward_hooks
        assert handle.id in model[1]._forward_hooks
        assert model.training and not model[0].training and model[1].training
    finally:
        handle.remove()
