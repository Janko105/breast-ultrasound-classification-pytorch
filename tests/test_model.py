import math

import torch

from busclf.model import UltrasoundCNN, build_model, count_parameters
from busclf.train import BASE_CONFIG, FINAL_CONFIG, PEAK_LR, INITIAL_LR, make_config, warmup_cosine


def test_final_model_matches_keras_parameter_count():
    # Keras model.summary(): 36,794 trainable + 960 non-trainable = 37,754
    model = build_model(make_config(FINAL_CONFIG))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 36_794
    assert count_parameters(model) == 37_754


def test_forward_shape_and_dtype():
    model = build_model(make_config(FINAL_CONFIG)).eval()
    logits = model(torch.rand(3, 1, 128, 128))
    assert logits.shape == (3,)
    assert logits.dtype == torch.float32


def test_plain_convolution_variant_builds():
    model = build_model(make_config({"separable": False, "spatial_dropout": 0.1}))
    assert model(torch.rand(2, 1, 224, 224)).shape == (2,)


def test_schedule_warms_up_then_decays_to_zero():
    steps = 10
    assert math.isclose(warmup_cosine(0, steps), INITIAL_LR)
    assert math.isclose(warmup_cosine(5 * steps, steps), PEAK_LR)
    assert warmup_cosine(100 * steps, steps) < 1e-12
    values = [warmup_cosine(s, steps) for s in range(5 * steps, 100 * steps)]
    assert all(a >= b for a, b in zip(values, values[1:]))
