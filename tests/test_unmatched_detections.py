import torch

from utils import general  # noqa: F401 - import before metrics to resolve circular imports
from utils.metrics import ConfusionMatrix


def test_unmatched_detection_counts_as_false_positive():
    matrix = ConfusionMatrix(nc=1)
    labels = torch.tensor([[0, 0, 0, 10, 10]])
    detections = torch.tensor([[20, 20, 30, 30, 0.9, 0]])
    matrix.process_batch(detections, labels)
    assert matrix.matrix.tolist() == [[0, 1], [1, 0]]
