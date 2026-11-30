import torch

from segment_anything.utils.amg import calculate_stability_score


def test_stability_score_of_empty_masks_is_zero():
    masks = torch.full((2, 4, 4), -10.0)

    scores = calculate_stability_score(masks, mask_threshold=0.0, threshold_offset=1.0)

    assert torch.equal(scores, torch.zeros(2))
