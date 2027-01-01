import numpy as np
import torch

from segment_anything.automatic_mask_generator import SamAutomaticMaskGenerator
from segment_anything.utils.amg import (
    MaskData,
    batched_mask_to_box,
    mask_to_rle_pytorch,
    remove_small_regions,
)

import unittest


class SmallRegionTests(unittest.TestCase):
    def test_retaining_the_only_island_is_not_a_change(self) -> None:
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:4, 2:4] = True

        result, changed = remove_small_regions(mask, area_thresh=5, mode="islands")

        np.testing.assert_array_equal(result, mask)
        self.assertFalse(changed)

    def test_postprocessing_prefers_the_original_mask_over_a_cleaned_duplicate(self) -> None:
        masks = torch.zeros((2, 10, 10), dtype=torch.bool)
        masks[:, 2:4, 2:4] = True
        masks[0, 8, 8] = True  # Only the first mask needs an island removed.
        data = MaskData(
            rles=mask_to_rle_pytorch(masks),
            boxes=batched_mask_to_box(masks),
            iou_preds=torch.tensor([0.7, 0.9]),
        )

        result = SamAutomaticMaskGenerator.postprocess_small_regions(
            data, min_area=5, nms_thresh=0.5
        )

        torch.testing.assert_close(result["iou_preds"], torch.tensor([0.9]))
