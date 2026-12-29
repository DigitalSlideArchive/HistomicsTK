import numpy as np
import pytest

from histomicstk.segmentation import embed_boundaries


class TestEmbedBoundaries:

    perimeter = np.array([[1, 0], [0, 0]])

    @pytest.mark.parametrize('dtype', [np.float32, np.float64])
    def test_unit_range_float_is_scaled(self, dtype):
        im_input = np.array([[0.0, 0.2], [0.4, 1.0]], dtype=dtype)
        original = im_input.copy()

        im_embed = embed_boundaries(im_input, self.perimeter, color=[1, 2, 3])

        assert im_embed.dtype == np.uint8
        assert im_embed[0, 0].tolist() == [1, 2, 3]
        assert im_embed[1, 1].tolist() == [255, 255, 255]
        # the caller's image is left alone
        np.testing.assert_array_equal(im_input, original)

    def test_uint8_range_float_is_not_scaled(self):
        im_input = np.full((2, 2, 3), 200.0)

        im_embed = embed_boundaries(im_input, self.perimeter)

        assert im_embed[0, 0].tolist() == [255, 0, 0]
        assert im_embed[1, 1].tolist() == [200, 200, 200]

    def test_binary_image(self):
        im_input = np.array([[True, False], [True, True]])

        im_embed = embed_boundaries(im_input, self.perimeter)

        assert im_embed[0, 0].tolist() == [255, 0, 0]
        assert im_embed[0, 1].tolist() == [0, 0, 0]
        assert im_embed[1, 1].tolist() == [255, 255, 255]
