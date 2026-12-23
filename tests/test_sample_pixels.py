import numpy as np
import tifffile
import yaml

from histomicstk.utils import sample_pixels

TIFF_ARGS = dict(tile=(256, 256), photometric='rgb',
                 resolution=(20000, 20000), resolutionunit='CENTIMETER')


def write_half_tissue_tiff(path, shape, color):
    im = np.full(shape + (3,), 250, np.uint8)
    im[:, :shape[1] // 2] = color
    tifffile.imwrite(path, im, **TIFF_ARGS)


def test_sample_pixels_frame(tmp_path):
    colors = [(180, 80, 140), (60, 160, 90)]
    for frame, color in enumerate(colors):
        write_half_tissue_tiff(tmp_path / ('%d.tif' % frame), (400, 600), color)
    path = tmp_path / 'frames.yml'
    path.write_text(yaml.safe_dump({'sources': [
        {'path': '%d.tif' % frame, 'z': frame} for frame in range(len(colors))]}))

    samples = sample_pixels(str(path), sample_fraction=0.2, magnification=20,
                            tissue_seg_mag=20, frame=1)

    np.testing.assert_array_equal(np.median(samples, axis=0), colors[1])


def test_sample_pixels_wide_tile(tmp_path):
    color = (180, 80, 140)
    path = tmp_path / 'wide.tif'
    write_half_tissue_tiff(path, (100, 256), color)

    samples = sample_pixels(str(path), sample_fraction=1.0, magnification=20,
                            tissue_seg_mag=20)

    np.testing.assert_array_equal(np.unique(samples, axis=0), [color])
