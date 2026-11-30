"""CMC optical acquisition settings shared by native and volume segmentation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Subject:
    axis: int
    floor: float
    padded_shape: tuple | None = None
    label_shape: tuple | None = None
    offset: tuple = (0, 0, 0)

    def grid_offset(self, registered, labels):
        if registered.shape == labels.shape and np.allclose(registered.affine, labels.affine):
            return (0, 0, 0)
        if (
            registered.shape == self.padded_shape
            and labels.shape == self.label_shape
            and np.allclose(registered.affine[:3, :3], labels.affine[:3, :3], atol=1e-5)
        ):
            return self.offset
        raise ValueError('Expected matching MRI grids or the documented padded registration grid.')


SUBJECTS = {'Moe': Subject(1, 0, (346, 346, 112), (160, 200, 112), (90, 70, 0)), 'Vlad': Subject(0, 32.5)}


def above_floor(values, floor):
    return values > floor
