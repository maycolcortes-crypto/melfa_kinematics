import sys
import numpy as np

sys.path.append("src")

from melfa_kinematics.transforms import Rx, Ry, Rz, Trans


def test_identity_rotations():
    I = np.eye(4)

    assert np.allclose(Rx(0), I)
    assert np.allclose(Ry(0), I)
    assert np.allclose(Rz(0), I)


def test_translation():
    T = Trans(1, 2, 3)

    expected = np.array([
        [1, 0, 0, 1],
        [0, 1, 0, 2],
        [0, 0, 1, 3],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected)