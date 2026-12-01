"""Deteccao compilada (tools/cone_kernels.py, numba): mesmo resultado do numpy.

A mesma conta de contact/_apexes, compilada; aqui o caminho compilado e o numpy
rodam nas mesmas mascaras (cones, cones colados, reflexo no piso, mancha
cortada na borda, ruido) e tem de dar exatamente as mesmas bases e contagens.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cone_kernels, cone_path  # noqa: E402
from tools.cone_path import ConePathDetector, ConeSettings  # noqa: E402


def cone(mask, x, base_y, height, half):
    pts = np.array([[x, base_y - height], [x - half, base_y], [x + half, base_y]], np.int32)
    cv2.fillPoly(mask, [pts], 255)


def scene(rng, height=240, width=320):
    mask = np.zeros((height, width), np.uint8)
    for _ in range(rng.integers(2, 7)):
        h = int(rng.integers(8, 60))
        base_y = int(rng.integers(h + 2, height - 1))
        cone(mask, int(rng.integers(-10, width + 10)), base_y, h, max(3, int(h*rng.uniform(.25, .5))))
        if rng.random() < .3:   # reflexo no piso: triangulo invertido abaixo da base
            pts = np.array([[0, 0], [12, 0], [6, 10]], np.int32) + [int(rng.integers(0, width - 12)), base_y]
            cv2.fillPoly(mask, [pts], 255)
    if rng.random() < .5:       # dois cones colados (separacao por nucleos)
        x, y = int(rng.integers(40, width - 40)), int(rng.integers(80, height - 2))
        cone(mask, x, y, 40, 14)
        cone(mask, x + 22, y, 40, 14)
    noise = rng.random((height, width)) < .002
    mask[noise] = 255
    return mask


class KernelEquivalenceTests(unittest.TestCase):
    @unittest.skipUnless(cone_kernels.KERNELS, 'numba nao instalado')
    def test_compiled_and_numpy_paths_give_identical_bases_and_counts(self):
        settings = ConeSettings()
        rng = np.random.default_rng(11)
        scale = np.linspace(30., 260., 240)   # px/m por linha (cones longe pequenos)
        for case in range(60):
            mask = scene(rng)
            for size_check in (False, True):
                outputs = []
                for compiled in (True, False):
                    stats = {}
                    with patch.object(cone_path, 'KERNELS', True if compiled else None):
                        bases = ConePathDetector._bases(mask, settings, stats=stats, scale=scale,
                                                        size_check=size_check)
                    outputs.append((bases.tolist(), stats))
                with self.subTest(case=case, size_check=size_check):
                    self.assertEqual(outputs[0], outputs[1])

    @unittest.skipUnless(cone_kernels.KERNELS, 'numba nao instalado')
    def test_apexes_kernel_matches(self):
        rng = np.random.default_rng(5)
        for _ in range(200):
            component = rng.random((int(rng.integers(1, 30)), int(rng.integers(1, 40)))) < .5
            self.assertEqual(cone_kernels.apexes_kernel(component), cone_path._apexes(component))

    def test_warm_up_reports_availability(self):
        self.assertEqual(cone_kernels.warm_up(), bool(cone_kernels.KERNELS))


if __name__ == '__main__':
    unittest.main()
