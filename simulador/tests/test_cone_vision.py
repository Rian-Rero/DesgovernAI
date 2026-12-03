import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fva_car.cone_vision import (  # noqa: E402
    CONE_RADIUS, ArucoReader, ConeLandmarkMap, border_extension, cone_ground_points,
    corridor_path, detect_cones, ground_rays,
)

ANGLE = math.radians(60.)
SHAPE = (400, 600, 3)
FOCAL = 600 / (2*math.tan(ANGLE/2))
# Camera a 1 m do chao olhando para +x do mundo: X da camera = esquerda (+y),
# Y da camera = cima (+z), Z da camera = frente (+x).
CAMERA = np.array([[0., 0., 1., 0.],
                   [1., 0., 0., 0.],
                   [0., 1., 0., 1.]]).ravel()


def cone(image, color, base_u, base_v, height):
    half = max(2, height//3)
    points = np.array([[base_u - half, base_v], [base_u + half, base_v], [base_u, base_v - height]])
    cv2.fillPoly(image, [points.astype(np.int32)], color)


class DetectConesTests(unittest.TestCase):
    def test_cones_by_color_and_curb_stripe_rejected(self):
        image = np.full(SHAPE, 120, np.uint8)
        cone(image, (200, 0, 0), 150, 300, 30)
        cone(image, (0, 170, 0), 450, 280, 24)
        image[200:203, 20:120] = (200, 0, 0)  # zebra do meio-fio: faixa baixa e larga
        blobs = detect_cones(image)
        self.assertEqual(sorted(b.color for b in blobs), ['green', 'red'])
        red = next(b for b in blobs if b.color == 'red')
        self.assertAlmostEqual(red.u, 150, delta=1.)
        self.assertAlmostEqual(red.v, 300, delta=1.)

    def test_tiny_and_far_blobs_ignored(self):
        image = np.full(SHAPE, 120, np.uint8)
        image[100:102, 100:102] = (200, 0, 0)
        self.assertEqual(detect_cones(image), [])


class ProjectionTests(unittest.TestCase):
    def test_ground_ray_distance_and_side(self):
        # 4 m a frente: tan(depressao) = 1/4.
        v = 200 + FOCAL/4
        point = ground_rays([(300, v)], SHAPE, CAMERA, ANGLE)[0]
        self.assertAlmostEqual(point[0], 4., places=6)
        self.assertAlmostEqual(point[1], 0., places=6)
        self.assertAlmostEqual(point[2], 0., places=6)
        left = ground_rays([(300 - FOCAL/4, v)], SHAPE, CAMERA, ANGLE)[0]
        self.assertAlmostEqual(left[1], 1., places=6)  # esquerda da imagem = +y
        self.assertTrue(np.all(np.isnan(ground_rays([(300, 100)], SHAPE, CAMERA, ANGLE)[0])))

    def test_cone_center_behind_visible_edge_and_range_limit(self):
        class Blob:
            color, u = 'red', 300.
        near, far = Blob(), Blob()
        near.v, far.v = 200 + FOCAL/4, 200 + FOCAL/10
        observations = cone_ground_points([near, far], SHAPE, CAMERA, ANGLE, max_range=6.)
        self.assertEqual(len(observations), 1)
        color, xy, distance = observations[0]
        self.assertEqual(color, 'red')
        self.assertAlmostEqual(xy[0], 4. + CONE_RADIUS, places=6)
        self.assertAlmostEqual(distance, 4. + CONE_RADIUS, places=6)


class LandmarkMapTests(unittest.TestCase):
    def test_merge_confirm_and_weight_close_readings(self):
        landmarks = ConeLandmarkMap(gate=.5, confirm_hits=3)
        landmarks.update(0., [('red', (5.3, 2.), 5.)])
        landmarks.update(.1, [('red', (5.05, 2.), 2.)])
        self.assertEqual(len(landmarks.confirmed('red')), 0)
        new = landmarks.update(.2, [('red', (5.0, 2.), 1.), ('green', (5.1, 2.1), 1.)])
        self.assertEqual(new, 1)
        estimate = landmarks.confirmed('red')[0]
        # A leitura a 5 m pesa (1/5)^4: quase nada.
        self.assertAlmostEqual(estimate[0], 5.0, delta=.02)
        self.assertEqual(len(landmarks), 2)  # cores diferentes nunca se fundem
        self.assertEqual(len(landmarks.confirmed('green')), 0)

    def test_distinct_cones_outside_gate(self):
        landmarks = ConeLandmarkMap(gate=.5, confirm_hits=1)
        landmarks.update(0., [('green', (0., 0.), 2.), ('green', (2., 0.), 2.)])
        self.assertEqual(len(landmarks.confirmed('green')), 2)
        with self.assertRaises(ValueError):
            ConeLandmarkMap(gate=0.)


class SingleBorderTests(unittest.TestCase):
    def test_outer_border_completes_left_curve(self):
        # Reta em +x e curva a esquerda (raio do centro 6 m); os vermelhos
        # internos da curva nunca foram vistos, so os verdes externos.
        x = np.arange(0., 10.1, 2.)
        red = np.column_stack((x, np.full(len(x), 2.)))
        green = np.column_stack((x, np.full(len(x), -2.)))
        angles = np.radians(np.arange(15., 91., 15.))
        outer = np.column_stack((10 + 8*np.sin(angles), 6 - 8*np.cos(angles)))
        path, virtual = corridor_path(red, np.vstack((green, outer)), [1., 0.], [1., 0.])
        self.assertGreaterEqual(virtual, len(outer) - 1)
        # O centro continua a curva: termina perto de (10+6, 6), subindo.
        self.assertAlmostEqual(path.points[-1][0], 16., delta=.4)
        self.assertGreater(path.points[-1][1], 4.5)
        errors = path.errors([1.2, 0.], [1., 0.])
        self.assertAlmostEqual(errors[0], 0., delta=.05)

    def test_no_virtual_cone_where_real_one_exists(self):
        x = np.arange(0., 10.1, 2.)
        red = np.column_stack((x, np.full(len(x), 2.)))
        green = np.column_stack((x, np.full(len(x), -2.)))
        virtual = border_extension(green, red, [5., 0.], [1., 0.], 4., inward=+1)
        self.assertEqual(len(virtual), 0)
        self.assertEqual(len(border_extension(green, red, [30., 0.], [1., 0.], 4., inward=+1)), 0)


class ArucoTests(unittest.TestCase):
    @staticmethod
    def frame(marker_id, side_px):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
        image = np.full(SHAPE, 255, np.uint8)
        image[150:150 + side_px, 250:250 + side_px] = marker[..., None]
        return image

    def test_reads_id_distance_and_confirms_after_three_frames(self):
        reader = ArucoReader(.3, FOCAL)
        side = 80
        for i in range(3):
            marker_id, distance, _ = reader.read(self.frame(12, side))
            self.assertEqual(marker_id, 12)
            self.assertAlmostEqual(distance, FOCAL*.3/side, delta=.05)
            self.assertEqual(reader.confirmed_id, None if i < 2 else 12)

    def test_ignores_ids_outside_figure_and_far_markers(self):
        reader = ArucoReader(.3, FOCAL)
        self.assertIsNone(reader.read(self.frame(40, 80)))   # ID fora de 0-24
        self.assertIsNone(reader.read(self.frame(3, 25)))    # ~6,2 m > 5 m
        self.assertIsNone(reader.confirmed_id)


if __name__ == '__main__':
    unittest.main()
