import math
from unittest import TestCase

import numpy as np

from diha.components import Force, StrainPlane


class TestForce(TestCase):

    def test_str(self):
        self.assertEqual(
            str(Force()),
            "N =      0.0 - My =     0.0 - Mz =     0.0"
        )

        self.assertEqual(
            str(Force(N=-250.955, My=300.455, Mz=400.544)),
            "N =   -251.0 - My =   300.5 - Mz =   400.5"
        )

        self.assertEqual(
            str(Force(N=-12345.955, My=3000.455, Mz=4000.544)),
            "N = -12346.0 - My =  3000.5 - Mz =  4000.5"
        )

    def test_theta_m(self):
        self.assertAlmostEqual(0.0 * np.pi, Force(Mz=200).theta_M)
        self.assertAlmostEqual(0.5 * np.pi, Force(My=-200).theta_M)
        self.assertAlmostEqual(1.0 * np.pi, Force(Mz=-200).theta_M)
        self.assertAlmostEqual(1.5 * np.pi, Force(My=200).theta_M)

        self.assertAlmostEqual(1.75 * np.pi, Force(My=200, Mz=200).theta_M)
        self.assertAlmostEqual(1.75 * np.pi, Force(N=200, My=200, Mz=200).theta_M)

        self.assertIsNone(Force().theta_M)
        self.assertIsNone(Force(N=200).theta_M)
        self.assertIsNone(Force(N=200, My=0.001).theta_M)
        self.assertIsNotNone(Force(N=200, My=0.0011).theta_M)

    def test_e(self):
        self.assertAlmostEqual(0.0, Force(N=200).e)
        self.assertAlmostEqual(0.1, Force(N=200, Mz=20).e)
        self.assertAlmostEqual(5.0, Force(N=100, My=400, Mz=300).e)

        self.assertAlmostEqual(np.inf, Force(N=1e-3, My=400, Mz=300).e)
        self.assertGreaterEqual(5e9, Force(N=1e-2, My=400, Mz=300).e)

        self.assertRaises(ArithmeticError, lambda: Force().e)

    def test_eq(self):
        self.assertTrue(Force() == Force())
        self.assertFalse(Force(N=0.0011) == Force(N=0.0009))
        self.assertTrue(Force(N=100.0011) == Force(N=100.0009))
        self.assertTrue(Force(N=100.0015) == Force(N=100.0005))

        self.assertFalse(Force(N=0.0015) == Force(N=0.0025))
        self.assertTrue(Force(N=0.0015) != Force(N=0.0026))

        self.assertTrue(Force(N=10.0015) == Force(N=10.0025))
        self.assertTrue(Force(N=10.0015) != Force(N=10.0026))


class TestStrainPlane2(TestCase):

    @staticmethod
    def get_points():
        return [
            np.array([0, 0, 0]),
            np.array([0, 1, 1]),
            np.array([0, 0, 1]),
            np.array([0, -1, 1]),
            np.array([0, -1, 0]),
            np.array([0, -1, -1]),
            np.array([0, 0, -1]),
            np.array([0, 1, -1]),
            np.array([0, 1, 0]),
        ]

    def test_str(self):

        self.assertEqual(
            str(StrainPlane()),
            "theta = 0.00 rad - κ = 0.000 % - xo = 0.000 ‰"
        )

        self.assertEqual(
            str(StrainPlane().set_params(theta=np.pi / 2, kappa=0.01, xo=0.005)),
            "theta = 1.57 rad - κ = 1.000 % - xo = 5.000 ‰"
        )

    def test_nu(self):

        sp = StrainPlane().set_params(theta=0, kappa=0, xo=0)
        self.assertTrue(np.allclose([0, 0], sp.n))

        sp = StrainPlane().set_params(theta=0, kappa=1, xo=0)
        self.assertTrue(np.allclose([1, 0], sp.n_u))

        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=1, xo=0)
        self.assertTrue(np.allclose([np.sqrt(2) / 2, np.sqrt(2) / 2], sp.n_u))

    def test_n(self):

        sp = StrainPlane().set_params(theta=0, kappa=0, xo=0)
        self.assertTrue(np.allclose([0, 0], sp.n))

        sp = StrainPlane().set_params(theta=0, kappa=1, xo=0)
        self.assertTrue(np.allclose([1, 0], sp.n))

        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=1, xo=0)
        self.assertTrue(np.allclose([np.sqrt(2) / 2, np.sqrt(2) / 2], sp.n))

    def test_r(self):

        sp = StrainPlane().set_params(theta=0, kappa=0, xo=0)
        self.assertRaises(ValueError, lambda: sp.r)

        sp = StrainPlane().set_params(theta=0, kappa=1, xo=0)
        self.assertTrue(np.allclose([0, 0], sp.r))

        sp = StrainPlane().set_params(theta=0, kappa=1, xo=1)
        self.assertTrue(np.allclose([1, 0], sp.r))

        sp = StrainPlane().set_params(theta=0, kappa=1, xo=-1)
        self.assertTrue(np.allclose([-1, 0], sp.r))

        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=0.2, xo=0.2)
        self.assertTrue(np.allclose([np.sqrt(2) / 2, np.sqrt(2) / 2], sp.r))

        sp = StrainPlane().set_params(theta=0.5 * np.pi, kappa=0.5, xo=4)
        self.assertTrue(np.allclose([0, 8], sp.r))

        sp = StrainPlane().set_params(theta=0.5 * np.pi, kappa=0.5, xo=-4)
        self.assertTrue(np.allclose([0, -8], sp.r))

    def test_strain_plane_n(self):

        # El vector normal al plano por defecto está sobre el eje x
        sp = StrainPlane().set_params()
        self.assertTrue(np.array_equal(sp.n, [0, 0]))

        # Si se define un giro y un desplazamiento el vector normal sigue estando en el eje x
        sp = StrainPlane().set_params(theta=np.pi / 4, xo=0.01)
        self.assertTrue(np.array_equal(sp.n, [0, 0]))

        # Si se define una inclinación el vector normal deja de estar en la dirección del eje x

        # Curvatura positiva de 30º
        alpha = np.pi / 6
        kappa = np.tan(alpha)
        cos45 = math.cos(math.pi / 4)
        self.assertAlmostEqual(kappa, .577350269)

        sp = StrainPlane().set_params(kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa, 0.0]))

        sp = StrainPlane().set_params(theta=.25 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa * cos45, kappa * cos45]))

        sp = StrainPlane().set_params(theta=.50 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [.0, kappa]))

        sp = StrainPlane().set_params(theta=.75 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa * cos45, kappa * cos45]))

        sp = StrainPlane().set_params(theta=1.00 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa, .0]))

        sp = StrainPlane().set_params(theta=1.25 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa * cos45, -kappa * cos45]))

        sp = StrainPlane().set_params(theta=1.50 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [.0, -kappa]))

        sp = StrainPlane().set_params(theta=1.75 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa * cos45, -kappa * cos45]))

        sp = StrainPlane().set_params(theta=2.00 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa, .0]))

        # Se gira el ángulo 180 para simular Curvatura negativa de 30º

        sp = StrainPlane().set_params(theta=1.00 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa, 0.0]))

        sp = StrainPlane().set_params(theta=1.25 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa * cos45, -kappa * cos45]))

        sp = StrainPlane().set_params(theta=1.50 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [.0, -kappa]))

        sp = StrainPlane().set_params(theta=1.75 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa * cos45, -kappa * cos45]))

        sp = StrainPlane().set_params(theta=0.00 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa, .0]))

        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [kappa * cos45, kappa * cos45]))

        sp = StrainPlane().set_params(theta=0.50 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [.0, kappa]))

        sp = StrainPlane().set_params(theta=0.75 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa * cos45, kappa * cos45]))

        sp = StrainPlane().set_params(theta=1.00 * np.pi, kappa=kappa)
        self.assertTrue(np.allclose(sp.n, [-kappa, .0]))

    def test_strain_plane_nn(self):
        sp = StrainPlane().set_params(theta=.25 * np.pi, kappa=1)
        nn = np.array([-1, 1])
        nn = nn / np.linalg.norm(nn)
        self.assertTrue(np.allclose(sp.nn, nn))

        sp = StrainPlane().set_params(theta=.75 * np.pi, kappa=1)
        nn = np.array([-1, -1])
        nn = nn / np.linalg.norm(nn)
        self.assertTrue(np.allclose(sp.nn, nn))

        sp = StrainPlane().set_params(theta=1.25 * np.pi, kappa=1)
        nn = np.array([1, -1])
        nn = nn / np.linalg.norm(nn)
        self.assertTrue(np.allclose(sp.nn, nn))

        sp = StrainPlane().set_params(theta=1.75 * np.pi, kappa=1)
        nn = np.array([1, 1])
        nn = nn / np.linalg.norm(nn)
        self.assertTrue(np.allclose(sp.nn, nn))

    def test_strain_plane_get_strain(self):

        for xo in [-1, 0, 1]:
            sp = StrainPlane().set_params(xo=xo)
            self.assertTrue(np.allclose(sp.get_x(0, 0), xo))
            self.assertTrue(np.allclose(sp.get_x(-1, 1), xo))
            self.assertTrue(np.allclose(sp.get_x(-1, -1), xo))
            self.assertTrue(np.allclose(sp.get_x(1, -1), xo))
            self.assertTrue(np.allclose(sp.get_x(1, 1), xo))

        # Curvatura alrededor del eje z
        k = 0.1
        sp = StrainPlane().set_params(theta=0, kappa=k, xo=0)
        self.assertTrue(np.allclose(sp.get_x(0, 0), 0))
        self.assertTrue(np.allclose(sp.get_x(0, 1), 0))
        self.assertTrue(np.allclose(sp.get_x(-1, 0), k))
        self.assertTrue(np.allclose(sp.get_x(0, -1), 0))
        self.assertTrue(np.allclose(sp.get_x(1, 0), -k))

        # Curvatura alrededor del eje y
        sp = StrainPlane().set_params(theta=1.5 * np.pi, kappa=k, xo=0)
        self.assertTrue(np.allclose(sp.get_x(0, 0), 0))
        self.assertTrue(np.allclose(sp.get_x(0, 1), k))
        self.assertTrue(np.allclose(sp.get_x(-1, 0), 0))
        self.assertTrue(np.allclose(sp.get_x(0, -1), -k))
        self.assertTrue(np.allclose(sp.get_x(1, 0), 0))

        # Curvatura alrededor de un eje a 45º
        sp = StrainPlane().set_params(theta=np.pi / 4, kappa=0.1, xo=0)
        e = np.sqrt(2) / 2
        self.assertTrue(np.allclose(sp.get_x(0, 0), 0))
        self.assertTrue(np.allclose(sp.get_x(-e, e), 0))
        self.assertTrue(np.allclose(sp.get_x(-e, -e), 0.1))
        self.assertTrue(np.allclose(sp.get_x(e, -e), 0))
        self.assertTrue(np.allclose(sp.get_x(e, e), -0.1))

    def test_get_dist_nn(self):

        point_0 = np.array([0, 0, 0])
        point_1 = np.array([0, 1, 1])
        point_2 = np.array([0, 0, 1])
        point_3 = np.array([0, -1, 1])
        point_4 = np.array([0, -1, 0])
        point_5 = np.array([0, -1, -1])
        point_6 = np.array([0, 0, -1])
        point_7 = np.array([0, 1, -1])
        point_8 = np.array([0, 1, 0])

        kappa, xo = 0, 0

        sp = StrainPlane().set_params(theta=0, kappa=kappa, xo=xo)
        for point in [point_1, point_7, point_8]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_2, point_6]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_3, point_4, point_5]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))

        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=kappa, xo=xo)
        for point in [point_1]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_2, point_8]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_3, point_7]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_4, point_6]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_5]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))

        sp = StrainPlane().set_params(theta=0.5 * np.pi, kappa=kappa, xo=xo)
        for point in [point_1, point_2, point_3]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_4, point_8]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_5, point_6, point_7]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))

        sp = StrainPlane().set_params(theta=np.pi, kappa=kappa, xo=xo)
        for point in [point_3, point_4, point_5]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_2, point_6]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_1, point_7, point_8]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))

        sp = StrainPlane().set_params(theta=1.5 * np.pi, kappa=kappa, xo=xo)
        for point in [point_5, point_6, point_7]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_4, point_8]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_1, point_2, point_3]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))

        h = 2
        epsilon = -0.001
        xo = -epsilon
        kappa = -epsilon / (h / 4)
        sp = StrainPlane().set_params(theta=0, kappa=kappa, xo=xo)
        for point in [point_1, point_7, point_8]:
            self.assertAlmostEqual(.25 * h, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_2, point_6]:
            self.assertAlmostEqual(-.25 * h, sp.get_dist_nn(*point[1:]))
        for point in [point_3, point_4, point_5]:
            self.assertAlmostEqual(-.75 * h, sp.get_dist_nn(*point[1:]))

        h = 2 * np.sqrt(2)  # 1.4142135623730951
        epsilon = -0.001
        xo = -epsilon
        kappa = -epsilon / (h / 4)  # 0.00282842712474619
        sp = StrainPlane().set_params(theta=.25 * np.pi, kappa=kappa, xo=xo)

        for point in [point_1]:
            self.assertAlmostEqual(.25 * h, sp.get_dist_nn(*point[1:]))
        for point in [point_2, point_8]:
            self.assertAlmostEqual(0, sp.get_dist_nn(*point[1:]))
        for point in [point_0, point_3, point_7]:
            self.assertAlmostEqual(-.25 * h, sp.get_dist_nn(*point[1:]))
        for point in [point_4, point_6]:
            self.assertAlmostEqual(-.5 * h, sp.get_dist_nn(*point[1:]))
        for point in [point_5]:
            self.assertAlmostEqual(-.75 * h, sp.get_dist_nn(*point[1:]))

    def test_get_dist_nn_cg(self):

        point_0 = np.array([0, 0, 0])
        point_1 = np.array([0, 1, 1])
        point_2 = np.array([0, 0, 1])
        point_3 = np.array([0, -1, 1])
        point_4 = np.array([0, -1, 0])
        point_5 = np.array([0, -1, -1])
        point_6 = np.array([0, 0, -1])
        point_7 = np.array([0, 1, -1])
        point_8 = np.array([0, 1, 0])

        for kappa in [-0.1, 0.0, 0.1]:
            for xo in [-1, 0, 1]:

                theta = 0
                sp = StrainPlane().set_params(theta=theta, kappa=kappa, xo=xo)
                for point in [point_1, point_7, point_8]:
                    self.assertAlmostEqual(1, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_0, point_2, point_6]:
                    self.assertAlmostEqual(0, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_3, point_4, point_5]:
                    self.assertAlmostEqual(-1, StrainPlane.get_dist(*point[1:], theta))

                theta = 0.25 * np.pi
                for point in [point_1]:
                    self.assertAlmostEqual(np.sqrt(2), StrainPlane.get_dist(*point[1:], theta))
                for point in [point_2, point_8]:
                    self.assertAlmostEqual(np.sqrt(2) / 2, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_0, point_3, point_7]:
                    self.assertAlmostEqual(0, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_4, point_6]:
                    self.assertAlmostEqual(-np.sqrt(2) / 2, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_5]:
                    self.assertAlmostEqual(-np.sqrt(2), StrainPlane.get_dist(*point[1:], theta))

                theta = 0.5 * np.pi
                for point in [point_1, point_2, point_3]:
                    self.assertAlmostEqual(1, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_0, point_4, point_8]:
                    self.assertAlmostEqual(0, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_5, point_6, point_7]:
                    self.assertAlmostEqual(-1, StrainPlane.get_dist(*point[1:], theta))

                theta = np.pi
                for point in [point_3, point_4, point_5]:
                    self.assertAlmostEqual(1, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_0, point_2, point_6]:
                    self.assertAlmostEqual(0, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_1, point_7, point_8]:
                    self.assertAlmostEqual(-1, StrainPlane.get_dist(*point[1:], theta))

                theta = 1.5 * np.pi
                for point in [point_5, point_6, point_7]:
                    self.assertAlmostEqual(1, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_0, point_4, point_8]:
                    self.assertAlmostEqual(0, StrainPlane.get_dist(*point[1:], theta))
                for point in [point_1, point_2, point_3]:
                    self.assertAlmostEqual(-1, StrainPlane.get_dist(*point[1:], theta))

    def test_get_strain(self):
        points = self.get_points()
        sp = StrainPlane().set_params(theta=0, kappa=0, xo=0)
        for point in points:
            self.assertAlmostEqual(0, sp.get_x(*point[1:]))

        sp = StrainPlane().set_params(theta=0, kappa=0, xo=0.001)
        for point in points:
            self.assertAlmostEqual(0.001, sp.get_x(*point[1:]))

        sp = StrainPlane().set_params(theta=0, kappa=0, xo=-0.001)
        for point in points:
            self.assertAlmostEqual(-0.001, sp.get_x(*point[1:]))

        sp = StrainPlane().set_params(theta=0, kappa=0.001, xo=0)
        for point in [points[1], points[7], points[8]]:
            self.assertAlmostEqual(-0.001, sp.get_x(*point[1:]))
        for point in [points[0], points[2], points[6]]:
            self.assertAlmostEqual(0, sp.get_x(*point[1:]))
        for point in [points[3], points[4], points[5]]:
            self.assertAlmostEqual(0.001, sp.get_x(*point[1:]))

        h = 2 * np.sqrt(2)
        kappa = 0.001
        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=kappa, xo=0)
        for point in [points[1]]:
            self.assertAlmostEqual(-kappa * h / 2, sp.get_x(*point[1:]))
        for point in [points[2], points[8]]:
            self.assertAlmostEqual(-kappa * h / 4, sp.get_x(*point[1:]))
        for point in [points[0], points[3], points[7]]:
            self.assertAlmostEqual(0, sp.get_x(*point[1:]))
        for point in [points[4], points[6]]:
            self.assertAlmostEqual(kappa * h / 4, sp.get_x(*point[1:]))
        for point in [points[5]]:
            self.assertAlmostEqual(kappa * h / 2, sp.get_x(*point[1:]))

        kappa = 0.001 / (h / 4)
        sp = StrainPlane().set_params(theta=0.25 * np.pi, kappa=kappa, xo=0.001)
        for point in [points[1]]:
            self.assertAlmostEqual(-0.001, sp.get_x(*point[1:]))
        for point in [points[2], points[8]]:
            self.assertAlmostEqual(0, sp.get_x(*point[1:]))
        for point in [points[0], points[3], points[7]]:
            self.assertAlmostEqual(0.001, sp.get_x(*point[1:]))
        for point in [points[4], points[6]]:
            self.assertAlmostEqual(0.002, sp.get_x(*point[1:]))
        for point in [points[5]]:
            self.assertAlmostEqual(0.003, sp.get_x(*point[1:]))


class TestStrainPlain2(TestCase):

    def setUp(self):
        b = 200
        h = 400
        c = 50

        self.points = self.get_points(b, h, c)

    @staticmethod
    def get_points(b, h, c):
        return [
            (h / 2, b / 2), (h / 2, 0), (h / 2, -b / 2),
            (h / 2 - c, b / 2 - c), (h / 2 - c, -b / 2 + c),
            (0, b / 2), (0, 0), (0, -b / 2),
            (-h / 2 + c, b / 2 - c), (-h / 2 + c, -b / 2 + c),
            (-h / 2, b / 2), (-h / 2, 0), (-h / 2, -b / 2),
        ]

    def test_get_x(self):

        # Sección sin solicitaciones
        sp = StrainPlane()
        for point in self.points:
            self.assertEqual(0, sp.get_x(*point))

        # Sección comprimida uniformemente
        sp = StrainPlane(xo=-3e-3)
        for point in self.points:
            self.assertEqual(-3e-3, sp.get_x(*point))

        # Sección traccionada uniformemente
        sp = StrainPlane(xo=5e-3)
        for point in self.points:
            self.assertEqual(5e-3, sp.get_x(*point))

        # Sección con flexión compuesta recta
        kz = 1.5e-3 / 200
        for xo in [-1.5e-3, 0, 1.5e-3]:
            sp = StrainPlane(xo=xo, kz=kz)
            for point in self.points[:3]:
                self.assertEqual(-kz * 200 + xo, sp.get_x(*point))
            for point in self.points[3:4]:
                self.assertEqual(-kz * 150 + xo, sp.get_x(*point))
            for point in self.points[5:7]:
                self.assertEqual(0 + xo, sp.get_x(*point))
            for point in self.points[8:9]:
                self.assertEqual(kz * 150 + xo, sp.get_x(*point))
            for point in self.points[10:12]:
                self.assertEqual(kz * 200 + xo, sp.get_x(*point))

        ky = 1.5e-3 / 100
        for xo in [-1.5e-3, 0, 1.5e-3]:
            sp = StrainPlane(xo=xo, ky=ky)
            for i in [2, 7, 12]:
                point = self.points[i]
                self.assertEqual(-ky * 100 + xo, sp.get_x(*point))
            for i in [4, 9]:
                point = self.points[i]
                self.assertEqual(-ky * 50 + xo, sp.get_x(*point))
            for i in [1, 6, 11]:
                point = self.points[i]
                self.assertEqual(0 + xo, sp.get_x(*point))
            for i in [3, 8]:
                point = self.points[i]
                self.assertEqual(ky * 50 + xo, sp.get_x(*point))
            for i in [0, 5, 10]:
                point = self.points[i]
                self.assertEqual(ky * 100 + xo, sp.get_x(*point))

        # Sección con flexión compuesta oblicua
        kz = 2e-3 / 200
        ky = -1e-3 / 100
        for xo in [-1.5e-3, 0, 1.5e-3]:
            sp = StrainPlane(xo=xo, ky=ky, kz=kz)
            self.assertEqual(-3e-3 + xo, sp.get_x(*self.points[0]))
            self.assertEqual(-2e-3 + xo, sp.get_x(*self.points[1]))
            self.assertEqual(-1e-3 + xo, sp.get_x(*self.points[2]))

            self.assertEqual(-1e-3 + xo, sp.get_x(*self.points[5]))
            self.assertEqual(0 + xo, sp.get_x(*self.points[6]))
            self.assertEqual(1e-3 + xo, sp.get_x(*self.points[7]))

            self.assertEqual(1e-3 + xo, sp.get_x(*self.points[10]))
            self.assertEqual(2e-3 + xo, sp.get_x(*self.points[11]))
            self.assertEqual(3e-3 + xo, sp.get_x(*self.points[12]))


    def test_rotate(self):
        sp = StrainPlane()
        sp.rotate(np.pi / 2)
        self.assertEqual(0, sp.ky)
        self.assertEqual(0, sp.kz)

        xo = 1e-3
        ky = 2e-3 / 150
        kz = 3e-3 / 200

        sp = StrainPlane(xo=xo, ky=ky, kz=kz)
        self.assertTrue(np.allclose([ky, kz], [sp.ky, sp.kz]))
        sp.rotate(np.pi / 2)
        self.assertTrue(np.allclose([-kz, ky], [sp.ky, sp.kz]))
        sp.rotate(np.pi / 2)
        self.assertTrue(np.allclose([-ky, -kz], [sp.ky, sp.kz]))
        sp.rotate(np.pi / 2)
        self.assertTrue(np.allclose([kz, -ky], [sp.ky, sp.kz]))
        sp.rotate(np.pi / 2)
        self.assertTrue(np.allclose([ky, kz], [sp.ky, sp.kz]))
        sp.rotate(-np.pi / 4)
        self.assertTrue(np.allclose([.5 * 2 ** .5 * (ky + kz), .5 * 2 ** .5 * (kz - ky)], [sp.ky, sp.kz]))

    def test_get_dist(self):
        sp = StrainPlane()
        self.assertAlmostEqual(0, sp.get_dist(0, 1, 0))
        self.assertAlmostEqual(0, sp.get_dist(0, 0, 0))
        self.assertAlmostEqual(0, sp.get_dist(0, -1, 0))

        self.assertAlmostEqual(2, sp.get_dist(2, 1, 0))
        self.assertAlmostEqual(2, sp.get_dist(2, 0, 0))
        self.assertAlmostEqual(2, sp.get_dist(2, -1, 0))

        self.assertAlmostEqual(-2, sp.get_dist(-2, 1, 0))
        self.assertAlmostEqual(-2, sp.get_dist(-2, 0, 0))
        self.assertAlmostEqual(-2, sp.get_dist(-2, -1, 0))

        sp = StrainPlane(xo=1, ky=1, kz=1)
        self.assertAlmostEqual(math.sqrt(2) / 2, sp.get_dist(1, 0, sp.theta))
        self.assertAlmostEqual(-math.sqrt(2) / 2, sp.get_dist(0, 1, sp.theta))

    def test_theta(self):
        sp = StrainPlane()
        self.assertAlmostEqual(0.0, sp.theta)

        sp = StrainPlane(ky=0, kz=1)
        self.assertAlmostEqual(0.0, sp.theta)

        sp = StrainPlane(ky=1, kz=0)
        self.assertAlmostEqual(-math.pi / 2, sp.theta)

        sp = StrainPlane(ky=1, kz=1)
        self.assertAlmostEqual(-math.pi / 4, sp.theta)

        sp = StrainPlane(ky=-1, kz=1)
        self.assertAlmostEqual(math.pi / 4, sp.theta)

        sp = StrainPlane(ky=-1, kz=0)
        self.assertAlmostEqual(math.pi / 2, sp.theta)

        sp = StrainPlane(ky=0, kz=-1)
        self.assertAlmostEqual(math.pi, sp.theta)

    def test_from_points_and_theta(self):

        b = 200
        h = 400

        ec = -3e-3
        es = 5e-3

        sp = StrainPlane()
        sp.from_points_and_theta((ec, h/2, 0), (es, -h/2, 0), 0)
        self.assertAlmostEqual(0, sp.ky)
        self.assertAlmostEqual((es - ec) / h, sp.kz)
        self.assertAlmostEqual((es + ec) / 2, sp.xo)

        sp.from_points_and_theta((ec, h / 2, b / 2), (es, -h / 2, -b / 2), 0)
        self.assertAlmostEqual(0, sp.ky)
        self.assertAlmostEqual((es - ec) / h, sp.kz)
        self.assertAlmostEqual((es + ec) / 2, sp.xo)

        h = math.sqrt(2) / 2

        sp.from_points_and_theta((ec, h/2, h/2), (es, -h/2, -h/2), math.pi / 4)
        et = es - ec
        cos = math.cos(math.pi / 4)
        self.assertAlmostEqual(et, sp.k)
        self.assertAlmostEqual(-et * cos, sp.ky)
        self.assertAlmostEqual(et * cos, sp.kz)
        self.assertAlmostEqual((es + ec) / 2, sp.xo)

        sp.from_points_and_theta((es, h / 2, h / 2), (ec, -h / 2, -h / 2), -3 / 4 * math.pi)
        et = es - ec
        cos = math.cos(math.pi / 4)
        self.assertAlmostEqual(et, sp.k)
        self.assertAlmostEqual(et * cos, sp.ky)
        self.assertAlmostEqual(-et * cos, sp.kz)
        self.assertAlmostEqual((es + ec) / 2, sp.xo)
