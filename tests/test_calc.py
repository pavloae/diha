import pickle
from unittest import TestCase

import numpy as np
from matplotlib import pyplot as plt

from diha.components import Force
from diha.fibers import RoundFiber
from diha.materials import ConcreteMaterial, SteelMaterial
from diha.sections import RectangularRCSectionBase
from section_factory import get_section_1, get_section_3, get_section_6


class TestReinforcementConcreteSection(TestCase):

    def test_serializable(self):
        section = get_section_1()
        data = pickle.dumps(section)
        self.assertIsNotNone(data)

        serialized_object = pickle.loads(data)
        self.assertIsNotNone(serialized_object)

    def test_get_force_by_strain_limit(self):
        section = get_section_1()

        Pnc = 0.85 * section.concrete._fpc * (section.Ag - section.As)
        Pns = section.steel.fy * section.As
        esy = section.steel.fy / section.steel._E

        Pn = Pnc + Pns

        # Mientras la fibra menos comprimida del acero esté en fluencia las fuerzas internas deberían ser iguales
        section.apply_limit_plane(-0.003, -0.003, 0)
        self.assertAlmostEqual(-Pn, section.internal_force.N, delta=1e3)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertAlmostEqual(0, section.internal_force.Mz)

        section.apply_limit_plane(-0.003, -esy, 0)
        self.assertAlmostEqual(-Pn, section.internal_force.N, delta=1e3)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertAlmostEqual(0, section.internal_force.Mz)

        # Cuando la fibra menos comprimida del acero entra en el periodo elástico (ϵ<fy/E) comienzan a variar las
        # fuerzas internas
        epsilon_y = section.steel.fy / section.steel._E
        section.apply_limit_plane(-0.003, -0.95 * epsilon_y, 0)
        self.assertGreaterEqual(section.internal_force.N, -Pn)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertGreaterEqual(section.internal_force.Mz, 0)

        section.apply_limit_plane(-0.003, 0.005, 0)
        self.assertGreaterEqual(section.internal_force.N, -Pn)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertGreaterEqual(section.internal_force.Mz, 0)

        # ... Y siguen variando hasta que la fibra menos traccionada del acero entre en fluencia
        top_concrete = np.max([fiber.center[0] for fiber in section.concrete_fibers])
        top_steel = np.max([fiber.center[0] for fiber in section.steel_fibers])
        bottom_steel = np.min([fiber.center[0] for fiber in section.steel_fibers])
        epsilon_c = epsilon_y / (top_steel - bottom_steel) * (top_concrete - bottom_steel)

        section.apply_limit_plane(0.95 * epsilon_c, 0.005, 0)
        self.assertGreaterEqual(section.internal_force.N, -Pn)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertGreaterEqual(section.internal_force.Mz, 0)

        # Cuando la fibra más traccionada del acero alcanza el límite plástico las fuerza internas vuelven a mantenerse
        # iguales.
        section.apply_limit_plane(epsilon_c, 0.005, 0)
        self.assertAlmostEqual(Pns, section.internal_force.N, delta=1e3)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertAlmostEqual(0, section.internal_force.Mz)

        section.apply_limit_plane(0.005, 0.005, 0)
        self.assertAlmostEqual(Pns, section.internal_force.N, delta=1e3)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertAlmostEqual(0, section.internal_force.Mz)

    def test_set_limit_plane_by_strains(self):
        # Sección con armadura simétrica
        section = get_section_1()

        # Flexión positiva alrededor del eje "y"
        section.apply_limit_plane(-0.003, 0.005, 1.5 * np.pi)
        self.assertGreaterEqual(section.internal_force.My, 0.00)
        self.assertAlmostEqual(0.00, section.internal_force.Mz, places=5)

        # Compresión pura
        section.apply_limit_plane(-0.003, -0.003, 0)
        self.assertLessEqual(section.internal_force.N, 0)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertAlmostEqual(0, section.internal_force.Mz)

        # Tracción pura
        section.apply_limit_plane(0.005, 0.005, 0)
        self.assertGreaterEqual(section.internal_force.N, 0)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertAlmostEqual(0, section.internal_force.Mz)

        # Flexión positiva alrededor del eje "z"
        section.apply_limit_plane(-0.003, 0.005, 0)
        self.assertAlmostEqual(0, section.internal_force.My)
        self.assertGreaterEqual(section.internal_force.Mz, 0)

    def test_get_limit_strains(self):
        section = get_section_1()
        np.testing.assert_allclose((0.005, 0.005), section.get_limits_strain(.0), atol=1e-7)
        np.testing.assert_allclose((0.001, 0.005), section.get_limits_strain(.25), atol=1e-7)
        np.testing.assert_allclose((-0.003, 0.005), section.get_limits_strain(.5), atol=1e-7)
        np.testing.assert_allclose((-0.003, 0.001), section.get_limits_strain(.75), atol=1e-7)
        np.testing.assert_allclose((-0.003, -0.003), section.get_limits_strain(1.0), atol=1e-7)

    def test_set_limit_plane(self):
        section = get_section_1()
        section.build()

        section.apply_limit_plane(-0.003, -0.003, neutral_axis_angle=0)

    def test_design_force_P(self):
        section = get_section_1()

        self.assertAlmostEqual(section.An, section.Ag - section.As)

        # Compresión pura

        Pn = -(0.85 * section.concrete._fpc * section.An + section.steel.fy * section.As)
        Pd = 0.65 * 0.80 * Pn

        force = Force(N=-1)
        self.assertAlmostEqual(section.get_nominal_force(force).N, Pn)
        self.assertAlmostEqual(section.get_design_force(force).N, Pd)

    def test_design_force_T(self):
        section = get_section_1()

        self.assertAlmostEqual(section.An, section.Ag - section.As)

        # Tracción pura

        Pn = section.steel.fy * section.As
        Pd = 0.90 * Pn

        force = Force(N=1)
        self.assertAlmostEqual(section.get_nominal_force(force).N, Pn)
        self.assertAlmostEqual(section.get_design_force(force).N, Pd)

    def test_design_force_P_M_tension(self):
        section = get_section_6()

        # Flexo-compresión con tracción
        N, Mz = -35.09e3, 10.12e6
        Nd, Mzd = -315.8e3, 91.1e6
        for My in [0.0]:
            force = Force(N=N, My=My, Mz=Mz)
            fd = section.get_design_force(force)
            self.assertAlmostEqual(Nd, fd.N, delta=abs(Nd) * 1e-2)
            self.assertAlmostEqual(Mzd, section.get_design_force(force).Mz, delta=abs(Mzd) * 1e-2)

    def test_design_force_P_M_balanced(self):
        section = get_section_6()

        section.apply_limit_plane(-0.003, 0.002, neutral_axis_angle=0)
        fn = section.internal_force

        #Flexo-compresión condición balanceada
        N, Mz = -60.81e3, 11.56e6
        Nd, Mzd = -395.3e3, 75.1e6
        for My in [-0.005 * Mz, 0.0, 0.005 * Mz]:
            force = Force(N=N, My=My, Mz=Mz)
            fd = section.get_design_force(force)
            self.assertAlmostEqual(Nd, fd.N, delta=abs(Nd) * 1e-2)
            self.assertAlmostEqual(Mzd, section.get_design_force(force).Mz, delta=abs(Mzd) * 1e-2)

    def test_get_rel(self):
        section = get_section_1()

        # Compresión pura

        force = Force(N=-1000000.0)
        rel = force.N / (0.65 * 0.8 * section.get_Pnc())
        self.assertAlmostEqual(section.get_rel(force), rel)

    def test_bending_sample_2_I_1(self):

        # Datos del problema
        Mu = 52.0

        concrete = ConcreteMaterial(25, 30)
        steel = SteelMaterial(420, 200000)
        b, h = 120, 400
        As = 443

        diam = np.sqrt((As / 4) * 4 / np.pi)
        rec = 20 + 6 + diam / 2

        y1 = - h / 2 + rec  # Coordenada de la capa inferior
        d = 347  # Altura de calculo utilizada
        yg = h / 2 - d  # Coordenadas del baricentro de las armaduras
        y2 = y1 + 2 * (yg - y1)  # Coordenadas de la capa superior

        bars = [
            RoundFiber(steel, (y1, b / 2 - rec), diam), RoundFiber(steel, (y1, -b / 2 + rec), diam),
            RoundFiber(steel, (y2, b / 2 - rec), diam), RoundFiber(steel, (y2, -b / 2 + rec), diam),
        ]
        section = RectangularRCSectionBase(concrete, steel, b, h, bars)

        # Aproximación por cargas de compresión
        force = Force(N=-1e-8, Mz=1)
        self.assertAlmostEqual(Mu, section.get_design_force(force).Mz * 1e-6, delta=0.01 * Mu)

        # Aproximación por cargas de tracción
        force = Force(N=1e-8, Mz=1)
        self.assertAlmostEqual(Mu, section.get_design_force(force).Mz * 1e-6, delta=0.01 * Mu)

    def test_bending_sample_2_I_7(self):

        # Datos del problema
        concrete = ConcreteMaterial(25, 30)
        steel = SteelMaterial(420, 200000)
        b, h = 120, 400
        diam = 16
        rec = 20 + 6 + 16 / 2

        y1 = h / 2 - rec  # Coordenada de la capa de compresión
        y2 = - h / 2 + rec  # Coordenadas de la capa superior

        bars = [
            RoundFiber(steel, (y1, b / 2 - rec), diam), RoundFiber(steel, (y1, -b / 2 + rec), diam),
            RoundFiber(steel, (y2, b / 2 - rec), diam), RoundFiber(steel, (y2, -b / 2 + rec), diam),
        ]
        section = RectangularRCSectionBase(concrete, steel, b, h, bars, y_grid_size=64, z_grid_size=64)

        # Aproximación por cargas de compresión
        force = Force(N=-1e-8, Mz=1)
        Md = 51.66
        self.assertAlmostEqual(Md, section.get_design_force(force).Mz * 1e-6, delta=abs(Md) * 2e-2)

    def test_spp_function(self):
        section = get_section_1()
        section.increase_resolution(2)

        section.apply_limit_plane(-0.003, -0.00284, neutral_axis_angle=0)
        section._calc_internal_force()

        n = 100
        spp = np.arange(0, n + 1) / n
        strains = [section.get_limits_strain(param) for param in spp]

        eccentricity = []
        for strain in strains:
            section.apply_limit_plane(*strain, neutral_axis_angle=np.pi)
            eccentricity.append(section.internal_force.e)

        plt.plot(spp, eccentricity)
        plt.show()

    def test_analyze(self):
        section = get_section_3()
        section.apply_limit_plane(-0.003, -0.003, neutral_axis_angle=0)
        section._calc_internal_force()
