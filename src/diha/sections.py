import logging
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from .components import Force, StrainPlane
from .fibers import RectFiber, RoundFiber
from .materials import ConcreteMaterial, SteelMaterial

logger = logging.getLogger(__name__)

class ConvergenceError(Exception):
    def __init__(self, message, best_force=None):
        super().__init__(message)
        self.best_force = best_force


class ReinforcementConcreteSectionBase:

    def __init__(self, concrete, steel, bars, stirrups=None, iterations=50):

        super().__init__()

        self.max_iterations = iterations

        # Materiales
        self.concrete: ConcreteMaterial = concrete
        self.steel: SteelMaterial = steel

        # Elementos constitutivos de la sección
        self._steel_fibers: List[RoundFiber] = bars
        self._max_steel_tensile_strain = None

        self._concrete_fibers: List[RectFiber] = []
        self._max_concrete_compressive_strain = None
        self._c = None

        # Parámetros independientes de las fuerzas, los planos de deformaciones y la resolución del mallado
        self._Ag = None
        self._As = None

        # Componentes
        self.stirrups = stirrups
        self._strain_plane = StrainPlane()

        self._internal_force: Optional[Force] = None
        self._force_tensile_steel: Optional[Force] = None
        self._force_compressive_steel: Optional[Force] = None
        self._force_compressive_concrete: Optional[Force] = None

        self._built = False

    @property
    def internal_force(self):
        return self._internal_force

    def _build_concrete_fibers(self):
        raise NotImplementedError

    def _clean(self):
        self.strain_plane = StrainPlane()
        self._max_steel_tensile_strain = None
        self._internal_force = None

    def build(self):
        self._clean()
        self._build_concrete_fibers()

    def _calc_internal_force(self):

        self._internal_force = Force()
        self._force_tensile_steel = Force()
        self._force_compressive_steel = Force()
        self._force_compressive_concrete = Force()

        # Cálculo de las fuerzas debidas al bloque de compresión del hormigón
        for fiber in self.concrete_fibers:
            fiber.strain = self.strain_plane.get_x(fiber.center.y, fiber.center.z)
            self._force_compressive_concrete += fiber.force

        self._max_steel_tensile_strain = None
        self._max_concrete_compressive_strain = None

        # Cálculo de las fuerzas debidas a la armadura de acero
        for fiber in self.steel_fibers:
            fiber.strain = self.strain_plane.get_x(fiber.center.y, fiber.center.z)
            self._internal_force += fiber.force

            # Guardámos la deformación máxima de tracción encontrada
            if self._max_steel_tensile_strain is None or fiber.strain > self._max_steel_tensile_strain:
                self._max_steel_tensile_strain = fiber.strain

            # Si la armadura está traccionada sumamos su fuerza al grupo
            if fiber.strain > 0:
                self._force_tensile_steel += fiber.force

            elif fiber.strain:
                self._force_compressive_steel += fiber.force

        self.force_i = self._force_compressive_steel + self._force_compressive_concrete + self._force_tensile_steel

        return self.internal_force

    def get_limits_strain(self, spp):
        """
            Obtiene las deformaciones límites del hormigón y el acero en función de una relación lineal de un parámetro
            que varía desde 0, para el plano de tracción pura, hasta 1 para el plano de compresión sin excentricidad.

        @param spp: Un valor real entre 0 y 1
        @return: Las deformaciónes específicas del hormigón y el acero correspondientes al plano límite
        """
        if spp > 1.0 or spp < 0.0:
            raise ValueError("spp debe estar entre 0 y 1")

        domain = 2 * (self.steel.limit_strain - self.concrete.limit_compressive_strain)
        slope = -domain

        strain_concrete = slope * spp + self.steel.limit_strain if spp < .5 else self.concrete.limit_compressive_strain
        strain_steel = self.steel.limit_strain if spp < .5 else slope * spp + self.concrete.limit_compressive_strain + domain

        return float(strain_concrete), float(strain_steel)

    def increase_resolution(self, factor):
        raise NotImplementedError

    @property
    def strain_plane(self):
        return self._strain_plane

    @strain_plane.setter
    def strain_plane(self, val: StrainPlane):
        self._strain_plane = val

    @property
    def concrete_fibers(self):
        if not self._concrete_fibers:
            self.build()
        return self._concrete_fibers

    @property
    def steel_fibers(self):
        if not self._concrete_fibers:
            self.build()
        return self._steel_fibers

    def _get_extreme_points(self) -> List[Tuple[float, float]]:
        """
            Propiedad para ser sobreescrita por las clases especializadas para devolver solo los puntos de las fibras
            de hormigón que son candidatas a ser las más comprimidas y evitar así un análisis de todas las fibras.

        Returns: List[(y, z)]

        """

        points_set = set()
        for fiber in self.concrete_fibers:
            for point in fiber.get_points():
                points_set.add((point.y, point.z))

        return list(points_set)

    @property
    def Ag(self):
        """
            Área bruta del hormigón, incluyendo el área ocupada por las armaduras.
        @return: El área de la sección de hormigón, en mm²
        """
        if self._Ag is None:
            self._Ag = 0
            for fiber in self.concrete_fibers:
                self._Ag += fiber.area
        return self._Ag

    @property
    def An(self):
        """
            Área neta del hormigón, excluyendo el área ocupada por las armaduras.
        @return: El área de la sección de hormigón, en mm²
        """
        return self.Ag - self.As

    @property
    def As(self):
        """
            Área de las armaduras.
        @return: El área de las barras de acero, en mm²
        """
        if self._As is None:
            self._As = 0
            for fiber in self.steel_fibers:
                self._As += fiber.area
        return self._As

    def phi(self) -> float:
        """
            Calcula el factor de seguridad en función del plano límite de deformación.

        @return: Un escalar.
        """

        if self._max_steel_tensile_strain >= 0.005:
            return 0.9
        elif self._max_steel_tensile_strain <= 0.002:
            return 0.65
        else:
            return float(np.interp(self._max_steel_tensile_strain, [0.002, 0.005], [0.65, 0.90]))

    # Limit Plane

    def apply_limit_plane(self, strain_concrete, strain_steel, neutral_axis_angle):
        """
            Aplica un plano límite en la sección de forma tal que la fibra más comprimida del hormigón y la más
            traccionada del acero coincidan con los valores especificados y el ángulo entre el vector del eje neutro
            que define la inclinación del plano de deformaciones y el eje "+z" coincida con el ángulo especificado.

        @param strain_concrete: Deformación específica de la fibra de hormigón más comprimida o menos traccionada.
        @param strain_steel: Deformación específica de la fibra de acero más traccionada o menos comprimida.
        @param theta: Ángulo entre el vector del eje neutro y el eje "z" positivo. En radianes. Positivo para giro
        antihorario.
        """

        self.concrete.max_concrete_compressive_strain = strain_concrete

        # Obtenemos el punto de hormigón más comprimido o menos traccionado.
        farther_point_concrete_dist = None
        farther_point_concrete = None
        for point in self._get_extreme_points():
            point_dist = StrainPlane.get_dist(*point, theta=neutral_axis_angle)
            if farther_point_concrete_dist is None or point_dist > farther_point_concrete_dist:
                farther_point_concrete_dist = point_dist
                farther_point_concrete = point

        # Obtenemos el punto de la barra de acero más traccionada o menos comprimida.
        farther_point_steel_dist = None
        farther_point_steel = None
        for steel_fiber in self.steel_fibers:
            point = steel_fiber.center
            point_dist = StrainPlane.get_dist(point.y, point.z, theta=neutral_axis_angle)
            if farther_point_steel_dist is None or point_dist < farther_point_steel_dist:
                farther_point_steel_dist = point_dist
                farther_point_steel = point

        self.strain_plane.from_points_and_theta(
            (strain_concrete, *farther_point_concrete),
            (strain_steel, farther_point_steel.y, farther_point_steel.z),
            neutral_axis_angle
        )

        self._calc_internal_force()

    def apply_force_to_limit(self, target_force: Force, max_iterations=40):
        """
            Aplica iterativamente distintos planos límites hasta conseguir que la fuerza interna tenga la misma
            dirección y sentido que la fuerza requerida fu

        :param target_force: La fuerza requerida que servirá como referencia
        :param max_iterations: Cantidad máxima de iteraciones a ejecutar
        :return:
        """

        # 1. Parámetros iniciales de búsqueda
        spp_inf, spp_sup = 0.0, 1.0

        # Semilla inicial para el ángulo del eje neutro: la dirección del momento target
        target_moment_angle = target_force.theta_M or 0.0
        neutral_axis_angle = target_moment_angle
        excentricity_angle_required = target_force.alpha

        theta_tol_rad = 1e-4 * np.pi / 180
        alpha_tol_rad = 1e-4 * np.pi / 180

        force_history = deque(maxlen=2)
        stagnation_counter = 5

        for i in range(max_iterations):

            self._clean()

            # Determinación del parámetro spp de cálculo y las deformaciones límites
            spp_mid = (spp_inf + spp_sup) / 2.0
            strain_c, strain_s = self.get_limits_strain(spp_mid)

            # Determinación del plano límite y la fuerza interna
            # kappa, xo = self._get_params(strain_c, strain_s)
            # self.strain_plane = StrainPlane(theta=theta_n, kappa=kappa, xo=xo)
            self.apply_limit_plane(strain_c, strain_s, neutral_axis_angle)
            fn = self._calc_internal_force()

            theta = fn.theta_M or 0.0
            # Diferencia mínima con signo en el rango (-pi, pi]
            delta_theta = (theta - target_moment_angle + np.pi) % (2 * np.pi) - np.pi

            alpha = fn.alpha
            # Error de excentricidad (Alpha) - Plano N-M_mod
            delta_alpha = alpha - excentricity_angle_required  # [-pi, pi]

            print(f"[{i}/{max_iterations}] : spp={spp_mid:.7f} eps=[{strain_c * 1000:.3f}%o : {strain_s * 1000:.3f}%o]- theta={theta} - alpha={alpha} - fn={fn}")

            # Condiciones de parada por precisión: Si ambos ángulo difieren en menos de la tolerancia especificada
            if abs(delta_theta) < theta_tol_rad and abs(delta_alpha) < alpha_tol_rad:
                return fn

            # Condición de parada por estancamiento
            if force_history and fn == force_history[0] and fn != force_history[-1]:
                avg_force = .5 * (force_history[0] + force_history[-1])
                raise ConvergenceError("Oscilación detectada", best_force=avg_force)

            if force_history and fn == force_history[-1]:
                stagnation_counter -= 1
                if stagnation_counter <= 0:
                    raise ConvergenceError("Estancamiento detectado", best_force=fn)
            else:
                stagnation_counter = 5

            force_history.append(fn)


            if abs(delta_theta) >= theta_tol_rad:
                neutral_axis_angle = (neutral_axis_angle - delta_theta) % (2 * np.pi)
                if (spp_sup - spp_inf) < 0.1:
                    spp_inf = .8 * spp_inf
                    spp_sup = .8 * spp_sup + 0.2
                continue

            # Bisección del umbral de spp en función del alpha obtenido
            if alpha < excentricity_angle_required:
                spp_inf = spp_mid  # Aumentamos spp para ir hacia compresión
            else:
                spp_sup = spp_mid  # Reducimos spp para ir hacia tracción

        raise ConvergenceError("Máximo de iteraciones alcanzado", best_force=self.internal_force)

    # Forces

    def get_Pd_max(self):
        """
            Obtiene la resistencia de diseño a compresión límite para la sección.

        @return: Un escalar representando la resistencia límite, en N.
        """

        coef = 0.85 if self.stirrups and self.stirrups.stirrup_type == 2 else 0.80

        return -coef * 0.65 * (0.85 * self.concrete._fpc * (self.Ag - self.As) + self.steel.fy * self.As)

    def get_Pnc(self):
        """
            Obtiene la resistencia nominal a compresión de la sección.
        @return: Un escalar representando la resistencia de la sección, en N.
        """
        return -0.85 * self.concrete._fpc * (self.Ag - self.As) - self.steel.fy * self.As

    def get_Pnt(self):
        """
            Obtiene la resistencia nominal a tracción de la sección.
        @return: Un escalar representando la resistencia de la sección, en N.
        """
        return self.steel.fy * self.As

    def get_nominal_force(self, force: Force) -> Force:
        """
            Calcula la fuerza nominal de la sección para las solicitaciones especificadas.
        :param force: Una fuerza requerida
        :return: La fuerza resistente nominal de la sección
        """
        try:
            self.apply_force_to_limit(force)
            return self.internal_force
        except ConvergenceError as e:
            # Si no converge, aumentamos resolución y reintentamos
            logger.warning(f"Estancamiento detectado. Densificando malla a factor 2...")
            self.increase_resolution(2)
            try:
                self.apply_force_to_limit(force)
            except ConvergenceError as e_final:
                # Si vuelve a fallar, devolvemos lo mejor que tengamos
                logger.error("No se logró convergencia tras densificar. Devolviendo mejor aproximación.")
                return e_final.best_force

    def get_design_force(self, force) -> Force:

        limit_factor = 1

        if force.mod_M != 0:
            nominal = self.get_nominal_force(force)
            phi = self.phi()
        elif force.N > 0:
            nominal = Force(N=self.get_Pnt())
            phi = 0.9
        else:
            nominal = Force(N=self.get_Pnc())
            phi = 0.65
            limit_factor = min(1, self.get_Pd_max() / (phi * nominal.N))

        logger.debug(f"limit_factor: {limit_factor} - phi: {phi}")
        return limit_factor * phi * nominal

    def get_rel(self, force):
        force_d = self.get_design_force(force)
        return force.mod / force_d.mod


class RectangularRCSectionBase(ReinforcementConcreteSectionBase):

    def __init__(self, concrete, steel, b, h, bars, stirrups=None, y_grid_size=None, z_grid_size=None):
        """
            Clase para la construcción de una sección de hormigón armado rectangular.
        @param concrete: Material que define las propiedades del hormigón
        @param steel: Material que define las propiedades del acero
        @param b: Ancho de la sección
        @param h: Altura de la sección
        @param bars: Array con las barras de acero
        @param stirrups: Propiedades de los estribos
        @param div_y: Número de divisiones horizontales a utilizar
        @param div_z: Número de divisiones verticales a utilizar
        """
        super().__init__(concrete, steel, bars, stirrups)
        self.b = b
        self.h = h

        if not z_grid_size and not y_grid_size:
            if h > b:
                z_grid_size = 32
            else:
                y_grid_size = 32

        if z_grid_size and not y_grid_size:
            y_grid_size = int(h / b * z_grid_size) & -2
        elif y_grid_size and not z_grid_size:
            z_grid_size = int(b / h * y_grid_size) & -2

        self.y_grid_size = y_grid_size
        self.z_grid_size = z_grid_size

        self._extreme_points = [(h/2, b/2), (-h/2, b/2), (-h/2, -b/2), (h/2, -b/2)]

    def increase_resolution(self, factor):
        self.y_grid_size = int(self.y_grid_size * factor) & -2
        self.z_grid_size = int(self.z_grid_size * factor) & -2
        self.build()

    def _build_concrete_fibers(self):

        delta_y = self.h / self.y_grid_size
        delta_z = self.b / self.z_grid_size

        self._concrete_fibers.clear()
        self._extreme_points.clear()

        for i in range(self.y_grid_size):
            for j in range(self.z_grid_size):

                y_inicial = -self.h / 2 + i * delta_y
                z_inicial = -self.b / 2 + j * delta_z

                fiber = RectFiber(
                        self.concrete, (y_inicial + delta_y / 2, z_inicial + delta_z / 2), delta_y, delta_z
                    )

                self._concrete_fibers.append(fiber)

        # Configuramos barras de hormigón para ser descontadas de los esfuerzos de las barras de acero
        for fiber in self._steel_fibers:
            self._concrete_fibers.append(RoundFiber(self.concrete, fiber.center, fiber.diam).set_negative())

    def _get_extreme_points(self):
        return self._extreme_points



