import logging
import math
from collections import deque
from typing import List, Optional

import numpy as np

from .components import StrainPlane, Force
from .fibers import RectFiber, RoundFiber, Fiber
from .materials import ConcreteMaterial, SteelMaterial


class ConvergenceError(Exception):
    def __init__(self, message, best_force=None):
        super().__init__(message)
        self.best_force = best_force


class ReinforcementConcreteSectionBase:

    def __init__(self, concrete, steel, bars, stirrups=None, iterations=50):

        super().__init__()

        self.concrete: ConcreteMaterial = concrete
        self.steel: SteelMaterial = steel
        self.steel_fibers: List[RoundFiber] = bars
        self.stirrups = stirrups
        self.max_iterations = iterations

        self._concrete_fibers: List[RectFiber] = []

        # Parámetros independientes de las fuerzas, los planos de deformaciones y la resolución del mallado
        self._Ag = None
        self._As = None

        self._strain_plane = StrainPlane()
        self._max_strain_steel = None
        self.force_i: Optional[Force] = None

        self._built = False

    def _build_concrete_fibers(self):
        raise NotImplementedError

    def _clean(self):
        self.strain_plane = StrainPlane()
        self._max_strain_steel = None
        self.force_i = None

    def _get_farthest_fiber_concrete_dist_to_nn_cg(self) -> Fiber:
        """
            Obtiene la distancia al eje neutro baricéntrico de la fibra más comprimida o menos traccionada del hormigón.

        @return: La distancia.
        """
        max_dist = 0

        for fiber in self.get_concrete_fibers_extremes():

            dist = self.strain_plane.get_dist_nn_cg(fiber.center)

            if dist > max_dist:
                max_dist = dist

        return max_dist

    def _get_farthest_fiber_steel_dist_to_nn_cg(self) -> Fiber:
        """
            Obtiene la distancia al eje neutro baricéntrico de la fibra más traccionada o menos comprimida del acero.

        @return: La distancia.
        """
        max_dist = 0

        for fiber in self.steel_fibers:

            dist = self.strain_plane.get_dist_nn_cg(fiber.center)

            if dist < max_dist:
                max_dist = dist

        return max_dist

    def build(self, force=False):
        if not self._built or force:
            self._clean()
            self._build_concrete_fibers()
            self._built = True
        return self

    def _calc_force_i(self):

        self.force_i = Force()

        for fiber in self.steel_fibers:
            fiber.strain = self.strain_plane.get_strain(fiber.center)
            self.force_i += fiber.force
            if self._max_strain_steel is None or fiber.strain > self._max_strain_steel:
                self._max_strain_steel = fiber.strain

        for fiber in self.concrete_fibers:
            fiber.strain = self.strain_plane.get_strain(fiber.center)
            self.force_i += fiber.force

        return self.force_i

    def get_limits_strain(self, spp):
        """
            Obtiene las deformaciones límites del hormigón y el acero en función de una relación lineal de un parámetro
            que varía desde 0, para el plano de tracción pura, hasta 1 para el plano de compresión sin excentricidad.

        @param spp: Un valor real entre 0 y 1
        @return: Las deformaciónes específicas del hormigón y el acero correspondientes al plano límite
        """
        if spp > 1.0 or spp < 0.0:
            raise ValueError("spp debe estar entre 0 y 1")

        domain = 2 * (self.steel.limit_strain - self.concrete.limit_strain)
        slope = -domain

        strain_concrete = slope * spp + self.steel.limit_strain if spp < .5 else self.concrete.limit_strain
        strain_steel = self.steel.limit_strain if spp < .5 else slope * spp + self.concrete.limit_strain + domain

        return float(strain_concrete), float(strain_steel)

    def _get_params(self, strain_concrete, strain_steel):
        """
            Obtiene los parámetros de curvatura y desplazamiento necesarios a aplicar al plano actual para alcanzar los
            límites de deformación especificados.

        @param strain_concrete: Límite de deformación especificada para la fibra de hormigón más comprimida.
        @param strain_steel: Límite de deformación específica para la fibra de acero menos comprimida o más comprimida.
        @return: Una tupla con los valores de curvatura y deformación sobre el eje "X" en el baricentro de la sección.
        """
        dist_c_to_nn_cg = self._get_farthest_fiber_concrete_dist_to_nn_cg()  # Fibra más alejada de hormigón
        dist_s_to_nn_cg = self._get_farthest_fiber_steel_dist_to_nn_cg()  # Fibra más alejada de acero
        distance = dist_c_to_nn_cg - dist_s_to_nn_cg

        curvature_required = (strain_steel - strain_concrete) / distance

        strain_cg_required = curvature_required * dist_c_to_nn_cg + strain_concrete

        return curvature_required, strain_cg_required

    def increase_resolution(self, factor):
        raise NotImplementedError

    @property
    def strain_plane(self):
        return self._strain_plane

    @strain_plane.setter
    def strain_plane(self, val: StrainPlane):
        self._strain_plane.theta = val.theta
        self._strain_plane.kappa = val.kappa
        self._strain_plane.xo = val.xo

    @property
    def concrete_fibers(self):
        if not self._concrete_fibers:
            self.build()
        return self._concrete_fibers

    def get_concrete_fibers_extremes(self):
        """
            Propiedad para ser sobreescrita por las clases especializadas para devolver solo las fibras de hormigón que
            son candidatas a ser las más comprimidas y evitar así un análisis de todas las fibras.
        Returns: List[Fiber]

        """
        return self.concrete_fibers

    @property
    def Ag(self):
        """
            Área bruta del hormigón, incluyendo el área ocupada por las armaduras.
        @return: El área de la sección de hormigón, en mm²
        """
        if self._Ag is None:
            self._Ag = 0
            for fiber in self.concrete_fibers:
                self._Ag += max(fiber.area, 0)  # Para no considerar las fibras con áreas negativa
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

        if self._max_strain_steel >= 0.005:
            return 0.9
        elif self._max_strain_steel <= 0.002:
            return 0.65
        else:
            return float(np.interp(self._max_strain_steel, [0.002, 0.005], [0.65, 0.90]))

    # Limit Plane

    def set_limit_plane_by_strains(self, strain_concrete, strain_steel, theta_me, max_iterations=50):
        """
            Configura un plano límite en la sección de forma tal que la fibra más comprimida del hormigón y la más
            traccionada del acero coincidan con los valores especificados y el ángulo entre el vector resultante de los
            momentos internos y el vector positivo del eje "z" coincida con el ángulo especificado o difieran en pi radianes

        @param strain_concrete: Deformación específica de la fibra de acero más traccionada o menos comprimida.
        @param strain_steel: Deformación específica de la fibra de hormigón más comprimida o menos traccionada.
        @param theta_me: Ángulo entre la resultante de los momentos y el eje "z" positivo. En radianes.
        @param max_iterations: El número máximo de iteraciones a considerar (opcional)
        """

        max_iterations = max_iterations or self.max_iterations or 200

        self._clean()

        # Construye un plano inicial para poder determinar los primeros parámetros
        self.strain_plane = StrainPlane(theta=theta_me)

        # Debido a que la condición de deformaciones límites será establecida para las fibras extremas solo se
        # verifica que el eje neutro no haya rotado luego de deformar la sección: La resultante de momentos internos
        # debe coincidir con el ángulo preestablecido.
        def condition():
            kappa, xo = self._get_params(strain_concrete, strain_steel)
            self.strain_plane.kappa = kappa
            self.strain_plane.xo = xo
            self._calc_force_i()

            # Si el plano de deformación no tiene pendiente no hay ángulo para comparar y se detiene el proceso
            if strain_steel == strain_concrete:
                return True

            # Si la fuerza es de tracción o compresión pura y no se puede definir un ángulo se asigna el del plano de
            # deformación
            theta_mi = self.force_i.theta_M or self.strain_plane.theta

            return math.isclose(0.0, (theta_me - theta_mi) % np.pi, abs_tol=1.e-2)

        iteration = 0
        while not condition():
            iteration += 1

            if iteration >= max_iterations:
                raise StopIteration(iteration)

            self.strain_plane.theta += theta_me - self.force_i.theta_M

    def set_limit_plane_by_force(self, fu: Force, max_iterations=40):
        """
        Determina el plano límite que equilibra la dirección y excentricidad de la fuerza requerida fu.
        Utiliza productos cruz para minimizar el error angular y bisección para la excentricidad.
        """
        max_iter = max_iterations or self.max_iterations

        theta_digits = 5
        alpha_digits = 5

        # 1. Parámetros iniciales de búsqueda
        spp_inf, spp_sup = 0.0, 1.0
        # Semilla inicial para el ángulo del eje neutro: la dirección del momento target
        theta_u = fu.theta_M or 0.0
        theta_n = theta_u
        alpha_u = fu.alpha

        theta_tol_rad = 1e-4 * np.pi / 180 # Aprox 1 grados
        alpha_tol_rad = 1e-4 * np.pi / 180

        force_history = deque(maxlen=2)
        patient = 5

        for i in range(max_iter):

            self._clean()

            # Determinación del parámetro spp de cálculo y las deformaciones límites
            spp_mid = (spp_inf + spp_sup) / 2.0
            strain_c, strain_s = self.get_limits_strain(spp_mid)

            # Determinación del plano límite y la fuerza interna
            kappa, xo = self._get_params(strain_c, strain_s)
            self.strain_plane = StrainPlane(theta=theta_n, kappa=kappa, xo=xo)
            fn = self._calc_force_i()

            theta = fn.theta_M or 0.0
            # Diferencia mínima con signo en el rango (-pi, pi]
            delta_theta = (theta - theta_u + np.pi) % (2 * np.pi) - np.pi

            alpha = fn.alpha
            # Error de excentricidad (Alpha) - Plano N-M_mod
            delta_alpha = alpha - alpha_u  # [-pi, pi]

            print(f"[{i}/{max_iter}] : spp={spp_mid:.7f} eps=[{strain_c * 1000:.3f}%o : {strain_s * 1000:.3f}%o]- theta={theta} - alpha={alpha} - fn={fn}")

            # Condiciones de parada por precisión: Si ambos ángulo difieren en menos de la tolerancia especificada
            if abs(delta_theta) < theta_tol_rad and abs(delta_alpha) < alpha_tol_rad:
                return fn

            # Condición de parada por estancamiento
            if force_history and fn == force_history[0] and fn != force_history[-1]:
                avg_force = .5 * (force_history[0] + force_history[-1])
                raise ConvergenceError("Oscilación detectada", best_force=avg_force)

            if force_history and fn == force_history[-1]:
                patient -= 1
                if patient <= 0:
                    raise ConvergenceError("Estancamiento detectado", best_force=fn)
            else:
                patient = 5

            force_history.append(fn)


            if abs(delta_theta) >= theta_tol_rad:
                theta_n = (theta_n - delta_theta) % (2 * np.pi)
                if (spp_sup - spp_inf) < 0.1:
                    spp_inf = .8 * spp_inf
                    spp_sup = .8 * spp_sup + 0.2
                continue

            # Bisección del umbral de spp en función del alpha obtenido
            if alpha < alpha_u:
                spp_inf = spp_mid  # Aumentamos spp para ir hacia compresión
            else:
                spp_sup = spp_mid  # Reducimos spp para ir hacia tracción

        raise ConvergenceError("Máximo de iteraciones alcanzado", best_force=self.force_i)

    # Forces

    def get_Pd_max(self):
        """
            Obtiene la resistencia de diseño a compresión límite para la sección.

        @return: Un escalar representando la resistencia límite, en N.
        """

        coef = 0.85 if self.stirrups and self.stirrups.stirrup_type == 2 else 0.80

        return -coef * 0.65 * (0.85 * self.concrete.fpc * (self.Ag - self.As) + self.steel.fy * self.As)

    def get_Pnc(self):
        """
            Obtiene la resistencia nominal a compresión de la sección.
        @return: Un escalar representando la resistencia de la sección, en N.
        """
        return -0.85 * self.concrete.fpc * (self.Ag - self.As) - self.steel.fy * self.As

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
            self.set_limit_plane_by_force(force)
        except ConvergenceError as e:
            # Si no converge, aumentamos resolución y reintentamos
            logger.warning(f"Estancamiento detectado. Densificando malla a factor 2...")
            self.increase_resolution(2)
            try:
                self.set_limit_plane_by_force(force)
            except ConvergenceError as e_final:
                # Si vuelve a fallar, devolvemos lo mejor que tengamos
                logger.error("No se logró convergencia tras densificar. Devolviendo mejor aproximación.")
                return e_final.best_force
        return self.force_i

    def get_design_force(self, force: Force) -> Force:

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

        print(f"limit_factor: {limit_factor} - phi: {phi}")
        return limit_factor * phi * nominal

    def get_rel(self, force):
        return force.mod / self.get_design_force(force).mod


class RectangularRCSectionBase(ReinforcementConcreteSectionBase):

    def __init__(self, concrete, steel, b, h, bars, stirrups=None, div_y=None, div_z=None):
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

        if not div_z and not div_y:
            if h > b:
                div_z = 32
            else:
                div_y = 32

        if div_z and not div_y:
            div_y = int(h / b * div_z) & -2
        elif div_y and not div_z:
            div_z = int(b / h * div_y) & -2

        self.div_y = div_y
        self.div_z = div_z

        self._concrete_fibers_extremes = []

    def increase_resolution(self, factor):
        self.div_y = int(self.div_y * factor) & -2
        self.div_z = int(self.div_z * factor) & -2
        self.build(force=True)

    def _build_concrete_fibers(self):

        delta_y = self.h / self.div_y
        delta_z = self.b / self.div_z

        self._concrete_fibers.clear()
        self._concrete_fibers_extremes.clear()
        for i in range(self.div_y):
            for j in range(self.div_z):

                y_inicial = -self.h / 2 + i * delta_y
                z_inicial = -self.b / 2 + j * delta_z

                fiber = RectFiber(
                        self.concrete, (y_inicial + delta_y / 2, z_inicial + delta_z / 2), delta_y, delta_z
                    )

                self._concrete_fibers.append(fiber)

                if (i == 0 or i == self.div_y - 1) and (j == 0 or j == self.div_z - 1):
                    self._concrete_fibers_extremes.append(fiber)

        # Se descuentan las armaduras para el cálculo de las fuerzas generadas por el hormigón a compresión
        for fiber in self.steel_fibers:
            self.concrete_fibers.append(
                RoundFiber(self.concrete, fiber.center, fiber.diam).set_negative()
            )

    def get_concrete_fibers_extremes(self):
        if not self._concrete_fibers:
            self.build()
        return self._concrete_fibers_extremes


logger = logging.getLogger(__name__)
