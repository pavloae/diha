import math

import numpy as np

from diha.geometry import Point2D
from diha.utils import calc_angle_yz, norm_ang


class Force:

    # Por defecto se mantiene una precisión de 1N sin importar la magnitud de la fuerza
    atol = 1e-3  # Tolerancia absoluta
    rtol = 0.0

    def __init__(self, N=0.0, My=0.0, Mz=0.0):
        """
            Representación de una fuerza para el análisis de secciones de hormigón armado sometidas a esfuerzos normales
            de flexión compuesta siguiendo los lineamientos de CIRSOC 201. El eje "x" está dirigido hacia afuera del
            plano, el eje y hacia arriba y el eje z hacia la izquierda, utilizando la regla de la mano derecha.

        @param N: Fuerza axil de compresión (negativa) o tracción (positiva), en N.
        @param My: Momento flector alrededor del eje "y", en Nmm.
        @param Mz: Momento flector alrededor del eje "z", en Nmm.
        """
        self.N = N
        self.My = My
        self.Mz = Mz

    @property
    def mod(self):
        return np.linalg.norm([self.N, self.My, self.Mz])

    @property
    def M(self):
        return np.array([0, self.My, self.Mz])

    @property
    def mod_M(self):
        return np.linalg.norm(self.M)

    @property
    def theta_M(self):
        """
            Ángulo que forma el vector de momentos con respecto al eje "z" positivo medido en sentido antihorario.
        @return: Un real entre 0 y 2 pi o None si no existe momento.
        """
        if not math.isclose(0.0, self.mod_M, abs_tol=self.atol, rel_tol=self.rtol):
            return calc_angle_yz(np.array([0, 0, 1]), self.M)
        return None

    @property
    def alpha(self):
        return math.atan2(self.mod_M, self.N)

    @property
    def e(self):

        if not math.isclose(0.0, self.N, abs_tol=self.atol, rel_tol=self.rtol):
            return self.mod_M / self.N

        if math.isclose(0.0, self.mod_M, abs_tol=self.atol, rel_tol=self.rtol):
            raise ArithmeticError("No se puede determinar una excentricidad válida.")

        return np.inf

    def __add__(self, other):
        if not isinstance(other, Force):
            return NotImplemented
        return Force(self.N + other.N, self.My + other.My, self.Mz + other.Mz)

    def __sub__(self, other):
        if not isinstance(other, Force):
            return NotImplemented
        return Force(self.N - other.N, self.My - other.My, self.Mz - other.Mz)

    def __iadd__(self, other):
        if not isinstance(other, Force):
            return NotImplemented
        self.N += other.N
        self.My += other.My
        self.Mz += other.Mz
        return self

    def __isub__(self, other):
        if not isinstance(other, Force):
            return NotImplemented
        self.N -= other.N
        self.My -= other.My
        self.Mz -= other.Mz
        return self

    def __repr__(self):
        return f"Force(N={self.N}, My={self.My}, Mz={self.Mz})"

    def __str__(self):
        return f"N = {self.N:8.1f} - My = {self.My:7.1f} - Mz = {self.Mz:7.1f}"

    def __eq__(self, other):
        if not isinstance(other, Force):
            return NotImplemented

        a = np.array([self.N, self.My, self.Mz])
        b = np.array([other.N, other.My, other.Mz])

        # Usamos rtol para la parte proporcional y atol para valores cercanos a cero
        return np.allclose(a, b, rtol=1e-4, atol=1e-9)

    def __mul__(self, factor):
        if isinstance(factor, (int, float)):
            return Force(self.N * factor, self.My * factor, self.Mz * factor)
        raise TypeError("El multiplicador debe ser un escalar (int o float)")

    def __rmul__(self, factor):
        return self.__mul__(factor)


class StrainPlane:

    def __init__(self, xo=0, ky=0, kz=0):
        """
            Construye un plano de deformaciones específicas para una sección de un elemento estructural

        :param xo: Valor de la deformación específica en el baricentro de la sección (y=0, z=0)
        :param ky: Pendiente del plano para z=0
        :param kz: Pendiente del plano para y=0
        """
        super().__init__()
        self.xo = xo
        self.ky = ky
        self.kz = kz

    @property
    def k(self):
        if self.ky == 0 and self.kz == 0:
            return 0
        return math.sqrt(self.ky ** 2 + self.kz ** 2)

    @property
    def n(self):
        return [self.kz, -self.ky]

    @property
    def n_u(self):
        norm = math.sqrt(sum(x ** 2 for x in self.n))
        return [val / norm for val in self.n]

    @property
    def nn(self):
        return [self.ky, self.kz]

    @property
    def r(self):
        if math.isclose(0, self.k):
            raise ValueError("No se puede determinar r: El plano no tiene pendiente.")
        f = self.xo / self.k
        return [f * val for val in self.n_u]

    @property
    def alpha(self):
        """
            Propiedad que define el ángulo de inclinación del plano en la dirección de máxima pendiente con un valor
            entre [0, pi/2)

            Se considera que el plano puede pivotear alrededor de su eje horizontal (+z para un plano horizontal) desde
            cero hasta pi/2. Esto en conjunto con el angulo theta del plano entre [-pi, pi] permitiría barrer todos los
            posibles planos de deformación.

        :return: El ángulo del plano en radianes
        """
        return math.atan(self.k)

    @property
    def nn_g(self):
        if self.ky == 0 and self.kz == 0:
            return 0, 1
        return self.ky, self.kz

    @property
    def nn_g_u(self):
        k = self.k
        return self.nn_g[0] / k, self.nn_g[1] / k

    @property
    def theta(self):
        if self.ky == 0 and self.kz == 0:
            return 0
        return math.atan2(-self.ky, self.kz)

    @theta.setter
    def theta(self, val):
        k = self.k
        self.ky = -k * math.sin(val)
        self.kz = k * math.cos(val)

    def set_params(self, theta=None, kappa=None, xo=None):
        self.xo = xo or self.xo
        kappa = kappa or self.k
        theta = theta or self.theta
        self.ky = -kappa * math.sin(theta)
        self.kz = kappa * math.cos(theta)
        return self

    def get_x(self, y, z):
        """
            Devuelve la deformación específica para un punto del plano x=0

        :param y: Coordenada del punto en el eje y
        :param z: Coordenada del punto en el eje z
        :return: La deformación específica como la coordenada del plano en el eje x
        """
        return self.xo + self.ky * z - self.kz * y

    def strain(self, x):
        """
            Mueve el plano de deformaciones específicas en la cantidad indicada
        :param x: La deformación específica a incrementar
        """
        self.xo += x

    def rotate(self, theta):
        """
        Rota el vector de curvaturas (ky, kz) un ángulo theta. El efecto es un giro del plano de deformaciones alrededor
        del eje x en sentido antihorario un ángulo theta.

        :param theta:   El ángulo en radianes
        """
        c = math.cos(theta)
        s = math.sin(theta)

        # theta = self.theta + theta


        # Rotación de coordenadas estándar para los componentes de la pendiente
        new_ky = self.ky * c - self.kz * s
        new_kz = self.ky * s + self.kz * c

        self.ky = new_ky
        self.kz = new_kz

        return self

    def tilt(self, alpha):
        """
        Aumenta la pendiente (curvatura) del plano en una magnitud alpha.
        Se mantiene fijo el xo y se pivota el plano en la dirección de máxima pendiente

        :param alpha: Un ángulo en radianes en el rango [-pi/2, pi/2]
        """

        if not (-math.pi / 2 <= alpha <= math.pi / 2):
            raise ValueError("El valor del ángulo alpha debe estar entre [-pi/2, pi/2]")

        # Si no hay pendiente, inclinamos arbitrariamente respecto al eje z
        if self.ky == 0 and self.kz == 0:
            self.kz = math.tan(alpha)
            return self

        k = math.tan(self.alpha + alpha)
        factor = k / self.k
        self.ky *= factor
        self.kz *= factor

        return self

    def from_points_and_theta(self, p1, p2, theta):
        """
        Define el plano a partir de dos puntos y la dirección del eje neutro.

        :param p1: Tupla (x, y, z) del primer punto
        :param p2: Tupla (x, y, z) del segundo punto
        :param theta: Ángulo del eje neutro
        :return: Instancia de StrainPlane2
        """
        eps1, y1, z1 = p1
        eps2, y2, z2 = p2

        d1 = self.get_dist(y1, z1, theta)
        d2 = self.get_dist(y2, z2, theta)

        if math.isclose(d1, d2, abs_tol=1e-12):
            raise ValueError("Los puntos definen una línea paralela al eje neutro para el theta indicado")

        k = -(eps2 - eps1) / (d2 - d1)

        self.ky = -k * math.sin(theta)
        self.kz = k * math.cos(theta)
        self.xo = eps1 + self.kz * y1 - self.ky * z1

    @staticmethod
    def get_dist(y, z, theta):
        """
            Obtiene la mínima distancia de un punto de coordenadas (y, z) al eje neutro baricéntrico. Si la distancia es
            positiva el punto está del lado del eje que produciría compresión

        :param y: Coordenada del punto en el eje y
        :param z: Coordenada del punto en el eje z
        :param theta: Angulo del eje neutro con el eje +z.
        :return: La distancia del punto al eje neutro
        """
        return y * math.cos(theta) + z * math.sin(theta)

    def get_dist_nn(self, y, z):
        """
            Calcula la distancia que hay entre el punto y el eje neutro de la sección, o el eje baricéntrico en caso
            de que el plano sea horizontal. La distancia se toma positiva si la fibra se encuentra del lado del eje
            neutro donde una curvatura positiva genera compresión.

        @param point: Un punto en dos dimensiones.
        @return: La distancia entre el punto y el eje neutro de la sección, en mm.
        """
        if math.isclose(0, self.k) and math.isclose(0, self.xo):
            return 0

        elif math.isclose(0, self.k):
            return StrainPlane.get_dist(y, z, self.theta)

        r = self.r
        yr = y - r[0]
        zr = z - r[1]

        return StrainPlane.get_dist(yr, zr, self.theta)

    def __repr__(self):
        return f"StrainPlane(theta={self.theta}, kappa={self.k}, xo={self.xo})"

    def __str__(self):
        return f"theta = {self.theta:3.2f} rad - \u03BA = {100 * self.k:.3f} % - xo = {1000 * self.xo:.3f} \u2030"


class Stirrups:

    def __init__(self, stirrup_type=1, number=None, diam=None, sep=None):
        super().__init__()
        self.stirrup_type = stirrup_type
        self.number = number
        self.diam = diam
        self.sep = sep
