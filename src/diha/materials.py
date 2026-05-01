import numpy as np


class Material:

    def get_stress(self, strain):
        """
            Dada una deformación específica se devuelve la tensión correspondiente según la relación constitutiva
            del material.

        :param strain: Tensión del material, en MPa.
        """
        raise NotImplementedError


class SteelMaterial(Material):

    def __init__(self, fy, E):
        """
            Clase para definir la relación constitutiva tensión-deformación en el acero.

        :param fy: Tensión de fluencia del acero, en MPa
        :param E: Módulo de elasticidad del acero, en MPa
        """
        super().__init__()
        self.fy = fy
        self.E = E
        self.limit_strain = 0.005

    def get_stress(self, strain):
        """
            Para una deformación específica devuelve la tensión correspondiente del acero.
        @param strain: Una deformación específica.
        @return: El valor de la tensión correspondiente del acero, en MPa.
        """
        if abs(strain * self.E) < self.fy:
            return strain * self.E
        else:
            return self.fy * np.sign(strain)


class ConcreteMaterial(Material):

    def __init__(self, fpc, E):
        """
            Clase para definir la relación constitutiva tensión-deformación en el hormigón.

        :param fpc: Resistencia característica a compresión del hormigón, en MPa
        """
        super().__init__()
        self._fpc = fpc
        self._E = E
        self.max_concrete_compressive_strain = None
        self.negative = False

    def get_stress(self, strain):
        return strain * self._E


class WhitneyConcrete(ConcreteMaterial):

    def __init__(self, fpc, fpc1, E):
        """
            Clase para definir la relación constitutiva tensión-deformación en el hormigón.

        :param fpc: Resistencia característica a compresión del hormigón, en MPa
        """
        super().__init__(fpc, E)
        self._fpc = fpc
        self._fpc1 = fpc1

        self._limit_compressive_strain = -0.003
        self._beta1 = 0.85 if self._fpc <= self._fpc1 else max(0.65, 0.85 - 0.05 * (self._fpc - self._fpc1) / 7)
        self._whitney_stress = -.85 * self._fpc

    @property
    def strain_start_whitney_block(self):
        """
            Deformación del hormigón a partir de la cual se consideran que colabora a compresión.
        @return: El valor de la deformación específica.
        """
        return min(0, self._beta1 * self.max_concrete_compressive_strain)

    def get_stress(self, strain):
        """
            La tensión en el hormigón se adopta igual a 0,85 f’c, y se supone
            uniformemente distribuida en una zona de compresión equivalente, limitada por los
            extremos de la sección transversal, y por una línea recta paralela al eje neutro, a una
            distancia a = β1 · c, a partir de la fibra comprimida con deformación máxima.

        :param strain: Deformación especifica de la fibra de hormigón.
        :return: Tensión de la fibra de hormigón, en MPa.
        """

        if self._limit_compressive_strain <= strain <= self.strain_start_whitney_block:
            return self._whitney_stress

        return 0
