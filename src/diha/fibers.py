from typing import List

import numpy as np
from matplotlib import pyplot as plt, patches

from .components import Force
from .geometry import Point2D
from .materials import Material


class Fiber:

    def __init__(self, material: Material, center, area):
        """
            Representación de una fibra mediante las propiedades de un material, un área y las coordenadas de su baricentro.

        @param material: Objeto con las propiedades constitutivas del material.
        @param center: Un array de coordenadas representando el baricentro de la fibra [yg, zg], en mm.
        @param area: El área de la fibra, en mm²
        """

        super().__init__()
        self.material: Material = material
        self.center = Point2D(*center)

        self._area = area

        self._strain = None
        self._stress = None
        self._force = None

        self.negative = False

    def set_negative(self):
        self.negative = True
        return self

    def get_points(self):
        return [self.center]

    @property
    def strain(self):
        return self._strain

    @strain.setter
    def strain(self, strain):
        self._stress = None
        self._force = None
        self._strain = strain

    @property
    def area(self):
        return self._area

    @property
    def stress(self):
        stress = self.material.get_stress(self.strain)
        return -stress if self.negative else stress

    @property
    def force(self):
        if self._force is None:
            N = self.stress * self.area
            self._force = Force(N, N * self.center.z, -N * self.center.y)

        return self._force

    def plot(self, ax, color=None):
        pass


class RectFiber(Fiber):

    def __init__(self, material, center, dy, dz):
        super().__init__(material, center, dy * dz)
        self.dy = dy
        self.dz = dz

    def get_points(self):
        return [
            Point2D(self.center.y + .5 * self.dy, self.center.z + .5 * self.dz),
            Point2D(self.center.y + .5 * self.dy, self.center.z - .5 * self.dz),
            Point2D(self.center.y - .5 * self.dy, self.center.z + .5 * self.dz),
            Point2D(self.center.y - .5 * self.dy, self.center.z - .5 * self.dz),
        ]

    def plot(self, ax, color=None):
        y0, z0 = self.center[0] - self.dy / 2, self.center[1] - self.dz / 2
        rect = patches.Rectangle(
            (z0, y0), self.dz, self.dy, edgecolor="gray", facecolor="lightblue", alpha=0.5
        )
        rect.set_facecolor(color)
        ax.add_patch(rect)


class RoundFiber(Fiber):

    def __init__(self, material, center, diam):
        super().__init__(material, center, np.pi / 4 * diam ** 2)
        self.diam = diam

    def plot(self, ax, color=None):
        y, z = self.center
        circle = plt.Circle((z, y), self.diam / 2, color='red', alpha=0.7)
        circle.set_facecolor(color)
        ax.add_patch(circle)


class GroupFiberStatus:

    def __init__(self):
        super().__init__()
        self.force = Force()

    def update(self, fibers: List[Fiber]):

        self.force = Force()

        for fiber in fibers:
            self.force += fiber.force
