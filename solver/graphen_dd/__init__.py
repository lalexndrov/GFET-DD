"""GRAPHEN-DD: mixed-dimensional drift-diffusion solver for monolayer-graphene transistors.

The solver couples bulk P1-FEM Poisson electrostatics on Omega (2D or 3D) with surface
finite-volume Scharfetter-Gummel carrier continuity on the embedded transport sheet Gamma
(1D curve or 2D surface).  The solver is isothermal by design: T is one global parameter.
"""

__version__ = "0.0.1"
