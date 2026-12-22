"""Units: what 1 means in the code, and the conversion to physical units.

One species: momentum in m c, energy and temperature in m c^2 (theta = kT / m c^2), f normalised to mass 1 for the density n_0.
Several species (species, eq:Qab): each in its own four-velocity u = p / (m_a c), g_a = (m_a c)^3 f_a; masses mu_a = m_a / m_1; temperatures T in m_1 c^2,
so the parameter of the basis of species a is theta_a = T / mu_a; densities in n_0.

Time is in units of m_1^2 c^2 / (C_11 n_0). With C_11 = q^4 ln(Lambda) / (8 pi eps_0^2 c), the constant for which C_11 Phi is the Landau kernel
q^4 ln(Lambda) / (8 pi eps_0^2) (I - g g^T / |g|^2) / |g| of the velocity g = v_p - v_q at small momenta, and q = e, m_1 = m_e, this is
    t_0 = 1 / (2 pi r_e^2 c n_0 ln(Lambda)),   r_e = e^2 / (4 pi eps_0 m_e c^2).
tests/checks.py (units) compares it with Braginskii's rate of energy exchange in SI units."""
import numpy as np
from scipy.constants import physical_constants, speed_of_light

ELECTRON_REST_ENERGY = physical_constants['electron mass energy equivalent in MeV'][0] * 1e6      # eV
ELECTRON_RADIUS = physical_constants['classical electron radius'][0]                             # m
MU_PROTON, MU_ALPHA = 1836.15267, 7294.29954                                                      # masses over the electron's


def theta(kT, mu=1.):
    """kT / (m c^2) for kT in eV and a particle of mu electron masses."""
    return kT / (mu * ELECTRON_REST_ENERGY)


def time_unit(density, coulomb_log):
    """The time unit t_0 in seconds, for electrons as the reference species; density n_0 in m^-3."""
    return 1 / (2 * np.pi * ELECTRON_RADIUS**2 * speed_of_light * density * coulomb_log)
