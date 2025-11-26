import ctypes
import numpy as np


c_int = ctypes.c_int
c_double = ctypes.c_double
c_bool = ctypes.c_bool
c_double_p = ctypes.POINTER(c_double)

ND_POINTER_1 = np.ctypeslib.ndpointer(dtype=c_double, ndim=1, flags="C")
ND_POINTER_2 = np.ctypeslib.ndpointer(dtype=c_double, ndim=2, flags="C_CONTIGUOUS")

Pi0ArgTypes = [ND_POINTER_2, c_int, c_double, c_double, c_double, c_double, c_double, c_double, c_double, c_double, c_double, c_double,
            c_double_p, c_double_p]

PimArgTypes = [c_double, c_double, c_double, c_double, c_double, c_double, c_int, c_double_p, c_double_p]

BremArgTypes = [ND_POINTER_2, c_int, c_double, c_double, c_double, c_double, c_double, c_double, c_int, c_bool,
            c_double_p, c_double_p, c_double_p]


handle = ctypes.CDLL('pyCEvNS/flux_ctypes.so')
handle.generate_pi0.argtypes = Pi0ArgTypes
handle.generate_pim.argtypes = PimArgTypes
handle.generate_brem.argtypes = BremArgTypes

handle.generate_pi0.restype = c_int
handle.generate_pim.restype = c_int
handle.generate_brem.restype = c_int


def simulate_pi0(pion_flux, dm_m, dp_m, meson_mass, epsilon, life_time, det_dist, det_direc, det_width, pot_mu, pot_sigma):
    pi0_dist_size = pion_flux.shape[0]
    full_size = 4*pi0_dist_size

    time = np.empty(full_size, dtype=np.float64)
    energy = np.empty(full_size, dtype=np.float64)

    time_pointer = time.ctypes.data_as(c_double_p)
    energy_pointer = energy.ctypes.data_as(c_double_p)

    pion_flux = np.ascontiguousarray(pion_flux)
    ticks = handle.generate_pi0(pion_flux, pi0_dist_size, dm_m, dp_m, meson_mass, epsilon, life_time, det_dist, det_direc,
                               det_width, pot_mu, pot_sigma, time_pointer, energy_pointer)
    return time[:ticks], energy[:ticks]


def simulate_pim(dm_m, dp_m, life_time, det_dist, pot_mu, pot_sigma, sampling_size):
    full_size = 2*sampling_size

    time = np.empty(full_size, dtype=np.float64)
    energy = np.empty(full_size, dtype=np.float64)

    time_pointer = time.ctypes.data_as(c_double_p)
    energy_pointer = energy.ctypes.data_as(c_double_p)

    ticks = handle.generate_pim(dm_m, dp_m, life_time, det_dist, pot_mu, pot_sigma, sampling_size, time_pointer, energy_pointer)
    return time[:ticks], energy[:ticks]


def simulate_brem(photon_flux, photon_flux_size, dm_m, dp_m, life_time, det_dist, pot_mu, pot_sigma, sampling_size, supp):
    photon_flux_size = photon_flux.shape[0]
    full_size = 4*photon_flux_size*sampling_size

    time = np.empty(full_size, dtype=np.float64)
    energy = np.empty(full_size, dtype=np.float64)
    weight = np.empty(full_size, dtype=np.float64)

    time_pointer = time.ctypes.data_as(c_double_p)
    energy_pointer = energy.ctypes.data_as(c_double_p)
    weight_pointer = weight.ctypes.data_as(c_double_p)

    ticks = handle.generate_brem(photon_flux, photon_flux_size, dm_m, dp_m, life_time, det_dist, pot_mu, pot_sigma, sampling_size, supp,
                               time_pointer, energy_pointer, weight_pointer)
    return time[:ticks], energy[:ticks], weight[:ticks]