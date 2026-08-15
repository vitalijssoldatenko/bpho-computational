

import numpy as np
import matplotlib.pyplot as plt

h = 6.62607015e-34      # Planck constant, J s
c = 2.99792458e8        # speed of light, m/s
kB = 1.380649e-23       # Boltzmann constant, J/K
R = 8.314462618         # gas constant, J / (mol K)


def planck_B(wavelength_m, T):
    x = (h * c) / (wavelength_m * kB * T)
    with np.errstate(over="ignore"):
        denom = np.exp(np.minimum(x, 700)) - 1
    B = (2 * h * c ** 2) / (wavelength_m ** 5 * denom)
    B[x > 700] = 0.0
    return B


def wien_peak_nm(T):
    b = 2.8977719e-3  # m K
    return (b / T) * 1e9


def einstein_Cv(T, theta_E):
    """Einstein molar heat capacity, J / (mol K)."""
    u = theta_E / T
    u_safe = np.minimum(u, 700)          # avoid overflow for T -> 0
    eu = np.exp(u_safe)
    with np.errstate(over="ignore", invalid="ignore"):
        Cv = 3 * R * u_safe ** 2 * eu / (eu - 1) ** 2
    Cv = np.where(u > 700, 0.0, Cv)      # Cv -> 0 as T -> 0, as expected
    return Cv


def main():
    temperatures = [4000, 5000, 6000]   # K  (Sun-like temperatures)
    wavelengths_nm = np.linspace(50, 3000, 2000)
    wavelengths_m = wavelengths_nm * 1e-9

    fig1, ax1 = plt.subplots(figsize=(8, 5.5))
    for T in temperatures:
        B = planck_B(wavelengths_m, T)
        ax1.plot(wavelengths_nm, B * 1e-9, label=f"T = {T} K")  # per nm
        lam_peak = wien_peak_nm(T)
        print(f"T = {T} K  ->  Wien peak lambda_max = {lam_peak:.1f} nm")

    ax1.set_xlabel("Wavelength / nm")
    ax1.set_ylabel(r"Spectral irradiance $B(\lambda,T)$ / W m$^{-2}$ nm$^{-1}$ sr$^{-1}$")
    ax1.set_title("Planck Black Body Radiation Spectrum")
    ax1.axvspan(380, 700, color="yellow", alpha=0.15, label="visible range")
    ax1.legend()

    materials = {
        r"Gold ($\theta_E \sim 170 K$)": 170,
        r"Copper ($\theta_E \sim 240 K$)": 240,
        r"Iron ($\theta_E \sim 330 K$)": 330,
        r"Diamond ($\theta_E \sim 1320 K$)": 1320,
    }

    T_range = np.linspace(1, 1500, 1000)

    fig2, ax2 = plt.subplots(figsize=(8, 5.5))
    for label, theta_E in materials.items():
        Cv = einstein_Cv(T_range, theta_E)
        ax2.plot(T_range, Cv, label=label)

    ax2.axhline(3 * R, color="grey", ls="--", lw=1, label="Dulong-Petit limit (3R)")
    ax2.set_xlabel("Temperature T / K")
    ax2.set_ylabel(r"Molar heat capacity $C_v$ / J mol$^{-1}$ K$^{-1}$")
    ax2.set_title("Einstein Model of Molar Heat Capacity of Solids")
    ax2.legend()

    print(f"\nDulong-Petit limit 3R = {3*R:.3f} J/(mol K)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
