import numpy as np
import matplotlib.pyplot as plt

h = 6.62607015e-34
c = 2.99792458e8
e = 1.602176634e-19
Rydberg_eV = 13.6057   

Z = 1  # hydrogen; set Z=2 for He+, Z=3 for Li2+, etc. make

series_info = {
    "Lyman":    {"n1": 1, "region": "UV"},
    "Balmer":   {"n1": 2, "region": "Visible/UV"},
    "Paschen":  {"n1": 3, "region": "IR"},
    "Brackett": {"n1": 4, "region": "IR"},
    "Pfund":    {"n1": 5, "region": "Far IR"},
}


def energy_level(n, Z=1):
    return -Rydberg_eV * Z ** 2 / n ** 2


def photon_wavelength_nm(n1, n2, Z=1):
    delta_E_eV = energy_level(n2, Z) - energy_level(n1, Z)   # positive since n2>n1
    delta_E_J = delta_E_eV * e
    lam_m = h * c / delta_E_J
    return lam_m * 1e9, delta_E_eV


def wavelength_to_rgb(lam_nm):
    if lam_nm < 380 or lam_nm > 700:
        return (0.4, 0.4, 0.4)  # grey for non-visible
    if lam_nm < 440:
        t = (lam_nm - 380) / (440 - 380)
        return (1 - t, 0, 1)
    elif lam_nm < 490:
        t = (lam_nm - 440) / (490 - 440)
        return (0, t, 1)
    elif lam_nm < 510:
        t = (lam_nm - 490) / (510 - 490)
        return (0, 1, 1 - t)
    elif lam_nm < 580:
        t = (lam_nm - 510) / (580 - 510)
        return (t, 1, 0)
    elif lam_nm < 645:
        t = (lam_nm - 580) / (645 - 580)
        return (1, 1 - t, 0)
    else:
        return (1, 0, 0)


def main():
    print(f"Hydrogenic atom, Z = {Z}")
    print(f"Ground state energy E_1 = {energy_level(1, Z):.4f} eV\n")

    fig, ax = plt.subplots(figsize=(4, 7))
    n_levels = range(1, 8)

    # Only label these levels
    labelled_levels = {1, 2, 3, 4, 5}

    # Plot levels
    for n in n_levels:
        E = energy_level(n, Z)
        ax.hlines(E, -0.3, 0.3, color="royalblue", lw=2)

        if n in labelled_levels:
            ax.text(0.45, E, f"n={n}   {E:.3f} eV",
                    va="center", ha="left", fontsize=10)

    # Ionisation limit (n = ∞)
    ax.hlines(0, -0.3, 0.3, color="grey", ls="--", lw=1.5)
    ax.text(0.45, 0, "n=∞   0 eV",
            va="center", ha="left", fontsize=10, color="grey")

    # Centre the diagram tightly
    ax.set_xlim(-0.6, 1.0)
    ax.set_xticks([])

    Emin = min(energy_level(n, Z) for n in n_levels)
    ax.set_ylim(Emin - 1, 1.5)

    ax.set_ylabel("Energy / eV")
    ax.set_title(f"Bohr Energy Levels (Z = {Z})")

    plt.tight_layout()



    fig2, ax2 = plt.subplots(figsize=(9, 6))

    all_lines = []  # (series, n1, n2, lam_nm, dE)
    for series, info in series_info.items():
        n1 = info["n1"]
        for n2 in range(n1 + 1, n1 + 9):
            lam_nm, dE = photon_wavelength_nm(n1, n2, Z)
            all_lines.append((series, n1, n2, lam_nm, dE))

    colors = plt.cm.tab10(np.linspace(0, 1, len(series_info)))
    color_map = dict(zip(series_info.keys(), colors))

    for series, n1, n2, lam_nm, dE in all_lines:
        ax2.scatter(lam_nm, dE, color=color_map[series], s=25)

    # legend (one entry per series)
    for series, col in color_map.items():
        ax2.scatter([], [], color=col, label=f"{series} (n1={series_info[series]['n1']})")
    ax2.legend()
    ax2.set_xlabel(r"$\lambda$ / nm")
    ax2.set_ylabel("Photon energy / eV")
    ax2.set_title(f"Hydrogen Emission Spectrum Lines (Z = {Z})")

    fig3, ax3 = plt.subplots(figsize=(9, 2))
    lam_range = np.linspace(380, 700, 500)
    rgb_strip = np.array([wavelength_to_rgb(l) for l in lam_range])
    ax3.imshow([rgb_strip], extent=[380, 700, 0, 1], aspect="auto")

    balmer_lines = [(n1, n2, *photon_wavelength_nm(n1, n2, Z))
                     for n1, n2 in [(2, 3), (2, 4), (2, 5), (2, 6)]]
    for n1, n2, lam_nm, dE in balmer_lines:
        if 380 <= lam_nm <= 700:
            ax3.axvline(lam_nm, color="black", lw=1.5)
            ax3.text(lam_nm, 1.05, f"{lam_nm:.0f}nm\n({n2}⟶{n1})",
                     ha="center", fontsize=7)
            print(f"Balmer line {n2} ⟶ {n1}: lambda = {lam_nm:.2f} nm, "
                  f"E = {dE:.3f} eV")

    ax3.set_xlim(380, 700)
    ax3.set_yticks([])
    ax3.set_xlabel("Wavelength / nm")
    ax3.set_title("Visible Hydrogen Spectrum (Balmer Series)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
