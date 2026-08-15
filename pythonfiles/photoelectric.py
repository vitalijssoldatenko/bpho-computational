

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

h = 6.62607015e-34
c = 2.99792458e8
e = 1.602176634e-19   # elementary charge, C (also used as eV conversion)

# work functions in eV (typical textbook values)
metals = {
    "Caesium":   2.10,
    "Sodium":    2.36,
    "Aluminium": 4.08,
    "Copper":    4.70,
    "Gold":      5.10,
    "Platinum":  5.65,
}


def stopping_voltage(f, phi_eV):
    phi_J = phi_eV * e
    V = (h * f - phi_J) / e
    return np.where(V > 0, V, np.nan)   # no photoemission below threshold


def threshold_frequency(phi_eV):
    return (phi_eV * e) / h


def main():
    stop = r"\text{stop}"
    ph = r"\phi"
    f = np.linspace(0.3e15, 2.0e15, 1000) 

    fig1, ax1 = plt.subplots(figsize=(8, 5.5))
    for name, phi in metals.items():
        V = stopping_voltage(f, phi)
        ax1.plot(f / 1e15, V, label=f"{name} (${{{ph}}}$ = {phi} eV)")
        f0 = threshold_frequency(phi)
        lam0 = c / f0 * 1e9
        print(f"{name:10s}: ${{{ph}}}$ = {phi:.2f} eV, threshold f0 = {f0/1e15:.3f} PHz, "
              f"threshold lambda0 = {lam0:.1f} nm")

    ax1.set_xlabel(r"f / PHz ($10^{15}$ Hz)")
    ax1.set_ylabel(f"$V_{{{stop}}}$ / V")
    ax1.set_title("Photoelectric Effect: Stopping Voltage vs Frequency")
    ax1.axhline(0, color="grey", lw=0.5)
    ax1.legend(fontsize=8)

    slope = h / e
    print(f"\nCommon slope of all lines = h/e = {slope:.6e} V s "
          f"(this is how h is measured experimentally)")

    lam_nm = np.linspace(100, 700, 1000)
    f_from_lam = c / (lam_nm * 1e-9)

    fig2, ax2 = plt.subplots(figsize=(8, 5.5))
    for name, phi in metals.items():
        V = stopping_voltage(f_from_lam, phi)
        ax2.plot(lam_nm, V, label=f"{name}")
    ax2.set_xlabel(r"$\lambda$ / nm")
    ax2.set_ylabel(f"$V_{{{stop}}}$ / V")
    ax2.set_title("Photoelectric Effect: Stopping Voltage vs Wavelength")
    ax2.legend(fontsize=8)


    fig3, ax3 = plt.subplots(figsize=(7, 6))
    plt.subplots_adjust(bottom=0.3)

    chosen_metal = "Sodium"
    phi0 = metals[chosen_metal]

    bar = ax3.bar(["Stopping voltage"], [0], color="orange", width=0.4)
    ax3.set_ylim(-1, 5)
    ax3.set_ylabel(f"$V_{{{stop}}}$ / V")
    ax3.set_title(f"Interactive demo: {chosen_metal} (${{{ph}}}$ = {phi0} eV)\n"
                   f"Drag the slider to change incident wavelength")
    text = ax3.text(0.5, 0.92, "", transform=ax3.transAxes, ha="center", fontsize=11)

    ax_slider = plt.axes([0.2, 0.12, 0.6, 0.04])
    lam_slider = Slider(ax_slider, r"$/lambda$ / nm", 100, 800, valinit=400)

    def update(val):
        lambd = r"\lambda"
        lam = lam_slider.val
        f_val = c / (lam * 1e-9)
        V = stopping_voltage(np.array([f_val]), phi0)[0]
        if np.isnan(V):
            bar[0].set_height(0)
            text.set_text(f"${{{lambd}}}$ = {lam:.0f} nm ⟶ below threshold; no emission")
            text.set_color("red")
        else:
            bar[0].set_height(V)
            text.set_text(f"${{{lambd}}}$ = {lam:.0f} nm ⟶ $V_{{{stop}}}$ = {V:.2f} V")
            text.set_color("green")
        fig3.canvas.draw_idle()

    lam_slider.on_changed(update)
    update(400)

    plt.show()


if __name__ == "__main__":
    main()
