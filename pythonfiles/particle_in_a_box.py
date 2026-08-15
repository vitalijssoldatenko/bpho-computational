import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button

h = 6.62607015e-34
hbar = h / (2 * np.pi)
eV = 1.602176634e-19

m_electron = 9.1093837015e-31
m_proton = 1.67262192369e-27

L_DEFAULT = 0.5e-9  

def energy_level(n, L, m):
    return (n ** 2 * h ** 2) / (8 * m * L ** 2)

def wavefunction(n, x, L):
    return np.sqrt(2 / L) * np.sin(n * np.pi * x / L)

def prob_density(n, x, L):
    return wavefunction(n, x, L) ** 2

def uncertainty_dx(n, L):
    return L * np.sqrt(1 / 12 - 1 / (2 * n ** 2 * np.pi ** 2))

def uncertainty_dp(n, L):
    return n * np.pi * hbar / L

def make_overview_figure():
    x = np.linspace(0, L_DEFAULT, 1000)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for n in [1, 2, 3]:
        E = energy_level(n, L_DEFAULT, m_electron)
        ax.plot(x / 1e-10, prob_density(n, x, L_DEFAULT),
                label=f"n = {n}   E = {E / eV:.3f} eV")
        print(f"n = {n}  E = {E / eV:.4f} eV")
    ax.set_xlabel("x / angstroms")
    ax.set_ylabel(r"Probability density $|\psi|^2$")
    ax.set_title(f"Particle in a box (overview)\nL = {L_DEFAULT/1e-9:.2f} nm, "
                 f"m = m$_e$")
    ax.legend(fontsize=9, loc="upper center")
    fig.subplots_adjust(top=0.86, bottom=0.12)
    return fig

def make_interactive_dashboard():
    fig = plt.figure(figsize=(11.5, 9.3))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[2.2, 1],
        height_ratios=[1.2, 1],
        left=0.09, right=0.97, top=0.91, bottom=0.40,
        hspace=0.45, wspace=0.32,
    )
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_unc = fig.add_subplot(gs[1, 0])
    ax_levels = fig.add_subplot(gs[:, 1])

    fig.suptitle("Particle in a Box — interactive explorer", fontsize=13, y=0.965)

    state = {"n": 1, "L": L_DEFAULT, "m": m_electron, "mass_label": "Electron"}

    (wave_line,) = ax_wave.plot([], [], color="royalblue", lw=2)
    ax_wave.set_ylabel(r"$|\psi(x)|^2$")
    ax_wave.set_xlabel("x / nm")
    ax_wave.set_title("Probability density", fontsize=10)

    n_range = np.arange(1, 16)
    ratio_curve = (uncertainty_dx(n_range, 1.0) * uncertainty_dp(n_range, 1.0)) / (hbar / 2)
    ax_unc.plot(n_range, ratio_curve, "o-", color="seagreen", ms=4,
                label=r"$\Delta x\,\Delta p\,/\,(\hbar/2)$")
    ax_unc.axhline(1.0, color="grey", ls="--", lw=1, label="Uncertainty limit")
    (unc_marker,) = ax_unc.plot([], [], "o", color="crimson", ms=10, zorder=5)
    ax_unc.set_xlabel("Quantum number n")
    ax_unc.set_ylabel(r"$\Delta x\Delta p/(\hbar/2)$")
    ax_unc.set_title("Uncertainty principle (independent of L, m)", fontsize=10)
    ax_unc.legend(fontsize=8, loc="upper right")
    ax_unc.set_xlim(0.5, 15.5)

    ax_levels.set_xlim(-0.6, 1.4)
    ax_levels.set_xticks([])
    ax_levels.set_ylabel("Energy / eV")
    ax_levels.set_title("Energy levels", fontsize=10)
    level_lines = []
    level_texts = []
    for i in range(1, 9):
        (ln,) = ax_levels.plot([-0.3, 0.3], [0, 0], color="royalblue", lw=2)
        txt = ax_levels.text(0.4, 0, f"n = {i}", va="center", fontsize=8)
        level_lines.append(ln)
        level_texts.append(txt)

    info_text = fig.text(0.09, 0.345, "", fontsize=9.5, va="top", family="monospace")

    def redraw(_=None):
        n = state["n"]
        L = state["L"]
        m = state["m"]

        x = np.linspace(0, L, 800)
        y = prob_density(n, x, L)
        wave_line.set_data(x / 1e-9, y)
        ax_wave.set_xlim(0, L / 1e-9)
        ax_wave.set_ylim(0, y.max() * 1.15 if y.max() > 0 else 1)
        ax_wave.set_title(f"Probability density — n = {n}", fontsize=10)

        dx = uncertainty_dx(n, L)
        dp = uncertainty_dp(n, L)
        ratio = dx * dp / (hbar / 2)
        unc_marker.set_data([n], [ratio])

        Es = [energy_level(i, L, m) / eV for i in range(1, 9)]
        Emax = max(Es)
        for i, (ln, txt, E) in enumerate(zip(level_lines, level_texts, Es), start=1):
            ln.set_ydata([E, E])
            txt.set_position((0.4, E))
            E_str = f"{E:.2f} eV" if E >= 0.01 else f"{E:.2e} eV"
            txt.set_text(f"n={i}  {E_str}" if i == n else f"n={i}")
            if i == n:
                ln.set_color("crimson")
                ln.set_linewidth(3)
                txt.set_fontweight("bold")
            else:
                ln.set_color("royalblue")
                ln.set_linewidth(1.5)
                txt.set_fontweight("normal")
        ax_levels.set_ylim(-0.05 * Emax, Emax * 1.15)

        E_n = energy_level(n, L, m) / eV
        info_text.set_text(
            f"n = {n}    L = {L/1e-9:.3f} nm    mass = {state['mass_label']}\n"
            f"E_n            = {E_n:.4f} eV\n"
            f"dx             = {dx:.4e} m\n"
            f"dp             = {dp:.4e} kg m/s\n"
            f"dx*dp / (hbar/2) = {ratio:.4f}  (>= 1  ✓)"
        )
        fig.canvas.draw_idle()

    ax_slider_n = fig.add_axes([0.12, 0.185, 0.55, 0.03])
    slider_n = Slider(ax_slider_n, "n", 1, 12, valinit=1, valstep=1, valfmt="%d")

    ax_slider_L = fig.add_axes([0.12, 0.115, 0.55, 0.03])
    slider_L = Slider(ax_slider_L, "L / nm", 0.1, 2.0, valinit=L_DEFAULT / 1e-9)

    ax_radio = fig.add_axes([0.76, 0.10, 0.19, 0.15])
    ax_radio.set_title("Particle mass", fontsize=9)
    radio = RadioButtons(ax_radio, ("Electron", "Proton"))

    ax_reset = fig.add_axes([0.12, 0.03, 0.14, 0.05])
    btn_reset = Button(ax_reset, "Reset")

    def on_n(val):
        state["n"] = int(val)
        redraw()

    def on_L(val):
        state["L"] = val * 1e-9
        redraw()

    def on_mass(label):
        state["mass_label"] = label
        state["m"] = m_electron if label == "Electron" else m_proton
        redraw()

    def on_reset(_):
        slider_n.reset()
        slider_L.reset()
        radio.set_active(0)

    slider_n.on_changed(on_n)
    slider_L.on_changed(on_L)
    radio.on_clicked(on_mass)
    btn_reset.on_clicked(on_reset)

    redraw()
    return fig, dict(slider_n=slider_n, slider_L=slider_L, radio=radio, btn_reset=btn_reset)

def main():
    fig1 = make_overview_figure()
    fig2, widgets = make_interactive_dashboard()
    plt.show()

if __name__ == "__main__":
    main()
