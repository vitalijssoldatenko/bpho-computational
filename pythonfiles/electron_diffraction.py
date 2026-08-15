import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

h = 6.62607015e-34
e = 1.602176634e-19
m_e = 9.1093837015e-31

R_DEFAULT = 65e-3   

d_spacings = {
    "Inner ring (d = 0.213 nm)": 0.213e-9,
    "Outer ring (d = 0.123 nm)": 0.123e-9,
}

def de_broglie_wavelength(V):
    p = np.sqrt(2 * m_e * e * V)
    return h / p

def bragg_angle(lam, d):
    """theta such that lambda = 2 d sin(theta); phi = 2*theta."""
    with np.errstate(invalid="ignore"):
        theta = np.arcsin(np.clip(lam / (2 * d), -1, 1))
    return theta

def ring_radius(phi, r=R_DEFAULT):
    return r * np.sin(phi)

def make_analysis_figures():
    voltages = np.linspace(1000, 5000, 400)   

    fig1, ax1 = plt.subplots(figsize=(8, 5.5))
    for label, d in d_spacings.items():
        lam = de_broglie_wavelength(voltages)
        theta = bragg_angle(lam, d)
        phi = 2 * theta
        x = ring_radius(phi)
        ax1.plot(voltages / 1000, x * 1000, label=label)
    ax1.set_xlabel("Accelerating voltage V / kV")
    ax1.set_ylabel("Ring radius x / mm")
    ax1.set_title("Electron Diffraction: Ring Radius vs Accelerating Voltage")
    ax1.legend(fontsize=9)
    fig1.subplots_adjust(top=0.90, bottom=0.12)

    fig2, ax2 = plt.subplots(figsize=(7, 6))
    for label, d in d_spacings.items():
        lam = de_broglie_wavelength(voltages)
        theta = bragg_angle(lam, d)
        phi = 2 * theta
        y = 1.0 / np.sqrt(voltages)
        ax2.plot(np.sin(phi / 2), y, label=label)
        slope_theory = h / (2 * d * np.sqrt(2 * m_e * e))
        print(f"{label}: theory slope of 1/sqrt(V) vs sin(phi/2) = {slope_theory:.4e}")
    ax2.set_xlabel(r"$\sin(\phi/2)$")
    ax2.set_ylabel(r"$1/\sqrt{V}$  /  $V^{-1/2}$")
    ax2.set_title("Model Check: de Broglie + Bragg Prediction")
    ax2.legend(fontsize=9)
    fig2.subplots_adjust(top=0.90, bottom=0.12)

    return fig1, fig2

def make_interactive_demo():
    fig = plt.figure(figsize=(7.5, 9.8))
    ax = fig.add_axes([0.14, 0.47, 0.78, 0.40])   
    ax.set_xlim(-90, 90)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xlabel("x / mm")
    ax.set_ylabel("y / mm")
    ax.set_facecolor("black")

    fig.suptitle("Electron Diffraction — interactive demo", fontsize=13, y=0.975)
    fig.text(0.5, 0.925, "Drag the sliders to change voltage, screen radius, or lattice spacing",
              ha="center", va="top", fontsize=9.5)

    ax.plot(0, 0, "w+", ms=10)

    ring_colors = ["limegreen", "deepskyblue"]
    ring_patches = []
    for color in ring_colors:
        (circle,) = ax.plot([], [], color=color, lw=2)
        ring_patches.append(circle)
    (custom_circle,) = ax.plot([], [], color="orangered", lw=2, ls="--")

    info_text = fig.text(0.14, 0.395, "", fontsize=9.5, va="top", family="monospace", color="black")

    theta_grid = np.linspace(0, 2 * np.pi, 200)
    state = {"V": 3000.0, "r": R_DEFAULT, "d_custom": 0.150e-9}

    def redraw(_=None):
        V = state["V"]
        r = state["r"]
        lam = de_broglie_wavelength(V)

        lines = [f"V = {V/1000:.2f} kV      lambda = {lam*1e12:.2f} pm      r = {r*1000:.1f} mm"]
        for circle, (label, d) in zip(ring_patches, d_spacings.items()):
            theta = bragg_angle(lam, d)
            phi = 2 * theta
            x = ring_radius(phi, r) * 1000
            circle.set_data(x * np.cos(theta_grid), x * np.sin(theta_grid))
            lines.append(f"{label.split('(')[0].strip():<11s} x = {x:6.2f} mm")

        theta_c = bragg_angle(lam, state["d_custom"])
        phi_c = 2 * theta_c
        x_c = ring_radius(phi_c, r) * 1000
        custom_circle.set_data(x_c * np.cos(theta_grid), x_c * np.sin(theta_grid))
        lines.append(f"Custom d={state['d_custom']*1e9:.3f} nm   x = {x_c:6.2f} mm")

        info_text.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    ax_slider_V = fig.add_axes([0.20, 0.235, 0.65, 0.03])
    slider_V = Slider(ax_slider_V, "V / kV", 1.0, 5.0, valinit=state["V"] / 1000)

    ax_slider_r = fig.add_axes([0.20, 0.175, 0.65, 0.03])
    slider_r = Slider(ax_slider_r, "r / mm", 40.0, 100.0, valinit=state["r"] * 1000)

    ax_slider_d = fig.add_axes([0.20, 0.115, 0.65, 0.03])
    slider_d = Slider(ax_slider_d, "custom d / nm", 0.080, 0.300, valinit=state["d_custom"] * 1e9)
    def on_V(val):
        state["V"] = val * 1000
        redraw()

    def on_r(val):
        state["r"] = val / 1000
        redraw()

    def on_d(val):
        state["d_custom"] = val * 1e-9
        redraw()

    slider_V.on_changed(on_V)
    slider_r.on_changed(on_r)
    slider_d.on_changed(on_d)

    redraw()
    return fig, dict(slider_V=slider_V, slider_r=slider_r, slider_d=slider_d)


def main():
    fig1, fig2 = make_analysis_figures()
    fig3, widgets = make_interactive_demo()
    plt.show()


if __name__ == "__main__":
    main()
