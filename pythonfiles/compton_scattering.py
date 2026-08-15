import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

h = 6.62607015e-34
c = 2.99792458e8
m_e = 9.1093837015e-31
e = 1.602176634e-19

compton_wavelength = h / (m_e * c)


def wavelength_shift(theta):
    return compton_wavelength * (1 - np.cos(theta))


def scattered_wavelength(lam0, theta):
    return lam0 + wavelength_shift(theta)


def electron_recoil_angle(lam0, theta):
    nu = c / lam0
    with np.errstate(divide="ignore", invalid="ignore"):
        cot_phi = (1 + h * nu / (m_e * c ** 2)) * np.tan(theta / 2)
    phi = np.arctan(1 / cot_phi)
    phi = np.where(phi < 0, phi + np.pi, phi)
    return phi


def electron_recoil_speed(lam0, theta):
    lam1 = scattered_wavelength(lam0, theta)
    KE = h * c * (1 / lam0 - 1 / lam1)
    gamma = 1 + KE / (m_e * c ** 2)
    v = c * np.sqrt(1 - 1 / gamma ** 2)
    return v

def make_overview_figures():
    theta = np.linspace(0.001, np.pi, 500)
    wavelengths_nm = {
        "0.010 nm (hard X-ray)": 0.010e-9,
        "0.050 nm": 0.050e-9,
        "0.100 nm": 0.100e-9,
    }

    print(f"Compton wavelength h/(m_e c) = {compton_wavelength * 1e12:.4f} pm\n")

    fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 11))
    fig1.subplots_adjust(left=0.14, right=0.96, top=0.94, bottom=0.06, hspace=0.55)

    for label, lam0 in wavelengths_nm.items():
        frac_shift = wavelength_shift(theta) / lam0
        ax1.plot(np.degrees(theta), frac_shift, label=label)
    ax1.set_xlabel(r"Photon scattering angle $\theta$ / degrees")
    ax1.set_ylabel(r"$\Delta\lambda / \lambda$")
    ax1.set_title("Fractional Wavelength Shift", fontsize=11)
    ax1.legend(fontsize=8)

    for label, lam0 in wavelengths_nm.items():
        v = electron_recoil_speed(lam0, theta)
        ax2.plot(np.degrees(theta), v / c, label=label)
        v_max = electron_recoil_speed(lam0, np.array([np.pi]))[0]
        print(f"{label}: max electron recoil speed (theta=180 deg) = {v_max/c:.4f} c")
    ax2.set_xlabel(r"Photon scattering angle $\theta$ / degrees")
    ax2.set_ylabel(r"$v / c$")
    ax2.set_title("Electron Recoil Speed", fontsize=11)
    ax2.legend(fontsize=8)

    for label, lam0 in wavelengths_nm.items():
        phi = electron_recoil_angle(lam0, theta)
        ax3.plot(np.degrees(theta), np.degrees(phi), label=label)
    ax3.set_xlabel(r"Photon scattering angle $\theta$ / degrees")
    ax3.set_ylabel(r"$\phi$ / degrees")
    ax3.set_title("Electron Recoil Angle", fontsize=11)
    ax3.legend(fontsize=8)

    fig1.suptitle("Compton Scattering — overview", fontsize=13, y=0.985)
    return fig1

def make_interactive_dashboard():
    theta = np.linspace(0.001, np.pi, 500)

    fig = plt.figure(figsize=(9.5, 10.5))
    gs = fig.add_gridspec(
        3, 1,
        left=0.13, right=0.95, top=0.92, bottom=0.33, hspace=0.65,
    )
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    fig.suptitle("Compton Scattering — interactive calculator", fontsize=13, y=0.965)

    (line1,) = ax1.plot(np.degrees(theta), np.zeros_like(theta), color="royalblue")
    (marker1,) = ax1.plot([], [], "o", color="crimson", ms=8, zorder=5)
    ax1.set_ylabel(r"$\Delta\lambda/\lambda$")
    ax1.set_title("Fractional wavelength shift", fontsize=10)

    (line2,) = ax2.plot(np.degrees(theta), np.zeros_like(theta), color="darkorange")
    (marker2,) = ax2.plot([], [], "o", color="crimson", ms=8, zorder=5)
    ax2.set_ylabel(r"$v/c$")
    ax2.set_title("Electron recoil speed", fontsize=10)

    (line3,) = ax3.plot(np.degrees(theta), np.zeros_like(theta), color="seagreen")
    (marker3,) = ax3.plot([], [], "o", color="crimson", ms=8, zorder=5)
    ax3.set_xlabel(r"Photon scattering angle $\theta$ / degrees")
    ax3.set_ylabel(r"$\phi$ / degrees")
    ax3.set_title("Electron recoil angle", fontsize=10)

    info_text = fig.text(0.13, 0.275, "", fontsize=9.5, va="top", family="monospace")

    state = {"lam0": 0.010e-9, "theta_deg": 90.0}

    def redraw(_=None):
        lam0 = state["lam0"]
        theta_sel = np.radians(state["theta_deg"])

        frac_shift = wavelength_shift(theta) / lam0
        v = electron_recoil_speed(lam0, theta) / c
        phi = np.degrees(electron_recoil_angle(lam0, theta))

        line1.set_ydata(frac_shift)
        line2.set_ydata(v)
        line3.set_ydata(phi)

        for ax, y in ((ax1, frac_shift), (ax2, v), (ax3, phi)):
            ax.set_xlim(0, 180)
            ymin, ymax = np.nanmin(y), np.nanmax(y)
            pad = 0.08 * (ymax - ymin if ymax > ymin else 1)
            ax.set_ylim(ymin - pad, ymax + pad)

        fs_sel = wavelength_shift(theta_sel) / lam0
        v_sel = electron_recoil_speed(lam0, np.array([theta_sel]))[0] / c
        phi_sel = np.degrees(electron_recoil_angle(lam0, np.array([theta_sel])))[0]

        marker1.set_data([state["theta_deg"]], [fs_sel])
        marker2.set_data([state["theta_deg"]], [v_sel])
        marker3.set_data([state["theta_deg"]], [phi_sel])

        lam1 = scattered_wavelength(lam0, theta_sel)
        info_text.set_text(
            f"lambda0 = {lam0*1e12:.2f} pm    theta = {state['theta_deg']:.1f} deg\n"
            f"lambda' (scattered) = {lam1*1e12:.4f} pm\n"
            f"Delta lambda / lambda = {fs_sel:.5f}\n"
            f"electron recoil speed v/c = {v_sel:.5f}\n"
            f"electron recoil angle phi = {phi_sel:.2f} deg"
        )
        fig.canvas.draw_idle()

    ax_slider_lam = fig.add_axes([0.16, 0.14, 0.68, 0.03])
    slider_lam = Slider(ax_slider_lam, r"$\lambda_0$ / pm", 1.0, 200.0, valinit=state["lam0"] * 1e12)

    ax_slider_theta = fig.add_axes([0.16, 0.08, 0.68, 0.03])
    slider_theta = Slider(ax_slider_theta, r"$\theta$ / deg", 0.1, 180.0, valinit=state["theta_deg"])

    def on_lam(val):
        state["lam0"] = val * 1e-12
        redraw()

    def on_theta(val):
        state["theta_deg"] = val
        redraw()

    slider_lam.on_changed(on_lam)
    slider_theta.on_changed(on_theta)

    redraw()
    return fig, dict(slider_lam=slider_lam, slider_theta=slider_theta)


def main():
    fig1 = make_overview_figures()
    fig2, widgets = make_interactive_dashboard()
    plt.show()


if __name__ == "__main__":
    main()
