import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.special import genlaguerre
from skimage.measure import marching_cubes
try:
    from scipy.special import sph_harm_y   
    def spherical_harmonic(l, m, theta, phi):
        return sph_harm_y(l, m, theta, phi)
except ImportError:
    from scipy.special import sph_harm     
    def spherical_harmonic(l, m, theta, phi):
        return sph_harm(m, l, phi, theta)
from mpl_toolkits.mplot3d import Axes3D  

a0_m = 5.29177210903e-11   
a0_A = a0_m * 1e10         

SPEC_LABEL = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g", 5: "h"}


def radial_wavefunction(n, l, r_A, Z=1):
    a0 = a0_A / Z
    rho = 2 * r_A / (n * a0)
    norm = np.sqrt((2 / (n * a0)) ** 3 * math.factorial(n - l - 1)
                    / (2 * n * math.factorial(n + l)))
    L = genlaguerre(n - l - 1, 2 * l + 1)(rho)
    return norm * np.exp(-rho / 2) * rho ** l * L


def psi_nlm(n, l, m, x, y, z, Z=1):
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    r_safe = np.where(r == 0, 1e-12, r)
    theta = np.arccos(np.clip(z / r_safe, -1, 1))   
    phi = np.arctan2(y, x)

    R = radial_wavefunction(n, l, r_safe, Z)
    Y = spherical_harmonic(l, m, theta, phi)
    return R * Y


def energy_level(n, Z=1):
    return -13.6057 * Z ** 2 / n ** 2


def mean_radius(n, l, Z=1):
    """<r> for a hydrogenic eigenstate -- used only to auto-scale the plots."""
    return (a0_A / (2 * Z)) * (3 * n ** 2 - l * (l + 1))


def orbital_label(n, l, m):
    return f"{n}{SPEC_LABEL.get(l, f'l={l}')}  (m = {m:+d})" if m != 0 else f"{n}{SPEC_LABEL.get(l, f'l={l}')}"

def make_interactive_dashboard():
    fig = plt.figure(figsize=(13, 9.5))
    fig.suptitle("Hydrogenic Orbitals — interactive explorer", fontsize=13, y=0.975)

    ax_2d = fig.add_axes([0.07, 0.44, 0.38, 0.40])
    ax_3d = fig.add_axes([0.52, 0.44, 0.44, 0.40], projection="3d")

    fig.text(0.5, 0.905, "Outer faint shell = 8% of peak density   |   inner shell = 35% of peak density",
              ha="center", va="top", fontsize=9)

    info_text = fig.text(0.07, 0.375, "", fontsize=10, va="top", family="monospace")

    state = {"n": 3, "l": 2, "m": 0, "Z": 1, "updating": False}

    quadmesh_holder = {"qm": None}

    def draw_2d(n, l, m, Z):
        extent = max(4.0, 2.6 * mean_radius(n, l, Z))
        grid_pts = 260
        xs = np.linspace(-extent, extent, grid_pts)
        zs = np.linspace(-extent, extent, grid_pts)
        X, Zg = np.meshgrid(xs, zs)
        psi_slice = psi_nlm(n, l, m, X, np.zeros_like(X), Zg, Z)
        density = np.abs(psi_slice) ** 2

        ax_2d.clear()
        dmax = density.max()
        if dmax < 1e-20:
            ax_2d.set_facecolor("black")
            ax_2d.text(0.5, 0.5, "density ≈ 0 in this plane", color="white",
                       ha="center", va="center", transform=ax_2d.transAxes, fontsize=10)
            im = None
        else:
            im = ax_2d.pcolormesh(X, Zg, density, cmap="inferno", shading="auto", vmin=0, vmax=dmax)
        ax_2d.set_xlabel("x / angstroms")
        ax_2d.set_ylabel("z / angstroms")
        ax_2d.set_aspect("equal")
        ax_2d.set_title("x-z plane slice (y = 0)", fontsize=10)
        return im

    def draw_3d(n, l, m, Z):
        extent = max(4.0, 2.6 * mean_radius(n, l, Z))
        ng = 64
        xs = np.linspace(-extent, extent, ng)
        X, Y, Zc = np.meshgrid(xs, xs, xs, indexing="ij")
        psi = psi_nlm(n, l, m, X, Y, Zc, Z)
        density = np.abs(psi) ** 2
        dmax = density.max()
        spacing = xs[1] - xs[0]

        ax_3d.clear()
        for lev_frac, alpha in ((0.35, 0.85), (0.08, 0.18)):
            level = dmax * lev_frac
            if level <= 0 or level >= dmax:
                continue
            try:
                verts, faces, _, _ = marching_cubes(density, level=level,
                                                      spacing=(spacing, spacing, spacing))
            except (ValueError, RuntimeError):
                continue
            verts = verts + xs[0]
            ax_3d.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2],
                                color="mediumorchid", alpha=alpha, shade=True,
                                linewidth=0, antialiased=True)

        ax_3d.set_xlim(-extent, extent)
        ax_3d.set_ylim(-extent, extent)
        ax_3d.set_zlim(-extent, extent)
        ax_3d.set_box_aspect((1, 1, 1))
        ax_3d.set_xlabel("x / Å", labelpad=2)
        ax_3d.set_ylabel("y / Å", labelpad=2)
        ax_3d.set_zlabel("z / Å", labelpad=2)
        ax_3d.set_title(f"3D isosurface — {orbital_label(n, l, m)}", fontsize=10)

    def redraw():
        n, l, m, Z = state["n"], state["l"], state["m"], state["Z"]
        draw_2d(n, l, m, Z)
        draw_3d(n, l, m, Z)

        E = energy_level(n, Z)
        rmean = mean_radius(n, l, Z)
        info_text.set_text(
            f"n = {n}   l = {l}   m = {m}   Z = {Z}     orbital: {orbital_label(n, l, m)}\n"
            f"E_n = {E:.4f} eV     <r> = {rmean:.3f} angstroms"
        )
        fig.canvas.draw_idle()

    def on_change(_=None):
        if state["updating"]:
            return
        state["updating"] = True
        try:
            n = int(round(slider_n.val))
            l_max = n - 1
            l = int(round(slider_l.val))
            l = max(0, min(l, l_max))
            m = int(round(slider_m.val))
            m = max(-l, min(l, m))
            Z = int(round(slider_Z.val))

            new_lmax = max(l_max, 0.01)
            if slider_l.valmax != new_lmax:
                slider_l.valmax = new_lmax
                slider_l.ax.set_xlim(slider_l.valmin, new_lmax)
            if int(round(slider_l.val)) != l:
                slider_l.set_val(l)

            new_mrange = max(l, 0.01)
            if slider_m.valmin != -new_mrange or slider_m.valmax != new_mrange:
                slider_m.valmin = -new_mrange
                slider_m.valmax = new_mrange
                slider_m.ax.set_xlim(-new_mrange, new_mrange)
            if int(round(slider_m.val)) != m:
                slider_m.set_val(m)

            state["n"], state["l"], state["m"], state["Z"] = n, l, m, Z
            redraw()
        finally:
            state["updating"] = False

    ax_slider_n = fig.add_axes([0.10, 0.310, 0.35, 0.03])
    slider_n = Slider(ax_slider_n, "n", 1, 5, valinit=state["n"], valstep=1, valfmt="%d")

    ax_slider_l = fig.add_axes([0.10, 0.250, 0.35, 0.03])
    slider_l = Slider(ax_slider_l, "l", 0, max(state["n"] - 1, 0.01), valinit=state["l"], valstep=1, valfmt="%d")

    ax_slider_m = fig.add_axes([0.10, 0.190, 0.35, 0.03])
    slider_m = Slider(ax_slider_m, "m", -max(state["l"], 0.01), max(state["l"], 0.01),
                       valinit=state["m"], valstep=1, valfmt="%d")

    ax_slider_Z = fig.add_axes([0.10, 0.130, 0.35, 0.03])
    slider_Z = Slider(ax_slider_Z, "Z", 1, 3, valinit=state["Z"], valstep=1, valfmt="%d")

    ax_reset = fig.add_axes([0.10, 0.055, 0.14, 0.045])
    btn_reset = Button(ax_reset, "Reset")

    def on_reset(_):
        state["updating"] = True
        slider_Z.set_val(1)
        slider_n.set_val(3)
        state["updating"] = False
        slider_l.valmax = max(2, 0.01)
        slider_l.ax.set_xlim(0, 2)
        slider_l.set_val(2)
        on_change()

    slider_n.on_changed(on_change)
    slider_l.on_changed(on_change)
    slider_m.on_changed(on_change)
    slider_Z.on_changed(on_change)
    btn_reset.on_clicked(on_reset)

    redraw()
    return fig, dict(slider_n=slider_n, slider_l=slider_l, slider_m=slider_m,
                      slider_Z=slider_Z, btn_reset=btn_reset)


def main():
    fig, widgets = make_interactive_dashboard()
    plt.show()


if __name__ == "__main__":
    main()
