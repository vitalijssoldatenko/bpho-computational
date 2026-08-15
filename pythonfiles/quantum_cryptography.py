import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button


def p_mismatch_quantum(delta_rad):
    return np.sin(delta_rad) ** 2


def _fold_to_90(delta_rad):
    """Physical polarizer angles repeat every 180 deg (pi rad); fold the
    mismatch angle into [-pi/2, pi/2] before applying the linear classical
    model, which is only defined on that range."""
    d = np.mod(delta_rad + np.pi / 2, np.pi) - np.pi / 2
    return d


def p_mismatch_classical(delta_rad):
    d = _fold_to_90(delta_rad)
    return 2 * np.abs(d) / np.pi

def make_comparison_figure():
    delta_deg = np.linspace(-90, 90, 400)
    delta_rad = np.radians(delta_deg)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(delta_deg, p_mismatch_quantum(delta_rad), label="Quantum: " + r"$\sin^2(\Delta)$")
    ax.plot(delta_deg, p_mismatch_classical(delta_rad),
            label="Classical hidden-variable: " + r"$2|\Delta|/\pi$")
    ax.set_xlabel(r"Detector mismatch angle $\Delta = \theta_B - \theta_A$ / degrees")
    ax.set_ylabel("Probability of mismatched outcome")
    ax.set_title("Quantum vs Classical Mismatch Probability")
    ax.legend(fontsize=9)
    fig.subplots_adjust(top=0.90, bottom=0.12)

    gap = p_mismatch_classical(np.radians(22.5)) - p_mismatch_quantum(np.radians(22.5))
    print(f"At Delta = 22.5 deg: quantum = {p_mismatch_quantum(np.radians(22.5)):.4f}, "
          f"classical = {p_mismatch_classical(np.radians(22.5)):.4f}, gap = {gap:.4f}")
    return fig

def make_interactive_calculator():
    delta_deg = np.linspace(-90, 90, 400)
    delta_rad = np.radians(delta_deg)

    fig = plt.figure(figsize=(10.5, 12.0))
    fig.suptitle("Quantum Cryptography — interactive calculator", fontsize=13, y=0.975)

    ax_curve = fig.add_axes([0.11, 0.72, 0.83, 0.21])
    ax_curve.plot(delta_deg, p_mismatch_quantum(delta_rad), label="Quantum: " + r"$\sin^2(\Delta)$")
    ax_curve.plot(delta_deg, p_mismatch_classical(delta_rad), label="Classical: " + r"$2|\Delta|/\pi$")
    (marker_q,) = ax_curve.plot([], [], "o", color="crimson", ms=9, zorder=5)
    (marker_c,) = ax_curve.plot([], [], "o", color="darkviolet", ms=9, zorder=5)
    ax_curve.set_xlabel(r"$\Delta = \theta_B - \theta_A$ / degrees")
    ax_curve.set_ylabel("P(mismatch)")
    ax_curve.set_title("Mismatch probability", fontsize=10)
    ax_curve.legend(fontsize=8, loc="upper center")

    ax_a = fig.add_axes([0.08, 0.42, 0.35, 0.22], projection="polar")
    ax_b = fig.add_axes([0.55, 0.42, 0.35, 0.22], projection="polar")

    def style_dial(ax, title):
        ax.set_theta_zero_location("E")
        ax.set_rticks([])
        ax.set_title(title, fontsize=10, pad=16)

    style_dial(ax_a, "Detector A")
    style_dial(ax_b, "Detector B")

    theta_A0, theta_B0 = 0.0, 22.5
    (line_A,) = ax_a.plot([np.radians(theta_A0), np.radians(theta_A0) + np.pi], [1, 1],
                          color="crimson", lw=3)
    (line_B,) = ax_b.plot([np.radians(theta_B0), np.radians(theta_B0) + np.pi], [1, 1],
                          color="darkviolet", lw=3)

    info_text = fig.text(0.11, 0.335, "", fontsize=10, va="top", family="monospace")

    def redraw(_=None):
        theta_A = slider_A.val
        theta_B = slider_B.val
        d_deg_raw = theta_B - theta_A
        delta = np.radians(d_deg_raw)
        d_deg_folded = np.degrees(_fold_to_90(delta))

        line_A.set_data([np.radians(theta_A), np.radians(theta_A) + np.pi], [1, 1])
        line_B.set_data([np.radians(theta_B), np.radians(theta_B) + np.pi], [1, 1])

        P_q = p_mismatch_quantum(delta)
        P_c = p_mismatch_classical(delta)
        marker_q.set_data([d_deg_folded], [P_q])
        marker_c.set_data([d_deg_folded], [P_c])

        info_text.set_text(
            f"theta_A = {theta_A:6.1f} deg    theta_B = {theta_B:6.1f} deg\n"
            f"Delta   = {d_deg_raw:6.1f} deg  (folded: {d_deg_folded:6.1f} deg)\n"
            f"P(mismatch) quantum   = {P_q:.4f}\n"
            f"P(mismatch) classical = {P_c:.4f}\n"
            f"Bell-test gap (quantum-classical) = {P_q - P_c:+.4f}"
        )
        fig.canvas.draw_idle()

    ax_slider_A = fig.add_axes([0.18, 0.19, 0.68, 0.03])
    slider_A = Slider(ax_slider_A, r"$\theta_A$ / deg", 0, 180, valinit=theta_A0)

    ax_slider_B = fig.add_axes([0.18, 0.13, 0.68, 0.03])
    slider_B = Slider(ax_slider_B, r"$\theta_B$ / deg", 0, 180, valinit=theta_B0)

    ax_reset = fig.add_axes([0.42, 0.05, 0.16, 0.045])
    btn_reset = Button(ax_reset, "Reset")

    def on_reset(_):
        slider_A.reset()
        slider_B.reset()

    slider_A.on_changed(redraw)
    slider_B.on_changed(redraw)
    btn_reset.on_clicked(on_reset)

    redraw()
    return fig, dict(slider_A=slider_A, slider_B=slider_B, btn_reset=btn_reset)

def main():
    fig1 = make_comparison_figure()
    fig2, widgets = make_interactive_calculator()
    plt.show()

if __name__ == "__main__":
    main()
