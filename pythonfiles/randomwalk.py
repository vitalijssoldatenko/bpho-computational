import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

'''

'''

s = 1.0

SEED = 500
WALKS = 8
N = 1000



def random_walk(n_steps, step_size, rng):
    theta = rng.uniform(0, 2*np.pi, size=n_steps)

    dx = step_size * np.cos(theta)
    dy = step_size * np.sin(theta)

    x = np.concatenate(([0.0], np.cumsum(dx)))
    y = np.concatenate(([0.0], np.cumsum(dy)))

    return x, y


fig, ax = plt.subplots(figsize=(11, 9))
fig.subplots_adjust(bottom=0.25)


fig2, ax2 = plt.subplots(figsize=(7, 5))
fig2.subplots_adjust(left=0.12, right=0.97, bottom=0.12, top=0.90)


ax_seed = fig.add_axes([0.15, 0.13, 0.70, 0.03])
seed_slider = Slider(ax_seed, "Seed", 0, 999, valinit=SEED, valstep=1)

ax_walks = fig.add_axes([0.15, 0.08, 0.70, 0.03])
walk_slider = Slider(ax_walks, "Number of walks", 1, 100, valinit=WALKS, valstep=1)

ax_N = fig.add_axes([0.15, 0.03, 0.70, 0.03])
N_slider = Slider(ax_N, "Steps N", 100, 2000, valinit=N, valstep=50)

def update(val=None):

    seed = int(seed_slider.val)
    num_walks = int(walk_slider.val)
    N = int(N_slider.val)

    rng = np.random.default_rng(seed)

    ax.clear()

    final_r2 = []

    for _ in range(num_walks):

        x, y = random_walk(N, s, rng)

        ax.plot(x, y, lw=0.9, alpha=0.85)
        ax.plot(x[-1], y[-1], "o", ms=4)

        final_r2.append(x[-1]**2 + y[-1]**2)

    final_r2 = np.array(final_r2)

    measured_rms = np.sqrt(final_r2.mean())
    theory_rms = s * np.sqrt(N)

    ratio = measured_rms / theory_rms

    ax.set_title(
        f"Random Walk\n"
        f"N = {N}, Walks = {num_walks}, Seed = {seed}\n"
        f"Measured RMS = {measured_rms:.3f}, "
        f"Theory = {theory_rms:.3f}, "
        f"Ratio = {ratio:.3f}"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)

    ax2.clear()

    n_trials = max(100, min(500, num_walks * 20))

    theta = rng.uniform(0, 2*np.pi, size=(n_trials, N))

    dx = s * np.cos(theta)
    dy = s * np.sin(theta)

    x_all = np.cumsum(dx, axis=1)
    y_all = np.cumsum(dy, axis=1)

    r2 = x_all**2 + y_all**2

    n_check = np.arange(1, N + 1, max(1, N // 100))

    mean_r2 = r2[:, n_check - 1].mean(axis=0)

    ax2.plot(n_check, np.sqrt(mean_r2), "o", ms=3, label="Simulation")
    ax2.plot(n_check, s * np.sqrt(n_check), lw=2, label=r"Theory: $s\sqrt{N}$")

    ax2.set_xlabel("Number of steps N")
    ax2.set_ylabel("RMS displacement")

    ax2.set_title(f"RMS displacement vs N\n{n_trials} trials averaged")
    ax2.legend()

    fig.canvas.draw_idle()
    fig2.canvas.draw_idle()



seed_slider.on_changed(update)
walk_slider.on_changed(update)
N_slider.on_changed(update)


update()

plt.show()
