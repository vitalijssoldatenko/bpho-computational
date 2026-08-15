import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from collections import deque



N_SMALL = 80

m = 1.0                 # mass small particle
M = 5.0              # mass large particle

r = 0.08               
R = 0.45                

small_speed = 0.5      
random_turn = 0.35      


WIDTH = 12.0
HEIGHT = 8.0


DT = 0.08
FRAMES = 3000
SEED = 42
TRAIL_LENGTH = 500
STAT_INTERVAL = 5

rng = np.random.default_rng(SEED)

small_pos = np.empty((N_SMALL, 2))

for i in range(N_SMALL):
    while True:
        candidate = np.array([
            rng.uniform(r, WIDTH - r),
            rng.uniform(r, HEIGHT - r)
        ])

        if np.linalg.norm(candidate - np.array([WIDTH / 2, HEIGHT / 2])) > 2.0:
            if i == 0:
                small_pos[i] = candidate
                break

            distances = np.linalg.norm(
                small_pos[:i] - candidate,
                axis=1
            )

            if np.all(distances > 2.2 * r):
                small_pos[i] = candidate
                break


large_pos = np.array([
    WIDTH / 2,
    HEIGHT / 2
], dtype=float)

angles = rng.uniform(
    0,
    2 * np.pi,
    size=N_SMALL
)

small_vel = np.column_stack([
    np.cos(angles),
    np.sin(angles)
]) * small_speed


large_vel = np.zeros(2)


def random_walk_step():

    global small_vel

    random_angles = rng.normal(
        0,
        random_turn,
        size=N_SMALL
    )

    cos_a = np.cos(random_angles)
    sin_a = np.sin(random_angles)

    vx = small_vel[:, 0]
    vy = small_vel[:, 1]

    new_vx = vx * cos_a - vy * sin_a
    new_vy = vx * sin_a + vy * cos_a

    small_vel[:, 0] = new_vx
    small_vel[:, 1] = new_vy

    speeds = np.linalg.norm(
        small_vel,
        axis=1
    )

    small_vel[:] *= (
        small_speed / np.maximum(speeds[:, None], 1e-12)
    )


def handle_small_wall_collisions():
    global small_pos, small_vel

    mask = small_pos[:, 0] < r
    small_pos[mask, 0] = r
    small_vel[mask, 0] *= -1

    mask = small_pos[:, 0] > WIDTH - r
    small_pos[mask, 0] = WIDTH - r
    small_vel[mask, 0] *= -1

    mask = small_pos[:, 1] < r
    small_pos[mask, 1] = r
    small_vel[mask, 1] *= -1

    mask = small_pos[:, 1] > HEIGHT - r
    small_pos[mask, 1] = HEIGHT - r
    small_vel[mask, 1] *= -1


def handle_large_wall_collisions():
    global large_pos, large_vel

    if large_pos[0] < R:
        large_pos[0] = R
        large_vel[0] *= -1

    if large_pos[0] > WIDTH - R:
        large_pos[0] = WIDTH - R
        large_vel[0] *= -1

    if large_pos[1] < R:
        large_pos[1] = R
        large_vel[1] *= -1

    if large_pos[1] > HEIGHT - R:
        large_pos[1] = HEIGHT - R
        large_vel[1] *= -1

collision_count = 0


def elastic_collision(i):

    global collision_count
    global small_pos, small_vel, large_pos, large_vel

    displacement = small_pos[i] - large_pos

    distance = np.linalg.norm(displacement)

    collision_distance = R + r

    if distance == 0:
        return

    if distance >= collision_distance:
        return


    n = displacement / distance

    relative_velocity = small_vel[i] - large_vel

    if np.dot(relative_velocity, n) >= 0:
        return

    overlap = collision_distance - distance

    total_mass = m + M

    small_pos[i] += (
        overlap * (M / total_mass) * n
    )

    large_pos[:] -= (
        overlap * (m / total_mass) * n
    )

    e = 1.0       

    impulse_magnitude = (
        -(1 + e)
        * np.dot(relative_velocity, n)
        / (1 / m + 1 / M)
    )

    impulse = impulse_magnitude * n

    small_vel[i] += impulse / m
    large_vel[:] -= impulse / M

    collision_count += 1


def check_collisions():

    for i in range(N_SMALL):
        elastic_collision(i)



def physics_step():

    global small_pos
    global large_pos

    random_walk_step()

    small_pos += small_vel * DT

    large_pos[:] += large_vel * DT

    handle_small_wall_collisions()
    handle_large_wall_collisions()

    check_collisions()



initial_large_pos = large_pos.copy()

large_displacement_history = []
large_speed_history = []
time_history = []

trail_x = deque(maxlen=TRAIL_LENGTH)
trail_y = deque(maxlen=TRAIL_LENGTH)


def calculate_temperature():


    mean_v2 = np.mean(
        np.sum(small_vel**2, axis=1)
    )

    return 0.5 * m * mean_v2

fig = plt.figure(figsize=(13, 8))

gs = fig.add_gridspec(
    2,
    2,
    width_ratios=[2.2, 1],
    height_ratios=[1, 1]
)


ax_sim = fig.add_subplot(gs[:, 0])

ax_rms = fig.add_subplot(gs[0, 1])


ax_speed = fig.add_subplot(gs[1, 1])


ax_sim.set_xlim(0, WIDTH)
ax_sim.set_ylim(0, HEIGHT)

ax_sim.set_aspect("equal")

ax_sim.set_xlabel("x")
ax_sim.set_ylabel("y")

ax_sim.set_title(
    "Brownian Motion Simulation\n"
    f"N = {N_SMALL},  m = {m},  M = {M}"
)


small_scatter = ax_sim.scatter(
    small_pos[:, 0],
    small_pos[:, 1],
    s=35,
    alpha=0.65
)


large_circle = Circle(
    large_pos,
    R,
    fill=False,
    linewidth=2
)

ax_sim.add_patch(large_circle)


large_marker, = ax_sim.plot(
    [large_pos[0]],
    [large_pos[1]],
    "o",
    markersize=4
)


trail_line, = ax_sim.plot(
    [],
    [],
    linewidth=1,
    alpha=0.7
)


info_text = ax_sim.text(
    0.02,
    0.97,
    "",
    transform=ax_sim.transAxes,
    verticalalignment="top",
    fontsize=10
)


ax_rms.set_xlabel("Time")
ax_rms.set_ylabel("RMS displacement")

ax_rms.set_title(
    "Large Particle: RMS Displacement"
)

rms_line, = ax_rms.plot(
    [],
    [],
    linewidth=2
)

theory_rms_line, = ax_rms.plot(
    [],
    [],
    "--",
    linewidth=1.5,
    label="Reference √t scaling"
)

ax_rms.legend()


ax_speed.set_xlabel("Time")
ax_speed.set_ylabel("Speed")

ax_speed.set_title(
    "Large Particle Speed"
)

speed_line, = ax_speed.plot(
    [],
    [],
    linewidth=2
)



def update(frame):

    global large_pos

    for _ in range(2):
        physics_step()


    small_scatter.set_offsets(small_pos)

    large_circle.center = large_pos

    large_marker.set_data(
        [large_pos[0]],
        [large_pos[1]]
    )

    trail_x.append(large_pos[0])
    trail_y.append(large_pos[1])

    trail_line.set_data(
        trail_x,
        trail_y
    )

    displacement = np.linalg.norm(
        large_pos - initial_large_pos
    )

    speed = np.linalg.norm(
        large_vel
    )

    current_time = frame * DT * 2

    if frame % STAT_INTERVAL == 0:

        time_history.append(current_time)
        large_displacement_history.append(displacement)
        large_speed_history.append(speed)


    if len(time_history) > 1:

        t = np.array(time_history)
        d = np.array(large_displacement_history)

        if t[-1] > 0:

            coefficient = d[-1] / np.sqrt(t[-1])

            theory = coefficient * np.sqrt(t)

        else:
            theory = np.zeros_like(t)

        rms_line.set_data(
            t,
            d
        )

        theory_rms_line.set_data(
            t,
            theory
        )

        ax_rms.relim()
        ax_rms.autoscale_view()


    if len(time_history) > 1:

        ax_speed.relim()
        ax_speed.autoscale_view()

        speed_line.set_data(
            time_history,
            large_speed_history
        )

    temperature = calculate_temperature()

    momentum_large = M * large_vel

    info_text.set_text(
        f"Collisions: {collision_count}\n"
        f"Large speed: {speed:.4f}\n"
        f"Displacement: {displacement:.4f}\n"
        f"|P| of large particle: "
        f"{np.linalg.norm(momentum_large):.4f}\n"
        f"Small-particle KE measure: {temperature:.4f}"
    )

    return (
        small_scatter,
        large_circle,
        large_marker,
        trail_line,
        rms_line,
        theory_rms_line,
        speed_line,
        info_text
    )

animation = FuncAnimation(
    fig,
    update,
    frames=FRAMES,
    interval=30,
    blit=True,
    repeat=True
)


fig.suptitle(
    "Brownian Motion",
    fontsize=16
)

fig.tight_layout()

plt.show()