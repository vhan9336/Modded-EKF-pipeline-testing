import time
import numpy as np
import matplotlib.pyplot as plt
import pybullet as p
import pybullet_data
from src.models.OptEKF import OptimizedLightweightFilter
from src.models.EKF import StandardEKF



class PyBulletRobotSimulator:
    """Uses PyBullet's 3D physics engine to generate realistic ground truth trajectories."""

    def __init__(self, total_steps=1000, dt=0.01):
        self.total_steps = total_steps
        self.dt = dt

        # Connect to PyBullet physics server (p.GUI opens the 3D visualization window)
        self.client_id = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # Load environment and robot model
        self.plane_id = p.loadURDF("plane.urdf")
        start_pos = [0.0, 0.0, 0.1]
        start_orientation = p.getQuaternionFromEuler([0, 0, 0])
        self.robot_id = p.loadURDF("r2d2.urdf", start_pos, start_orientation)

    def run_simulation(self):
        """Steps through the 3D physics engine and records ground truth (x, y, vx, vy)."""
        ground_truth = []
        p.setTimeStep(self.dt)

        prev_x, prev_y = 0.0, 0.0

        for step in range(self.total_steps):
            t = step * self.dt
            linear_vel = 2.0
            angular_vel = 0.5 * np.cos(0.5 * t)

            vx_cmd = linear_vel * np.cos(0.5 * t)
            vy_cmd = linear_vel * np.sin(0.5 * t)
            p.resetBaseVelocity(self.robot_id, linearVelocity=[vx_cmd, vy_cmd, 0])

            p.stepSimulation()

            pos, orn = p.getBasePositionAndOrientation(self.robot_id)
            true_x, true_y = pos[0], pos[1]

            true_vx = (true_x - prev_x) / self.dt if step > 0 else 0.0
            true_vy = (true_y - prev_y) / self.dt if step > 0 else 0.0

            ground_truth.append([true_x, true_y, true_vx, true_vy])
            prev_x, prev_y = true_x, true_y

            time.sleep(self.dt * 0.5)

        p.disconnect(self.client_id)
        return np.array(ground_truth)

    def generate_sensor_measurements(self, ground_truth, noise_std=0.3):
        """Adds Gaussian noise to simulate noisy sensor observations (e.g., GPS)."""
        np.random.seed(42)
        noise = np.random.normal(0, noise_std, size=ground_truth[:, :2].shape)
        measurements = ground_truth[:, :2] + noise
        return measurements


def run_experiment():
    total_steps = 600
    dt = 0.025

    print("Initializing PyBullet 3D Physics Simulation...")
    sim = PyBulletRobotSimulator(total_steps=total_steps, dt=dt)
    ground_truth = sim.run_simulation()
    measurements = sim.generate_sensor_measurements(ground_truth, noise_std=0.3)

    ekf = StandardEKF(dt=dt)
    opt_filter = OptimizedLightweightFilter(dt=dt)

    ekf_estimates = []
    opt_estimates = []
    ekf_runtimes = []
    opt_runtimes = []

    print("Benchmarking Standard EKF vs Tuned Optimized Filter...")
    for i in range(total_steps):
        z = measurements[i]
        t = i * dt

        # Standard EKF
        start_time = time.perf_counter()
        est_ekf = ekf.step(z)
        end_time = time.perf_counter()
        ekf_runtimes.append((end_time - start_time) * 1000.0)
        ekf_estimates.append(est_ekf)

        # Tuned Optimized EKF
        start_time = time.perf_counter()
        est_opt = opt_filter.step(z, t)
        end_time = time.perf_counter()
        opt_runtimes.append((end_time - start_time) * 1000.0)
        opt_estimates.append(est_opt)

    ekf_estimates = np.array(ekf_estimates)
    opt_estimates = np.array(opt_estimates)

    # Compute Metrics
    ekf_rmse = np.sqrt(np.mean((ekf_estimates - ground_truth[:, :2]) ** 2))
    opt_rmse = np.sqrt(np.mean((opt_estimates - ground_truth[:, :2]) ** 2))

    print("\n--- EXPERIMENT RESULTS (PyBullet 3D Physics) ---")
    print(f"Standard EKF  -> Mean Runtime: {np.mean(ekf_runtimes):.4f} ms | RMSE Drift: {ekf_rmse:.4f} m")
    print(f"Optimized Flt -> Mean Runtime: {np.mean(opt_runtimes):.4f} ms | RMSE Drift: {opt_rmse:.4f} m")

    # ==========================================
    # 4. PLOTTING RESULTS
    # ==========================================
    plt.figure(figsize=(12.0, 5.0))

    plt.subplot(1, 2, 1)
    plt.plot(ground_truth[:, 0], ground_truth[:, 1], 'k--', label="Ground Truth", linewidth=2)
    plt.plot(ekf_estimates[:, 0], ekf_estimates[:, 1], 'r-', label="Standard EKF", alpha=0.7)
    plt.plot(opt_estimates[:, 0], opt_estimates[:, 1], 'b-', label="Optimized Filter", alpha=0.7)
    plt.title("3D Physics Trajectory Tracking (Tuned Optimized)")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    filters = ['Standard EKF', 'Optimized Filter']
    mean_times = [np.mean(ekf_runtimes), np.mean(opt_runtimes)]
    bars = plt.bar(filters, mean_times, color=['#e74c3c', '#2ecc71'])
    plt.title("Computational Runtime per Update Step")
    plt.ylabel("Mean Execution Time (milliseconds)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height, f'{height:.4f} ms',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig("../test_results/pybullet_experiment_results.png", dpi=300)
    print("\nPlot successfully saved as 'pybullet_experiment_results.png'!")
    plt.show()


if __name__ == "__main__":
    run_experiment()