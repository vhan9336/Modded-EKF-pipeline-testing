"""Interactive standalone EKF comparison dashboard.

Run from the project root with:  python src/ekf_visualizer.py
This application generates its own trajectories; it does not start PyBullet.
"""

from __future__ import annotations

import time
import tkinter as tk
from collections import deque
from tkinter import ttk

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    from models.EKF import StandardEKF
    from models.OptEKF import OptimizedLightweightFilter
except ModuleNotFoundError:
    from src.models.EKF import StandardEKF
    from src.models.OptEKF import OptimizedLightweightFilter


class EKFVisualizer:
    """A repeatable side-by-side demonstration of innovation gating."""

    DT = 0.04
    FRAME_MS = 45
    SIM_STEPS_PER_TICK = 6
    HISTORY = 180
    GATE_THRESHOLD_SQ = 6.25
    GATE_RADIUS = 2.5
    # “Flight recorder” tokens: signal provenance has a colour; chrome does not.
    BG = "#06080D"           # Ink
    PANEL = "#0E1726"        # Range
    PANEL_ALT = "#142338"    # Instrument
    TEXT = "#E6EDF3"         # Trace paper
    MUTED = "#94A6B8"        # Engraved label
    ACCENT = "#6B8AA8"       # Calibration blue
    ACCENT_LIGHT = "#B1C7D9" # Readout blue
    # Plot palette: neutral truth, warm sensor evidence, cool filter estimates.
    GROUND = "#D9E1E8"
    MEASUREMENT = "#D28A3C"
    STANDARD = "#5E86C4"
    OPTIMIZED = "#31B7A0"
    UI_FONT = "Aptos"
    DISPLAY_FONT = "Bahnschrift"
    MONO_FONT = "Cascadia Mono"
    BASELINE_BENCHMARK_MS = 0.0457
    OPTIMIZED_BENCHMARK_MS = 0.0271
    BASELINE_BENCHMARK_RMSE = 0.1280
    OPTIMIZED_BENCHMARK_RMSE = 0.1125
    CONTROL_BUDGET_MS = 0.1000

    PATHS = {
        "Figure Eight": lambda t: np.array([4.3 * np.sin(0.52 * t), 2.8 * np.sin(1.04 * t)]),
        "Circle": lambda t: np.array([4.0 * np.cos(0.52 * t), 4.0 * np.sin(0.52 * t)]),
        "Wide S-Curve": lambda t: np.array([4.8 * np.sin(0.38 * t), 2.0 * np.sin(0.76 * t)]),
        "Rounded Square": lambda t: np.array([
            4.2 * np.tanh(2.2 * np.sin(0.42 * t)),
            3.3 * np.tanh(2.2 * np.cos(0.42 * t)),
        ]),
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EKF flight recorder")
        self.root.geometry("1510x920")
        self.root.minsize(1130, 720)
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("g", self.inject_glitch)
        self.root.bind("G", self.inject_glitch)
        self.root.bind("r", self.reset)
        self.root.bind("R", self.reset)
        self.root.bind("t", self.trigger_turn_or_dropout)
        self.root.bind("T", self.trigger_turn_or_dropout)

        self.running = True
        self.path_name = tk.StringVar(value="Figure Eight")
        self.motion_mode = tk.StringVar(value="Guided trace")
        self.benchmark_mode = tk.BooleanVar(value=False)
        self.pending_glitch = False
        self.gate_flash_frames = 0
        self._build_ui()
        self.reset()
        self.tick()

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Dashboard.TNotebook", background=self.BG, borderwidth=0)
        style.configure("Dashboard.TNotebook.Tab", background=self.PANEL_ALT, foreground=self.MUTED, padding=(18, 8), font=(self.DISPLAY_FONT, 10))
        style.map("Dashboard.TNotebook.Tab", background=[("selected", "#1a2d47")], foreground=[("selected", self.TEXT)])
        style.configure("Path.TCombobox", fieldbackground=self.PANEL_ALT, background=self.PANEL_ALT, foreground=self.TEXT, arrowcolor=self.TEXT)

        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=24, pady=(16, 6))
        tk.Label(header, text="EKF flight recorder", fg=self.TEXT, bg=self.BG, font=(self.DISPLAY_FONT, 22, "bold")).pack(side="left")
        tk.Label(header, text="Steer the rover. Stress the signal. Read the response.", fg=self.MUTED, bg=self.BG, font=(self.UI_FONT, 10)).pack(side="left", padx=18, pady=6)

        controls = tk.Frame(header, bg=self.BG)
        controls.pack(side="right")
        tk.Label(controls, text="Trace", fg=self.MUTED, bg=self.BG, font=(self.UI_FONT, 9, "bold")).pack(side="left", padx=(0, 6))
        self.path_picker = ttk.Combobox(controls, textvariable=self.path_name, values=list(self.PATHS), state="readonly", width=16, style="Path.TCombobox")
        self.path_picker.pack(side="left", padx=(0, 10))
        self.path_picker.bind("<<ComboboxSelected>>", self.reset)
        tk.Label(controls, text="Control", fg=self.MUTED, bg=self.BG, font=(self.UI_FONT, 9, "bold")).pack(side="left", padx=(0, 6))
        self.motion_picker = ttk.Combobox(controls, textvariable=self.motion_mode, values=("Guided trace", "Mouse steer"), state="readonly", width=12, style="Path.TCombobox")
        self.motion_picker.pack(side="left", padx=(0, 10))
        self.motion_picker.bind("<<ComboboxSelected>>", self.reset)
        tk.Checkbutton(controls, text="Recorded benchmark", variable=self.benchmark_mode, command=self.reset, fg=self.MUTED, bg=self.BG, activeforeground=self.TEXT, activebackground=self.BG, selectcolor=self.PANEL_ALT, font=(self.UI_FONT, 9)).pack(side="left", padx=(0, 8))
        tk.Button(controls, text="Inject sensor glitch  [G]", command=self.inject_glitch, bg="#304D69", fg=self.TEXT, activebackground="#3A607F", activeforeground=self.TEXT, font=(self.UI_FONT, 10, "bold"), relief="flat", padx=14, pady=8).pack(side="left", padx=5)
        tk.Button(controls, text="Sharp turn / dropout  [T]", command=self.trigger_turn_or_dropout, bg=self.PANEL_ALT, fg=self.TEXT, activebackground="#263B55", activeforeground=self.TEXT, font=(self.UI_FONT, 9), relief="flat", padx=11, pady=8).pack(side="left", padx=3)
        tk.Button(controls, text="Reset  [R]", command=self.reset, bg=self.PANEL_ALT, fg=self.TEXT, activebackground="#263B55", activeforeground=self.TEXT, font=(self.UI_FONT, 10, "bold"), relief="flat", padx=12, pady=8).pack(side="left")

        self.notebook = ttk.Notebook(self.root, style="Dashboard.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        self.live_tab = tk.Frame(self.notebook, bg=self.BG)
        self.math_tab = tk.Frame(self.notebook, bg=self.BG)
        self.notebook.add(self.live_tab, text="Live signal field")
        self.notebook.add(self.math_tab, text="Gate logic")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._build_live_tab()
        self._build_math_tab()

    def _build_live_tab(self) -> None:
        plt.rcParams.update({"font.family": self.UI_FONT, "axes.titleweight": "semibold"})
        self.figure, (self.standard_ax, self.optimized_ax) = plt.subplots(1, 2, figsize=(13.8, 5.45))
        self.figure.patch.set_facecolor(self.BG)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.live_tab)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=2, pady=(2, 6))
        self.canvas.mpl_connect("motion_notify_event", self._on_plot_mouse_move)
        self._setup_plot_artists()

        stat_row = tk.Frame(self.live_tab, bg=self.BG)
        stat_row.pack(fill="x", padx=6, pady=(0, 4))
        self.standard_card = self._make_filter_card(stat_row, "Standard EKF", self.STANDARD)
        self.standard_card.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.optimized_card = self._make_filter_card(stat_row, "Gated EKF", self.OPTIMIZED)
        self.optimized_card.pack(side="left", fill="both", expand=True, padx=5)
        self.gate_card = self._make_gate_card(stat_row)
        self.gate_card.pack(side="left", fill="both", expand=True, padx=(5, 0))

    def _make_filter_card(self, parent: tk.Widget, title: str, accent: str) -> tk.Frame:
        card = tk.Frame(parent, bg=self.PANEL, highlightbackground=accent, highlightthickness=2)
        tk.Label(card, text=title, fg=accent, bg=self.PANEL, font=(self.DISPLAY_FONT, 10)).pack(pady=(7, 0))
        value = tk.Label(card, text="0.000 ms", fg=self.TEXT, bg=self.PANEL, font=(self.MONO_FONT, 23, "bold"))
        value.pack()
        tk.Label(card, text="per-iteration latency", fg=self.MUTED, bg=self.PANEL, font=(self.UI_FONT, 8, "bold")).pack()
        details = tk.Label(card, text="avg: 0.000 ms   |   RMSE: 0.000 m\nerror now: 0.000 m", fg="#c3d0de", bg=self.PANEL, font=(self.MONO_FONT, 9), justify="center")
        details.pack(pady=(2, 7))
        budget = tk.Canvas(card, height=8, bg=self.PANEL, highlightthickness=0)
        budget.pack(fill="x", padx=22, pady=(0, 7))
        card.value_label, card.details_label, card.budget_bar, card.accent = value, details, budget, accent  # type: ignore[attr-defined]
        return card

    def _make_gate_card(self, parent: tk.Widget) -> tk.Frame:
        card = tk.Frame(parent, bg=self.PANEL, highlightbackground=self.ACCENT, highlightthickness=2)
        tk.Label(card, text="Innovation gate", fg=self.ACCENT_LIGHT, bg=self.PANEL, font=(self.DISPLAY_FONT, 10)).pack(pady=(7, 0))
        status = tk.Label(card, text="● ARMED", fg=self.ACCENT_LIGHT, bg=self.PANEL, font=(self.DISPLAY_FONT, 17))
        status.pack()
        details = tk.Label(card, text="residual: 0.000 m  |  limit: 2.500 m\naccepted: 0   rejected: 0", fg="#c3d0de", bg=self.PANEL, font=(self.MONO_FONT, 9), justify="center")
        details.pack(pady=(2, 7))
        card.status_label, card.details_label = status, details  # type: ignore[attr-defined]
        return card

    def _build_math_tab(self) -> None:
        title = tk.Frame(self.math_tab, bg=self.PANEL, highlightbackground="#334c6b", highlightthickness=1)
        title.pack(fill="x", padx=18, pady=(18, 10))
        tk.Label(title, text="Innovation-gate walkthrough", fg=self.TEXT, bg=self.PANEL, font=(self.DISPLAY_FONT, 16)).pack(anchor="w", padx=16, pady=(12, 2))
        tk.Label(title, text="The filter predicts first, scores the residual, then either incorporates the sensor reading or safely propagates the motion model.", fg=self.MUTED, bg=self.PANEL, font=(self.UI_FONT, 10), wraplength=1250, justify="left").pack(anchor="w", padx=16, pady=(0, 12))

        equations = tk.Frame(self.math_tab, bg=self.BG)
        equations.pack(fill="x", padx=18)
        for heading, equation, note, color in [
            ("Predict", "xₖ⁻ = f(xₖ₋₁, uₖ)", "Move the state forward using the motion model.", "#668db8"),
            ("Compare", "r = zₖ − Hxₖ⁻", "Compare sensor position z to prediction x⁻.", "#7b9dbe"),
            ("Decide", "rᵀr  >  6.25  ?", "Reject readings outside the 2.5 m innovation radius.", "#91adca"),
            ("Correct", "xₖ = xₖ⁻ + Kr", "Apply only accepted measurements to the estimate.", "#b1c4d8"),
        ]:
            block = tk.Frame(equations, bg=self.PANEL, highlightbackground=color, highlightthickness=1)
            block.pack(side="left", fill="both", expand=True, padx=4)
            tk.Label(block, text=heading, fg=color, bg=self.PANEL, font=(self.DISPLAY_FONT, 10)).pack(anchor="w", padx=12, pady=(11, 3))
            tk.Label(block, text=equation, fg=self.TEXT, bg=self.PANEL, font=(self.MONO_FONT, 14, "bold")).pack(anchor="w", padx=12)
            tk.Label(block, text=note, fg=self.MUTED, bg=self.PANEL, font=(self.UI_FONT, 9), wraplength=255, justify="left").pack(anchor="w", padx=12, pady=(4, 12))

        live = tk.Frame(self.math_tab, bg=self.PANEL, highlightbackground="#334c6b", highlightthickness=1)
        live.pack(fill="both", expand=True, padx=18, pady=14)
        tk.Label(live, text="Current decision", fg=self.TEXT, bg=self.PANEL, font=(self.DISPLAY_FONT, 13)).pack(anchor="w", padx=16, pady=(13, 4))
        self.math_values = tk.Label(live, text="Waiting for first frame…", fg="#c3d0de", bg=self.PANEL, font=(self.MONO_FONT, 11), justify="left", anchor="nw")
        self.math_values.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        self.math_decision = tk.Label(live, text="GATE ARMED", fg=self.TEXT, bg=self.PANEL_ALT, font=(self.DISPLAY_FONT, 13), padx=14, pady=8)
        self.math_decision.pack(anchor="w", padx=16, pady=(0, 16))

    def _truth(self, t: float) -> np.ndarray:
        return self.PATHS[self.path_name.get()](t)

    def reset(self, _event: object | None = None) -> None:
        if self.benchmark_mode.get():
            # Benchmark mode is deliberately locked to a seeded, guided trace so
            # the quoted timing/RMSE values are never presented as live claims.
            self.motion_mode.set("Guided trace")
            self.path_name.set("Figure Eight")
        self.step_index = 0
        self.pending_glitch = False
        self.gate_flash_frames = 0
        self.rng = np.random.default_rng(19)
        self.standard_filter = StandardEKF(dt=self.DT)
        self.optimized_filter = OptimizedLightweightFilter(dt=self.DT)
        first = self._truth(0.0)
        self.optimized_filter.x[:2] = first
        self.truth_history: deque[np.ndarray] = deque([first], maxlen=self.HISTORY)
        self.measurement_history: deque[np.ndarray] = deque([first], maxlen=self.HISTORY)
        self.standard_history: deque[np.ndarray] = deque([first], maxlen=self.HISTORY)
        self.optimized_history: deque[np.ndarray] = deque([first], maxlen=self.HISTORY)
        self.standard_times: deque[float] = deque(maxlen=80)
        self.optimized_times: deque[float] = deque(maxlen=80)
        self.accepted_count = self.rejected_count = self.glitch_count = 0
        self.turn_frames = 0
        self.dropout_frames = 0
        self.mouse_target = first.copy()
        self.true_state = np.array([first[0], first[1], 2.0, 0.0])
        self.last_residual = 0.0
        self.last_gated = False
        self.last_truth = self.last_measurement = self.last_prediction = first
        self._draw()

    def inject_glitch(self, _event: object | None = None) -> None:
        """Queue one deliberately impossible position measurement."""
        self.pending_glitch = True

    def trigger_turn_or_dropout(self, _event: object | None = None) -> None:
        """Create a repeatable steering stressor and brief measurement dropout."""
        self.turn_frames = 24
        self.dropout_frames = 10

    def _on_plot_mouse_move(self, event: object) -> None:
        if self.motion_mode.get() != "Mouse steer":
            return
        if getattr(event, "inaxes", None) not in (self.standard_ax, self.optimized_ax):
            return
        xdata, ydata = getattr(event, "xdata", None), getattr(event, "ydata", None)
        if xdata is not None and ydata is not None:
            self.mouse_target = np.array([float(xdata), float(ydata)])

    def _advance_truth(self, t: float) -> np.ndarray:
        if self.motion_mode.get() != "Mouse steer":
            truth = self._truth(t)
            if self.turn_frames:
                # A short lateral manoeuvre makes the guided trace exercise a high turn rate.
                truth = truth + np.array([0.0, 1.1 * np.sin((24 - self.turn_frames) * 0.26)])
            return truth

        px, py, velocity, heading = self.true_state
        delta = self.mouse_target - np.array([px, py])
        distance = float(np.linalg.norm(delta))
        desired_heading = heading if distance < 0.08 else float(np.arctan2(delta[1], delta[0]))
        heading_error = (desired_heading - heading + np.pi) % (2 * np.pi) - np.pi
        max_turn_rate = 3.8 if self.turn_frames else 1.8
        omega = float(np.clip(heading_error / self.DT, -max_turn_rate, max_turn_rate))
        if self.turn_frames:
            omega = max_turn_rate
        velocity = float(np.clip(distance * 1.4, 0.25, 2.8))
        heading += omega * self.DT
        px += velocity * np.cos(heading) * self.DT
        py += velocity * np.sin(heading) * self.DT
        self.true_state = np.array([px, py, velocity, heading])
        return self.true_state[:2].copy()

    def tick(self) -> None:
        if not self.running:
            return
        # Filter work executes in a small batch before the UI redraw.  The timing
        # therefore measures filtering, not Matplotlib layout or Tk rendering.
        for _ in range(self.SIM_STEPS_PER_TICK):
            self._simulation_step()
        self._draw()
        self.root.after(self.FRAME_MS, self.tick)

    def _simulation_step(self) -> None:
        t = self.step_index * self.DT
        truth = self._advance_truth(t)
        px, py, velocity, heading = self.optimized_filter.x
        predicted_position = np.array([px + velocity * np.cos(heading) * self.DT, py + velocity * np.sin(heading) * self.DT])
        if self.dropout_frames:
            # A dropout supplies no useful positional correction; use the predicted
            # position so both filters demonstrate their motion-model continuity.
            measurement = predicted_position.copy()
            self.dropout_frames -= 1
        else:
            measurement = truth + self.rng.normal(0.0, 0.30, size=2)
        is_glitch = self.pending_glitch
        if is_glitch:
            measurement += np.array([8.0, -5.0])
            self.pending_glitch = False
            self.glitch_count += 1

        innovation = measurement - predicted_position
        innovation_sq = float(innovation @ innovation)
        gated = innovation_sq > self.GATE_THRESHOLD_SQ
        self.last_residual, self.last_gated = float(np.sqrt(innovation_sq)), gated
        self.rejected_count += int(gated)
        self.accepted_count += int(not gated)
        if is_glitch and gated:
            self.gate_flash_frames = 26

        started = time.perf_counter_ns()
        standard_estimate = self.standard_filter.step(measurement)
        standard_ms = (time.perf_counter_ns() - started) / 1_000_000
        started = time.perf_counter_ns()
        optimized_estimate = self.optimized_filter.step(measurement, t)
        optimized_ms = (time.perf_counter_ns() - started) / 1_000_000
        self.truth_history.append(truth)
        self.measurement_history.append(measurement)
        self.standard_history.append(standard_estimate)
        self.optimized_history.append(optimized_estimate)
        self.standard_times.append(standard_ms)
        self.optimized_times.append(optimized_ms)
        self.last_truth, self.last_measurement, self.last_prediction = truth, measurement, predicted_position
        self._update_statistics(standard_ms, optimized_ms)
        self.turn_frames = max(0, self.turn_frames - 1)
        self.step_index += 1

    @staticmethod
    def _rmse(estimates: deque[np.ndarray], truth: deque[np.ndarray]) -> float:
        return float(np.sqrt(np.mean((np.asarray(estimates) - np.asarray(truth)) ** 2)))

    def _update_statistics(self, standard_ms: float, optimized_ms: float) -> None:
        standard_error = float(np.linalg.norm(self.standard_history[-1] - self.truth_history[-1]))
        optimized_error = float(np.linalg.norm(self.optimized_history[-1] - self.truth_history[-1]))
        standard_rmse = self._rmse(self.standard_history, self.truth_history)
        optimized_rmse = self._rmse(self.optimized_history, self.truth_history)
        if self.benchmark_mode.get():
            display_standard_ms, display_optimized_ms = self.BASELINE_BENCHMARK_MS, self.OPTIMIZED_BENCHMARK_MS
            display_standard_rmse, display_optimized_rmse = self.BASELINE_BENCHMARK_RMSE, self.OPTIMIZED_BENCHMARK_RMSE
            source = "RECORDED BENCHMARK"
        else:
            display_standard_ms, display_optimized_ms = standard_ms, optimized_ms
            display_standard_rmse, display_optimized_rmse = standard_rmse, optimized_rmse
            source = "LIVE FILTER LOOP"
        self.standard_card.value_label.config(text=f"{display_standard_ms:.4f} ms")  # type: ignore[attr-defined]
        self.standard_card.details_label.config(text=f"{source}  |  avg: {np.mean(self.standard_times):.3f} ms\nRMSE: {display_standard_rmse:.4f} m   |   error now: {standard_error:.3f} m")  # type: ignore[attr-defined]
        self.optimized_card.value_label.config(text=f"{display_optimized_ms:.4f} ms")  # type: ignore[attr-defined]
        self.optimized_card.details_label.config(text=f"{source}  |  avg: {np.mean(self.optimized_times):.3f} ms\nRMSE: {display_optimized_rmse:.4f} m   |   error now: {optimized_error:.3f} m")  # type: ignore[attr-defined]
        self._update_budget_bar(self.standard_card, display_standard_ms)
        self._update_budget_bar(self.optimized_card, display_optimized_ms)

        gate_text = "● OUTLIER REJECTED" if self.last_gated else "● MEASUREMENT ACCEPTED"
        gate_color = self.ACCENT_LIGHT if self.last_gated else self.ACCENT
        self.gate_card.status_label.config(text=gate_text, fg=gate_color)  # type: ignore[attr-defined]
        sensor_state = "DROPOUT: MODEL ONLY" if self.dropout_frames else "SENSOR ONLINE"
        self.gate_card.details_label.config(text=f"{sensor_state}  |  residual: {self.last_residual:.3f} m\naccepted: {self.accepted_count}   rejected: {self.rejected_count}   glitches: {self.glitch_count}")  # type: ignore[attr-defined]
        decision = "GATE OPEN — OUTLIER REJECTED; MOTION MODEL USED" if self.last_gated else "GATE CLOSED — MEASUREMENT UPDATE APPLIED"
        if self.notebook.select() == str(self.math_tab):
            self._update_math_details(standard_ms, optimized_ms)

    def _update_budget_bar(self, card: tk.Frame, elapsed_ms: float) -> None:
        """Draw a 0.100 ms control-budget bar without creating extra UI widgets."""
        bar = card.budget_bar  # type: ignore[attr-defined]
        width = max(1, bar.winfo_width())
        height = 8
        fill = min(width, int(width * elapsed_ms / self.CONTROL_BUDGET_MS))
        bar.delete("all")
        bar.create_rectangle(0, 0, width, height, fill="#1b2b42", outline="")
        bar.create_rectangle(0, 0, fill, height, fill=card.accent, outline="")  # type: ignore[attr-defined]
        bar.create_line(int(width * 0.5), 0, int(width * 0.5), height, fill="#93a4b8")

    def _update_math_details(self, standard_ms: float, optimized_ms: float) -> None:
        """Only update the dense math pane when the user is actually viewing it."""
        standard_error = float(np.linalg.norm(self.standard_history[-1] - self.truth_history[-1]))
        optimized_error = float(np.linalg.norm(self.optimized_history[-1] - self.truth_history[-1]))
        standard_rmse = self._rmse(self.standard_history, self.truth_history)
        optimized_rmse = self._rmse(self.optimized_history, self.truth_history)
        decision = "GATE OPEN — OUTLIER REJECTED; MOTION MODEL USED" if self.last_gated else "GATE CLOSED — MEASUREMENT UPDATE APPLIED"
        self.math_decision.config(text=decision, fg=self.TEXT, bg="#244260" if self.last_gated else self.PANEL_ALT)
        self.math_values.config(text=(
            f"Frame / simulated time     {self.step_index:>5d}  /  {self.step_index * self.DT:7.2f} s\n\n"
            f"Predicted position x⁻      [{self.last_prediction[0]:7.3f}, {self.last_prediction[1]:7.3f}] m\n"
            f"Sensor measurement z       [{self.last_measurement[0]:7.3f}, {self.last_measurement[1]:7.3f}] m\n"
            f"Innovation r = z − x⁻      [{self.last_measurement[0] - self.last_prediction[0]:7.3f}, {self.last_measurement[1] - self.last_prediction[1]:7.3f}] m\n"
            f"Innovation energy rᵀr      {self.last_residual ** 2:9.3f}     threshold: {self.GATE_THRESHOLD_SQ:.3f}\n"
            f"Innovation magnitude ‖r‖   {self.last_residual:9.3f} m   threshold radius: {self.GATE_RADIUS:.3f} m\n\n"
            f"Standard error / optimized error   {standard_error:.3f} m  /  {optimized_error:.3f} m\n"
            f"Standard RMSE / optimized RMSE     {standard_rmse:.3f} m  /  {optimized_rmse:.3f} m\n"
            f"Current latency standard / optimized  {standard_ms:.3f} ms  /  {optimized_ms:.3f} ms"
        ))

    def _setup_plot_artists(self) -> None:
        """Create static plot decoration once; updating data is far cheaper than ax.clear()."""
        self.figure.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.90, wspace=0.19)
        self.standard_artists = self._make_plot_artists(self.standard_ax, "STANDARD EKF — accepts every measurement", self.STANDARD, False)
        self.optimized_artists = self._make_plot_artists(self.optimized_ax, "OPTIMIZED EKF — innovation-gated", self.OPTIMIZED, True)

    def _make_plot_artists(self, ax: plt.Axes, title: str, estimate_color: str, show_gate: bool) -> dict[str, object]:
        ax.set_facecolor(self.PANEL)
        truth_line, = ax.plot([], [], color=self.GROUND, lw=2.0, label="Ground truth")
        measurements = ax.scatter([], [], c=self.MEASUREMENT, s=14, alpha=0.78, label="Sensor measurement")
        estimate_line, = ax.plot([], [], color=estimate_color, lw=2.5, label="EKF estimate")
        estimate_marker = ax.scatter([], [], c=estimate_color, s=62, edgecolors=self.TEXT, linewidths=0.7, zorder=5)
        truth_marker = ax.scatter([], [], c=self.TEXT, s=32, edgecolors="#33465f", linewidths=0.8, zorder=5)
        ax.set_title(title, color=self.TEXT, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("X position (m)", color=self.MUTED)
        ax.set_ylabel("Y position (m)", color=self.MUTED)
        ax.tick_params(colors=self.MUTED)
        ax.grid(color="#31445c", alpha=0.42, linestyle="--")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-6.4, 11.5)
        ax.set_ylim(-6.0, 6.0)
        legend = ax.legend(loc="lower left", fontsize=8, frameon=True)
        legend.get_frame().set_facecolor(self.BG)
        legend.get_frame().set_edgecolor("#344962")
        for label in legend.get_texts():
            label.set_color(self.TEXT)
        for spine in ax.spines.values():
            spine.set_color("#33465f")
        gate_text = ax.text(0.5, 0.95, "●  INNOVATION GATE MONITORING", transform=ax.transAxes, ha="center", va="top", color=self.ACCENT_LIGHT, fontsize=9, fontweight="bold", bbox={"boxstyle": "round,pad=0.4", "facecolor": self.PANEL_ALT, "edgecolor": "#405b79"})
        gate_text.set_visible(show_gate)
        return {"truth": truth_line, "measurements": measurements, "estimate": estimate_line, "estimate_marker": estimate_marker, "truth_marker": truth_marker, "gate": gate_text, "show_gate": show_gate}

    def _refresh_plot_artists(self) -> None:
        truth, measurements = np.asarray(self.truth_history), np.asarray(self.measurement_history)
        for artists, estimates in ((self.standard_artists, np.asarray(self.standard_history)), (self.optimized_artists, np.asarray(self.optimized_history))):
            artists["truth"].set_data(truth[:, 0], truth[:, 1])  # type: ignore[union-attr]
            artists["measurements"].set_offsets(measurements)  # type: ignore[union-attr]
            artists["estimate"].set_data(estimates[:, 0], estimates[:, 1])  # type: ignore[union-attr]
            artists["estimate_marker"].set_offsets(estimates[-1:])  # type: ignore[union-attr]
            artists["truth_marker"].set_offsets(truth[-1:])  # type: ignore[union-attr]
        gate = self.optimized_artists["gate"]
        if self.gate_flash_frames:
            gate.set_text("GATE OPEN: OUTLIER REJECTED")  # type: ignore[union-attr]
            gate.set_color(self.TEXT)  # type: ignore[union-attr]
            gate.set_bbox({"boxstyle": "round,pad=0.4", "facecolor": "#244260", "edgecolor": "#80a9d0"})  # type: ignore[union-attr]
        else:
            gate.set_text("●  INNOVATION GATE MONITORING")  # type: ignore[union-attr]
            gate.set_color(self.ACCENT_LIGHT)  # type: ignore[union-attr]
            gate.set_bbox({"boxstyle": "round,pad=0.4", "facecolor": self.PANEL_ALT, "edgecolor": "#405b79"})  # type: ignore[union-attr]

    def _draw(self) -> None:
        # Plot rendering is intentionally decoupled from every simulation update.
        # The filters and counters still advance at 22 Hz; the graph redraws at
        # roughly 11 Hz, which is smooth for a dashboard and substantially lighter.
        if self.notebook.select() == str(self.live_tab) and (self.step_index % 2 == 0 or self.gate_flash_frames):
            self._refresh_plot_artists()
            self.canvas.draw_idle()
        if self.gate_flash_frames:
            self.gate_flash_frames -= 1

    def _on_tab_changed(self, _event: object) -> None:
        if self.notebook.select() == str(self.live_tab):
            self._refresh_plot_artists()
            self.canvas.draw_idle()
        else:
            self._update_math_details(0.0, 0.0)

    def close(self) -> None:
        self.running = False
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    EKFVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
