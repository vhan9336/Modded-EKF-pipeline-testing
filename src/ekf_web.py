"""Browser UI for comparing the standard and optimized EKF implementations."""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

try:
    from models.EKF import StandardEKF
    from models.OptEKF import OptimizedLightweightFilter
except ModuleNotFoundError:
    from src.models.EKF import StandardEKF
    from src.models.OptEKF import OptimizedLightweightFilter


class EKFComparison:
    DT = 0.04
    HISTORY = 180
    GATE_THRESHOLD_SQ = 6.25
    GATE_RADIUS = 2.5

    PATHS = {
        "Figure Eight": lambda t: np.array([4.3 * np.sin(0.52 * t), 2.8 * np.sin(1.04 * t)]),
        "Circle": lambda t: np.array([4.0 * np.cos(0.52 * t), 4.0 * np.sin(0.52 * t)]),
        "Wide S-Curve": lambda t: np.array([4.8 * np.sin(0.38 * t), 2.0 * np.sin(0.76 * t)]),
        "Rounded Square": lambda t: np.array([
            4.2 * np.tanh(2.2 * np.sin(0.42 * t)),
            3.3 * np.tanh(2.2 * np.cos(0.42 * t)),
        ]),
    }

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self, path: str = "Figure Eight", benchmark: bool = False) -> None:
        with self.lock:
            self.path_name = path if path in self.PATHS else "Figure Eight"
            self.benchmark = benchmark
            self.step_index = 0
            self.rng = np.random.default_rng(19)
            self.standard_filter = StandardEKF(dt=self.DT)
            self.optimized_filter = OptimizedLightweightFilter(dt=self.DT)
            first = self.PATHS[self.path_name](0.0)
            self.optimized_filter.x[:2] = first
            self.truth = [first.copy() for _ in range(1)]
            self.measurement = [first.copy()]
            self.standard = [first.copy()]
            self.optimized = [first.copy()]
            self.standard_times: list[float] = []
            self.optimized_times: list[float] = []
            self.standard_runtime_ns = 0
            self.optimized_runtime_ns = 0
            self.accepted = 0
            self.rejected = 0
            self.glitches = 0
            self.pending_glitch = False
            self.turn_frames = 0
            self.dropout_frames = 0
            self.last_residual = 0.0
            self.last_gated = False
            self.last_reacquired = False
            self.last_prediction = first.copy()
            self.last_measurement = first.copy()

    def inject_glitch(self) -> None:
        with self.lock:
            self.pending_glitch = True

    def stress(self) -> None:
        with self.lock:
            self.turn_frames = 24
            self.dropout_frames = 10

    def _append(self, target: list[np.ndarray], value: np.ndarray) -> None:
        target.append(value.copy())
        if len(target) > self.HISTORY:
            target.pop(0)

    def step(self) -> None:
        with self.lock:
            t = self.step_index * self.DT
            truth = self.PATHS[self.path_name](t)
            if self.turn_frames:
                truth = truth + np.array([0.0, 1.1 * np.sin((24 - self.turn_frames) * 0.26)])

            predicted = self.optimized_filter.predict_position()

            if self.dropout_frames:
                measurement = predicted.copy()
                self.dropout_frames -= 1
            else:
                measurement = truth + self.rng.normal(0.0, 0.30, size=2)

            if self.pending_glitch:
                measurement += np.array([8.0, -5.0])
                self.pending_glitch = False
                self.glitches += 1

            innovation = measurement - predicted
            innovation_sq = float(innovation @ innovation)
            self.last_residual = float(np.sqrt(innovation_sq))
            self.last_prediction = predicted.copy()
            self.last_measurement = measurement.copy()

            started = time.perf_counter_ns()
            standard_estimate = self.standard_filter.step(measurement)
            standard_elapsed_ns = time.perf_counter_ns() - started
            self.standard_runtime_ns += standard_elapsed_ns
            standard_ms = standard_elapsed_ns / 1_000_000
            started = time.perf_counter_ns()
            optimized_estimate = self.optimized_filter.step(measurement, t)
            optimized_elapsed_ns = time.perf_counter_ns() - started
            self.optimized_runtime_ns += optimized_elapsed_ns
            optimized_ms = optimized_elapsed_ns / 1_000_000
            self.last_reacquired = self.optimized_filter.last_reacquired
            gated = innovation_sq > self.GATE_THRESHOLD_SQ and not self.last_reacquired
            self.last_gated = gated
            self.accepted += int(not gated)
            self.rejected += int(gated)

            self._append(self.truth, truth)
            self._append(self.measurement, measurement)
            self._append(self.standard, standard_estimate)
            self._append(self.optimized, optimized_estimate)
            self.standard_times.append(standard_ms)
            self.optimized_times.append(optimized_ms)
            self.standard_times = self.standard_times[-80:]
            self.optimized_times = self.optimized_times[-80:]
            self.turn_frames = max(0, self.turn_frames - 1)
            self.step_index += 1

    @staticmethod
    def _rmse(estimates: list[np.ndarray], truth: list[np.ndarray]) -> float:
        count = min(len(estimates), len(truth))
        if count == 0:
            return 0.0
        estimate_array = np.asarray(estimates[-count:])
        truth_array = np.asarray(truth[-count:])
        return float(np.sqrt(np.mean((estimate_array - truth_array) ** 2)))

    def snapshot(self) -> dict:
        with self.lock:
            standard_error = float(np.linalg.norm(self.standard[-1] - self.truth[-1]))
            optimized_error = float(np.linalg.norm(self.optimized[-1] - self.truth[-1]))
            standard_ms = float(np.mean(self.standard_times)) if self.standard_times else 0.0
            optimized_ms = float(np.mean(self.optimized_times)) if self.optimized_times else 0.0
            standard_runtime_ms = (
                None
                if self.benchmark
                else round(self.standard_runtime_ns / 1_000_000, 4)
            )
            optimized_runtime_ms = (
                None
                if self.benchmark
                else round(self.optimized_runtime_ns / 1_000_000, 4)
            )

            if self.benchmark:
                standard_ms = 0.0457
                optimized_ms = 0.0271
                standard_rmse = 0.1280
                optimized_rmse = 0.1125
                source = "Paper-reported benchmark metrics"
            else:
                standard_rmse = self._rmse(self.standard, self.truth)
                optimized_rmse = self._rmse(self.optimized, self.truth)
                source = "Live synthetic trajectory"

            def points(values: list[np.ndarray]) -> list[list[float]]:
                return [[round(float(value[0]), 4), round(float(value[1]), 4)] for value in values]

            return {
                "step": self.step_index,
                "source": source,
                "benchmark": self.benchmark,
                "path": self.path_name,
                "truth": points(self.truth),
                "measurement": points(self.measurement),
                "standard": points(self.standard),
                "optimized": points(self.optimized),
                "standard_ms": round(standard_ms, 4),
                "optimized_ms": round(optimized_ms, 4),
                "standard_runtime_ms": standard_runtime_ms,
                "optimized_runtime_ms": optimized_runtime_ms,
                "standard_rmse": round(standard_rmse, 4),
                "optimized_rmse": round(optimized_rmse, 4),
                "standard_error": round(standard_error, 4),
                "optimized_error": round(optimized_error, 4),
                "residual": round(self.last_residual, 4),
                "gated": self.last_gated,
                "reacquired": self.last_reacquired,
                "accepted": self.accepted,
                "rejected": self.rejected,
                "glitches": self.glitches,
                "dropout": self.dropout_frames > 0,
                "prediction": [round(float(v), 4) for v in self.last_prediction],
                "measurement_now": [round(float(v), 4) for v in self.last_measurement],
            }


comparison = EKFComparison()
HTML_PATH = Path(__file__).with_name("ekf_web.html")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/api/state":
            self._send_json(200, comparison.snapshot())
            return
        if route == "/":
            try:
                body = HTML_PATH.read_bytes()
            except FileNotFoundError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length)) if length else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        if route == "/api/reset":
            comparison.reset(payload.get("path", "Figure Eight"), bool(payload.get("benchmark", False)))
            self._send_json(200, {"ok": True})
            return
        if route == "/api/glitch":
            comparison.inject_glitch()
            self._send_json(200, {"ok": True})
            return
        if route == "/api/stress":
            comparison.stress()
            self._send_json(200, {"ok": True})
            return
        self.send_error(404)


def run() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)

    def advance() -> None:
        while True:
            comparison.step()
            time.sleep(0.045)

    threading.Thread(target=advance, daemon=True).start()
    threading.Thread(
        target=lambda: (time.sleep(0.2), webbrowser.open("http://127.0.0.1:8765")),
        daemon=True,
    ).start()
    print("EKF comparison: http://127.0.0.1:8765")
    server.serve_forever()


if __name__ == "__main__":
    run()
