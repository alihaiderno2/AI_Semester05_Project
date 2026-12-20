"""Thread-safe session duration tracking and Contract 2 SessionReport export."""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime
from pathlib import Path

from shared.schemas import (
    CLASS_LABELS,
    FlickerComparison,
    FOLAlertEvent,
    SessionReport,
    TimelineBin,
)

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
BIN_DURATION_SEC = 300.0
DISTRACTION_CLASSES = (1, 2, 3, 4)


class SessionTracker:
    """Accumulates per-state durations, rolling 5-min focus, and SessionReport."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Reset all session timers, class durations, and timeline bins."""
        with self._lock:
            now = datetime.now().astimezone()
            self._session_id = f"sess-{now.strftime('%Y%m%d-%H%M%S')}"
            self._started_at = now.isoformat(timespec="seconds")
            self._total_duration_sec: float = 0.0
            self._class_durations_sec: dict[str, float] = {
                label: 0.0 for label in CLASS_LABELS.values()
            }
            self._active_time_sec: float = 0.0
            self._focused_active_sec: float = 0.0
            self._bins_class: dict[int, dict[str, float]] = {}
            self._bins_active: dict[int, list[float]] = {}
            # Each entry: (end_elapsed_sec, dt, is_focused, is_active)
            self._rolling_window: deque[tuple[float, float, bool, bool]] = deque()

    def record_frame(
        self, smoothed_state: int, dt: float, pause_timer: bool = False
    ) -> None:
        """Record elapsed frame duration into class totals, rolling window, and 5m bins."""
        safe_dt = max(0.0, float(dt))
        label = CLASS_LABELS.get(smoothed_state, CLASS_LABELS[5])
        is_active = (smoothed_state != 5) and (not pause_timer)
        is_focused = is_active and (smoothed_state == 0)

        with self._lock:
            bin_index = int(self._total_duration_sec // BIN_DURATION_SEC)
            self._total_duration_sec += safe_dt
            self._class_durations_sec[label] += safe_dt

            if is_active:
                self._active_time_sec += safe_dt
                if is_focused:
                    self._focused_active_sec += safe_dt

            bin_classes = self._bins_class.setdefault(
                bin_index, {lbl: 0.0 for lbl in CLASS_LABELS.values()}
            )
            bin_classes[label] += safe_dt

            bin_act = self._bins_active.setdefault(bin_index, [0.0, 0.0])
            if is_active:
                bin_act[1] += safe_dt
                if is_focused:
                    bin_act[0] += safe_dt

            self._rolling_window.append(
                (self._total_duration_sec, safe_dt, is_focused, is_active)
            )
            cutoff = self._total_duration_sec - BIN_DURATION_SEC
            while self._rolling_window and self._rolling_window[0][0] < cutoff:
                self._rolling_window.popleft()

    def get_rolling_5min_focus_pct(self) -> float:
        """Return focus percentage over the trailing 300 seconds of active time."""
        with self._lock:
            active = sum(item[1] for item in self._rolling_window if item[3])
            if active <= 0.0:
                return 0.0
            focused = sum(item[1] for item in self._rolling_window if item[2])
            return round((focused / active) * 100.0, 2)

    def get_productivity_score(self) -> float:
        """Return cumulative active-time productivity percentage in [0.0, 100.0]."""
        with self._lock:
            if self._active_time_sec <= 0.0:
                return 0.0
            return round((self._focused_active_sec / self._active_time_sec) * 100.0, 2)

    def build_report(
        self,
        model_used: str,
        flicker_comparison: FlickerComparison,
        fol_alerts: list[FOLAlertEvent],
    ) -> SessionReport:
        """Build a validated Contract 2 SessionReport snapshot."""
        with self._lock:
            ended_at = datetime.now().astimezone().isoformat(timespec="seconds")
            class_durations = {
                lbl: round(self._class_durations_sec[lbl], 2)
                for lbl in CLASS_LABELS.values()
            }
            total_duration_sec = round(sum(class_durations.values()), 2)
            productivity_score = (
                round((self._focused_active_sec / self._active_time_sec) * 100.0, 2)
                if self._active_time_sec > 0.0
                else 0.0
            )

            max_bin = max(self._bins_class.keys()) if self._bins_class else 0
            timeline_bins: list[TimelineBin] = []
            for idx in range(max_bin + 1):
                start_min = idx * 5
                end_min = (idx + 1) * 5
                interval = f"{start_min:02d}:00-{end_min:02d}:00"
                bin_act = self._bins_active.get(idx, [0.0, 0.0])
                focus_pct = (
                    round((bin_act[0] / bin_act[1]) * 100.0, 2)
                    if bin_act[1] > 0.0
                    else 0.0
                )
                bin_classes = self._bins_class.get(
                    idx, {lbl: 0.0 for lbl in CLASS_LABELS.values()}
                )
                best_distraction = "None"
                best_dur = 0.0
                for cls_id in DISTRACTION_CLASSES:
                    lbl = CLASS_LABELS[cls_id]
                    dur = bin_classes.get(lbl, 0.0)
                    if dur > best_dur:
                        best_dur = dur
                        best_distraction = lbl

                timeline_bins.append(
                    TimelineBin(
                        interval=interval,
                        focus_pct=focus_pct,
                        dominant_distraction=best_distraction,
                    )
                )

            return SessionReport.model_validate(
                {
                    "session_id": self._session_id,
                    "model_used": model_used,
                    "started_at": self._started_at,
                    "ended_at": ended_at,
                    "total_duration_sec": total_duration_sec,
                    "productivity_score": productivity_score,
                    "class_durations_sec": class_durations,
                    "flicker_comparison": flicker_comparison,
                    "fol_alerts_triggered": list(fol_alerts),
                    "timeline_bins_5min": timeline_bins,
                }
            )

    def save_report(
        self, report: SessionReport, reports_dir: Path | None = None
    ) -> Path:
        """Persist SessionReport JSON to reports_dir/session_report_YYYYMMDD_HHMMSS.json."""
        target_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = f"session_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        out_path = target_dir / filename
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return out_path
