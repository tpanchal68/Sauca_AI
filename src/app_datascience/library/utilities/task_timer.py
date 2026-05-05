# src/app_datascience/library/utilities/task_timer.py

import time
from contextlib import contextmanager


class TaskTimer:
    """
    Utility to track and format execution time for different ML phases.

    This class provides a context manager to measure the duration of specific
    blocks of code, such as data loading, model fitting, and evaluation,
    ensuring that Śauca.AI remains performant and transparent.
    """

    def __init__(self):
        """Initializes the timer with storage for stages and start times."""
        self.stages = {}
        self.start_times = {}

    @contextmanager
    def record(self, stage_name: str):
        """
        Context manager to wrap a block of code and record its duration.

        Usage:
            with timer.record("model_training"):
                model.fit(X, y)

        Args:
            stage_name (str): A descriptive name for the pipeline phase.
        """
        start = time.time()
        print(f">>> [Timer] Starting: {stage_name}...")
        try:
            yield
        finally:
            duration = time.time() - start
            self.stages[stage_name] = duration
            print(f">>> [Timer] Finished: {stage_name} in {self.format_duration(duration)}")

    def format_duration(self, seconds: float) -> str:
        """
        Converts raw seconds into a robust human-readable string.

        It automatically scales the output from seconds to minutes or hours
        based on the duration of the manufacturing test analytics job.

        Args:
            seconds (float): The recorded duration in seconds.

        Returns:
            str: Formatted time (e.g., "12.50s", "5m 30s", or "1h 10m").
        """
        if seconds < 60:
            return f"{seconds:.2f}s"

        minutes = int(seconds // 60)
        rem_seconds = int(seconds % 60)

        if minutes < 60:
            return f"{minutes}m {rem_seconds}s"

        hours = int(minutes // 60)
        rem_minutes = minutes % 60
        return f"{hours}h {rem_minutes}m"

    def get_report(self) -> dict:
        """
        Returns all recorded stages formatted for the UI dashboard.

        This report is often included in the final evaluation payload to
        provide users with a clear breakdown of where time was spent.

        Returns:
            dict: A dictionary of stage names and their formatted durations,
                  including a 'total_pipeline' calculation.
        """
        report = {name: self.format_duration(dur) for name, dur in self.stages.items()}

        if self.stages:
            total_sec = sum(self.stages.values())
            report["total_pipeline"] = self.format_duration(total_sec)
        return report
