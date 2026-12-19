"""
Request metrics in the Prometheus text format, served at /metrics.

Kept in memory without extra packages: request counts by page and
status, a latency histogram by page, and a few gauges. Reset by a
restart, like the rest of the in-memory state.
"""

import threading
from collections import defaultdict

# Upper bounds of the latency buckets, in seconds.
BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class Metrics:
    def __init__(self, buckets=BUCKETS):
        self.buckets = buckets
        self.lock = threading.Lock()
        self.requests = defaultdict(int)  # (endpoint, method, status) -> count
        self.histogram = defaultdict(lambda: [0] * len(buckets))
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)
        self.events = defaultdict(int)  # name -> count

    def observe(self, endpoint, method, status, seconds):
        with self.lock:
            self.requests[(endpoint, method, status)] += 1
            counts = self.histogram[endpoint]

            for i, bound in enumerate(self.buckets):
                if seconds <= bound:
                    counts[i] += 1

            self.sums[endpoint] += seconds
            self.counts[endpoint] += 1

    def count(self, name):
        """Count an event, e.g. a refused login."""
        with self.lock:
            self.events[name] += 1

    def render(self, gauges=None):
        """
        Args:
            gauges: dict name -> (help text, value), measured now.
        """

        lines = [
            "# HELP newssphere_requests_total Requests by page, method and status.",
            "# TYPE newssphere_requests_total counter",
        ]

        with self.lock:
            for (endpoint, method, status), value in sorted(self.requests.items()):
                lines.append(
                    f'newssphere_requests_total{{endpoint="{endpoint}",'
                    f'method="{method}",status="{status}"}} {value}'
                )

            lines += [
                "# HELP newssphere_request_seconds Response time by page.",
                "# TYPE newssphere_request_seconds histogram",
            ]

            for endpoint in sorted(self.histogram):
                for bound, value in zip(self.buckets, self.histogram[endpoint]):
                    lines.append(
                        f'newssphere_request_seconds_bucket{{endpoint="{endpoint}",'
                        f'le="{bound}"}} {value}'
                    )
                lines += [
                    f'newssphere_request_seconds_bucket{{endpoint="{endpoint}",le="+Inf"}} '
                    f"{self.counts[endpoint]}",
                    f'newssphere_request_seconds_sum{{endpoint="{endpoint}"}} '
                    f"{self.sums[endpoint]:.6f}",
                    f'newssphere_request_seconds_count{{endpoint="{endpoint}"}} '
                    f"{self.counts[endpoint]}",
                ]

            lines += [
                "# HELP newssphere_events_total Events such as refused logins.",
                "# TYPE newssphere_events_total counter",
            ]

            for name, value in sorted(self.events.items()):
                lines.append(f'newssphere_events_total{{event="{name}"}} {value}')

        for name, (help_text, value) in sorted((gauges or {}).items()):
            lines += [
                f"# HELP newssphere_{name} {help_text}",
                f"# TYPE newssphere_{name} gauge",
                f"newssphere_{name} {value}",
            ]

        return "\n".join(lines) + "\n"
