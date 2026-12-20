"""Pytest configuration disabling deprecated upstream A2A tracing noise."""

from __future__ import annotations

import os

os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")
