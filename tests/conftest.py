"""Shared pytest configuration."""

from hypothesis import settings

# 200 random cases per property test. No per-example deadline: the first examples include
# pydantic's one-time setup, which would otherwise trip Hypothesis's timing check.
settings.register_profile("default", max_examples=200, deadline=None)
settings.load_profile("default")
