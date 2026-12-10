"""Minimal entry metadata; simulator loads the captured training source tree."""
from setuptools import setup

setup(
    name="aria-flux-slim-personal-ppo",
    version="0.0.1",
    py_modules=["ppo_entry"],
    install_requires=[],
    python_requires=">=3.10",
)