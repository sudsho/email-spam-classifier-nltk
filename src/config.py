"""Tiny YAML config loader."""
import yaml


def load(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
