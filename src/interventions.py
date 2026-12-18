"""Canonical style interventions, shared by API and alignment-stage experiments."""
import json
from pathlib import Path

ARMS = {key: tuple(value) for key, value in json.loads(
    (Path(__file__).resolve().parents[1] / 'configs/warmth_arms.json').read_text(encoding='utf-8')
).items()}
