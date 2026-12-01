from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ProjectConfig:
    seed: int = 42
    n_splits: int = 5
    output_dir: Path = Path("artifacts")
    weight_clip_lower: float = 0.01
    weight_clip_upper: float = 0.99
    propensity_floor: float = 0.02
    propensity_ceiling: float = 0.98

DEFAULT_CONFIG = ProjectConfig()
