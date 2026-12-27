"""Change only action noise. Reuse initial states, not independent new episodes."""

from pathlib import Path
import sweep

sweep.out = Path("runs/repeat")
sweep.out.mkdir(exist_ok=True)
configs = ["iid-8-10", "iid-10-10", "blend-10-5", "iid-10-5", "blend-8-5", "iid-8-5"]
sweep.run(configs, range(30, 50), noise_base=93000)
