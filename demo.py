"""Run retained SmolVLA settings in LIBERO only, without modifying the original baseline."""
import argparse
from pathlib import Path
from datetime import datetime
import sweep

PRESETS = {
    "default": "iid-8-10",
    "fusion": "blend-8-5",
    "baseline": "iid-10-10",
    "fusion-control": "iid-8-5",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="default")
    parser.add_argument("--start", type=int, default=30)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--noise-base", type=int, default=93000)
    args = parser.parse_args()
    end = args.start + args.count
    if not 0 <= args.start < end <= 50:
        parser.error("Use a nonempty subset of initial states 0 to 49")
    sweep.out = Path("runs") / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    sweep.out.mkdir()
    print(sweep.out, flush=True)
    sweep.run([PRESETS[args.preset]], range(args.start, end), noise_base=args.noise_base)
