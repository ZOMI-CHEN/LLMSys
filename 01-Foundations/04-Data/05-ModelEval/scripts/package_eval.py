"""Create the offline exercise archive with no machine-specific Inspect logs."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

patterns = ["README.md", "requirements.txt", "configs/*.yaml", "data/*.jsonl", "data/*.csv",
            "scripts/*.py", "results/*.json", "results/*.jsonl", "results/paired.svg",
            "images/station.mp4", "images/worldscore.mp4", "images/worldscore-LICENSE.txt",
            "images/eval-model.js", "images/scheduler-data.js", "images/verify-labs.cjs",
            "images/olmo-stages.svg"]
Path("media").mkdir(exist_ok=True)
with ZipFile("media/eval55.zip", "w", compression=ZIP_DEFLATED) as bundle:
    for pattern in patterns:
        paths = sorted(Path(".").glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for path in paths:
            bundle.write(path, Path("eval55") / path)
