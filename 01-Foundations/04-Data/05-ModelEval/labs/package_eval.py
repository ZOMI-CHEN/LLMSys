"""Create the offline exercise archive with no machine-specific Inspect logs."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

patterns = ["labs/README.md", "labs/requirements.txt", "labs/*.yaml", "labs/*.jsonl", "labs/*.csv",
            "labs/*.py", "labs/*.json", "images/paired.svg",
            "images/station.mp4", "images/worldscore.mp4", "images/worldscore-LICENSE.txt",
            "labs/eval-model.js", "labs/scheduler-data.js", "labs/verify-labs.cjs",
            "images/olmo-stages.svg"]
with ZipFile("labs/eval55.zip", "w", compression=ZIP_DEFLATED) as bundle:
    for pattern in patterns:
        paths = sorted(Path(".").glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for path in paths:
            bundle.write(path, Path("eval55") / path)
