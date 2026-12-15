"""Extract controls and paper frames from the licensed source files in argv[1]."""
import hashlib
import random
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

source = Path(sys.argv[1])
ff = imageio_ffmpeg.get_ffmpeg_exe()


def extract(name, output, *args):
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source/name),
                    *args, "images/"+output], check=True)


# All four inputs share the same ten seconds and original timestamps.
clip = ("-ss", "17", "-t", "10")
video = ("-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart")
audio = ("-c:a", "aac", "-b:a", "96k")
extract("train.ogv", "station.mp4", *clip, "-vf", "scale=640:-2,fps=4", *video, *audio)
base = source
source = Path("images")
order = list(range(40))
random.Random(55).shuffle(order)
extract("station.mp4", "station-shuffle.mp4", "-vf",
        "shuffleframes="+" ".join(map(str,order)), *video, "-c:a", "copy")
extract("station.mp4", "station-frame.png", "-ss", "5", "-frames:v", "1")
extract("station.mp4", "station.m4a", "-vn", "-c:a", "copy")
extract("worldscore.mp4", "worldscore.png", "-ss", "15", "-frames:v", "1")
source = base
for name in ("rock", "leaves"):
    extract(name+".mp4", "videophy-"+name+".mp4", "-vf", "scale=512:-2", *video, "-an")
    extract(name+".mp4", "videophy-"+name+".jpg", "-vf",
            "fps=1,scale=512:-2,tile=4x1:padding=6:color=white", "-frames:v", "1", "-q:v", "2")
print("Frame order:", order)
for name in ("rock.mp4","leaves.mp4","train.ogv"):
    print(name, hashlib.sha256((source / name).read_bytes()).hexdigest())
