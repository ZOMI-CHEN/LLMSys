"""Controlled slide experiment. macOS 15, Python 3, Pillow.
swiftc -O ocr.swift -o /tmp/llmsys-ocr
python3 meeting.py /tmp/llmsys-ocr
python3 meeting.py                    # recompute from captured OCR, standard library only
Optional --export DIR writes all timestamped PNG sequences and paired WAV tracks.
"""
import argparse
import json
import math
import platform
import statistics
import subprocess
import tempfile
import wave
from pathlib import Path
from array import array

ROOT = Path(__file__).parent
DATA = ROOT / "meeting-data.js"
BOX = (1344, 0, 1792, 224)
METHODS = ["uniform", "change", "revisit"]


def tone(start, dest=None):
    # 16 kHz, cosine starts at peak, noiseless PCM with a 60-ms pulse.
    samples = array("h", [0]) * 64000
    for n in range(960):
        samples[16*start+n] = round(12000*math.cos(2*math.pi*n/16))
    if dest:
        with wave.open(str(dest), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(samples.tobytes())
    return next(i for i, v in enumerate(samples) if abs(v) > 6000) / 16


def capture(binary, folder, export):
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
    records, times = [], []
    with subprocess.Popen([binary], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def recognize(im):
            path = folder / "input.png"
            im.save(path)
            print(path, file=proc.stdin, flush=True)
            obs = json.loads(proc.stdout.readline())
            times.append(obs["ms"])
            return ''.join(obs["text"]).strip()

        for j in range(40):
            # Vary the switch phase independently of type size. 80 frames at 20 FPS.
            switch = 1000 + (j*7 % 40)*50 + 35
            size = [36, 48, 60, 72, 84][j//8]
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
            frames, reads = {}, {}
            for page in ("36", "38"):
                im = Image.new("L", (1792, 896), 250)
                draw = ImageDraw.Draw(im)
                draw.text((1568,112),page,font=font,anchor="mm",fill=25)
                draw.rectangle((120,260,1120 if page=="36" else 1320,348),fill=100)
                for y in range(400,770,80):
                    draw.rectangle((120,y,1260,y+22),fill=170)
                im = im.filter(ImageFilter.GaussianBlur(j%4 * 0.65))
                frames[page] = im
                full = im.resize((448,448),Image.Resampling.BILINEAR)
                reads[page] = [recognize(full.crop((336,0,448,112))),recognize(im.crop(BOX))]
            out = export / f"clip-{j:02}" if export else None
            if out:
                out.mkdir(parents=True, exist_ok=True)
            previous, change = None, []
            for i in range(80):
                frame = frames["38" if 50*i >= switch else "36"].copy()
                # A moving overlay can dominate the change detector.
                if j%4==0 and 8<=i<14:
                    ImageDraw.Draw(frame).rectangle((360,400,1160,700),fill=30)
                if out:
                    frame.save(out/f"{i*50:04}ms.png")
                thumb = frame.resize((64,32),Image.Resampling.BILINEAR)
                if previous:
                    change.append(sum(ImageChops.difference(thumb,previous).tobytes()))
                previous = thumb
            peak = change.index(max(change))+1
            delta = [15,65,115,165,215][j%5]
            beeps = [tone(switch+sign*delta, out/f"{sign}.wav" if out else None) for sign in (-1,1)]
            # Expanded OCR timeline. Only queried frames contribute to each decision.
            timeline = [reads["38" if 50*i >= switch else "36"] for i in range(80)]
            records.append(dict(id=j, switch=switch, peak=peak, beeps=beeps, size=size,
                                ocr=timeline))
        proc.stdin.close()
    return dict(os=platform.mac_ver()[0], arch=platform.machine(), box=BOX,
                times=times, clips=records)


def schedule(method, n, peak, beep):
    if method=="revisit":
        # Locate the half-second containing the tone. Endpoint frames included.
        start = int(beep//500)*10
        return [start+round(i*10/(n-1)) for i in range(n)], 4*256+n*128
    base = n if method=="uniform" else n//2
    indices = {i*80//base for i in range(base)}
    for i in sorted(range(80), key=lambda t:abs(t-peak)):
        if len(indices)==n:
            break
        indices.add(i)
    return sorted(indices), n*256


def evaluate(clip, method, n, beep):
    indices, cost = schedule(method,n,clip["peak"],beep)
    assert len(set(indices))==n and max(indices)<80
    samples = [(i*50,clip["ocr"][i][int(method=="revisit")]) for i in indices]
    before = [t for t,p in samples if p=="36"]
    after = [t for t,p in samples if p=="38"]
    decision = 0
    if before and after and max(before)<min(after):
        if min(after)<=beep:
            decision = 1
        elif max(before)>=beep:
            decision = -1
    # Ground truth is consumed only by scoring.
    event = clip["switch"]
    hit = any(abs(t-event)<=50 for t,_ in samples)
    correct = sum(p==("38" if t>=event else "36") for t,p in samples)
    return dict(cost=cost, hit=int(hit), ocr=correct/n, order=int(decision==(1 if event<=beep else -1)),
                abstain=int(decision==0), result=decision, samples=samples)


def summarize(data):
    rows=[]
    for method in METHODS:
        for n in ([4,6,8,10,11] if method=="revisit" else [6,7,8,9,10,12,16]):
            observations = [evaluate(c,method,n,b) for c in data["clips"] for b in c["beeps"]]
            assert len(observations)==80
            row={k: round(statistics.mean(x[k] for x in observations)*100,2)
                 for k in ("hit","ocr","order","abstain")}
            flips = sum((x["result"],y["result"])==(-1,1)
                        for x,y in zip(observations[::2],observations[1::2]))
            rows.append(dict(method=method,n=n,cost=observations[0]["cost"],flips=flips,**row))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",nargs="?")
    parser.add_argument("--export",type=Path)
    args=parser.parse_args()
    if args.binary:
        with tempfile.TemporaryDirectory() as folder:
            data=capture(args.binary,Path(folder),args.export)
        data["rows"]=summarize(data)
        DATA.write_text("const meeting="+json.dumps(data,separators=(",",":"))+"\n")
    else:
        data=json.loads(DATA.read_text().split("=",1)[1])
        assert data["rows"]==summarize(data)
    for row in data["rows"]:
        print(row)
    print("OCR median ms",statistics.median(data["times"][2:]))
