"""Export the two-message SFT conversation for the cited public OpenR1 row."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

URL = ("https://datasets-server.huggingface.co/rows?dataset=open-r1%2FOpenR1-Math-220k"
       "&config=default&split=train&offset=0&length=1")
UUID = "586fd646-76d6-5070-8c81-9993ab9d8559"


def export(payload):
    r = payload["rows"][0]["row"]
    if r["uuid"] != UUID:
        raise ValueError("dataset order changed; locate the cited UUID before exporting")
    chosen = next(g for g, ok, complete in zip(r["generations"], r["correctness_math_verify"],
                                                r["is_reasoning_complete"]) if ok and complete)
    messages = [{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": chosen}]
    if messages != r["messages"]:
        raise ValueError("export differs from the published conversation")
    return {"messages": messages}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="previously downloaded rows API response")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.input:
        payload = json.loads(args.input.read_text())
    else:
        with urlopen(URL, timeout=45) as response:
            payload = json.load(response)
    args.out.write_text(json.dumps(export(payload), ensure_ascii=False) + "\n")
    print(UUID, hashlib.sha256(args.out.read_bytes()).hexdigest())
