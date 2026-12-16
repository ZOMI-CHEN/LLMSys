"""Usage: python tokenize-dialog.py tokenizer.json tokenizer_config.json (tokenizers, jinja2).
The two files are from the pinned Tülu model listed in public-records.json.
"""
import hashlib
import json
import sys
from pathlib import Path
from jinja2 import Environment
from tokenizers import Tokenizer


def encode(messages, tokenizer, config):
    template = Environment().from_string(config["chat_template"])
    chat = template.render(messages=messages, eos_token=config["eos_token"], add_generation_prompt=False)
    tokens = tokenizer.encode(chat, add_special_tokens=False)
    spans, cursor = [], 0
    for message in messages:
        prefix = "<|" + message["role"] + "|>\n"
        assert chat.startswith(prefix, cursor)
        start = cursor + len(prefix)
        stop = start + len(message["content"])
        assert chat[start:stop] == message["content"]
        if message["role"] == "assistant":
            stop += len(config["eos_token"])
            assert chat.startswith(config["eos_token"], stop-len(config["eos_token"]))
            spans.append((start, stop))
        cursor = stop + 1
    assert cursor == len(chat)+1
    mask = [int(any(start <= a < b <= end for start, end in spans)) for a,b in tokens.offsets]
    return dict(input_ids=tokens.ids, labels=[t if m else -100 for t,m in zip(tokens.ids, mask)],
                loss_mask=mask, processed_tokens=len(mask), supervised_tokens=sum(mask))


if __name__ == "__main__":
    path, config_path = map(Path, sys.argv[1:])
    records = json.loads(Path(__file__).with_name("public-records.json").read_text())
    for source, key in [(path, "tokenizer.json"), (config_path, "tokenizer_config.json")]:
        assert hashlib.sha256(source.read_bytes()).hexdigest() == records["tokenizer"]["sha256"][key]
    out = encode(records["tulu"]["fields"]["messages"], Tokenizer.from_file(str(path)),
                 json.loads(config_path.read_text()))
    print(json.dumps(out))
