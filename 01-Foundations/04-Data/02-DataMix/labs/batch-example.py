"""Run with Python 3. No external dependencies. All IDs and policies here are teaching examples."""
import argparse
import json
import math
import random
from pathlib import Path

DATASET = {
    "A": ([11, 12, 13, 14], [-100, -100, 13, 14]),
    "B": ([21, 22, 23], [-100, 22, 23]),
}


def sampler(seed, reads, world_size):
    rng = random.Random(seed)
    draws = rng.choices(list(DATASET), weights=[.6, .4], k=reads)
    rng.shuffle(draws)
    # Keep the global draw index: replicated samples have different read events.
    events = list(enumerate(draws))
    shards = [events[rank::world_size] for rank in range(world_size)]
    assert sorted(event for shard in shards for event in shard) == events
    return shards


def pack(events, capacity):
    block, used = [], 0
    for event in events:
        length = len(DATASET[event[1]][0])
        if length > capacity:
            raise ValueError("sample exceeds block capacity")
        if used + length > capacity:
            yield block
            block, used = [], 0
        block.append(event)
        used += length
    if block:
        yield block


def collate(block):
    ids, labels, positions, segments, ends = [], [], [], [], [0]
    for segment, (_, key) in enumerate(block):
        tokens, targets = DATASET[key]
        assert len(tokens) == len(targets) > 0
        ids.extend(tokens)
        labels.extend([-100, *targets[1:]])  # first token has no in-segment predictor
        positions.extend(range(len(tokens)))
        segments.extend([segment] * len(tokens))
        ends.append(len(ids))
    causal = [[s == t and j <= i for j, t in enumerate(segments)]
              for i, s in enumerate(segments)]
    # Reference attention with equal allowed logits; perturbing earlier segments
    # cannot change outputs in a later segment. Varlen kernels use ends instead.
    def attend(values, mask):
        selected = [value for value, keep in zip(values, mask) if keep]
        return sum(selected) / len(selected)
    for i, mask in enumerate(causal):
        start = ends[segments[i]]
        assert attend(ids, mask) == sum(ids[start:i+1]) / (i-start+1)
        assert not any(mask[:start] + mask[i+1:])
    shifted = labels[1:] + [-100]  # target consumed by each logit
    assert all(shifted[end-1] == -100 for end in ends[1:])
    assert all(y == -100 or (segments[i] == segments[i+1] and y == ids[i+1])
               for i, y in enumerate(shifted))
    mask = [int(y != -100) for y in labels]
    assert len(ids) == ends[-1] and sum(mask) == sum(y != -100 for y in shifted)
    return dict(read_ids=[e[0] for e in block], sample_ids=[e[1] for e in block],
                input_ids=ids, labels=labels,
                position_ids=positions, sequence_id=segments, cu_seqlens=ends,
                max_seqlen=max(b-a for a,b in zip(ends, ends[1:])),
                loss_mask=mask, shifted_targets=shifted, processed_tokens=len(ids),
                supervised_tokens=sum(mask))


def experience():
    # One question, two independent draws from a frozen policy. The toy vocabulary
    # has a scratch token (5) and two terminal answer tokens (6 and 7).
    records = json.loads(Path(__file__).with_name("public-records.json").read_text())
    expected = records["dapo"]["fields"]["reward_model"]["ground_truth"]
    answers = {6: "33", 7: "34"}  # toy decoder for the two terminal action IDs
    rng = random.Random(87)
    rows = []
    for trajectory in range(2):
        tokens, logps = [], []
        while not tokens or tokens[-1] == 5:
            choices, weights = ([6, 7], [.5, .5]) if tokens else ([5, 6, 7], [.3, .3, .4])
            action = rng.choices(choices, weights=weights)[0]
            tokens.append(action)
            logps.append(math.log(weights[choices.index(action)]))
        ids = [31, 32] + tokens
        rows.append(dict(input_ids=ids, response_mask=[0, 0]+[1]*len(tokens),
                         old_logprobs=[0., 0.]+logps, rewards=int(answers[tokens[-1]] == expected),
                         group_id=17, policy_version="v3", trajectory_id=trajectory))
    mean = sum(r["rewards"] for r in rows)/len(rows)
    for row in rows:
        row["advantages"] = [m*(row["rewards"]-mean) for m in row["response_mask"]]
    original = {r["trajectory_id"]: (tuple(r["input_ids"]), tuple(r["old_logprobs"]),
                r["group_id"], r["policy_version"]) for r in rows}
    rows.sort(key=lambda r: len(r["input_ids"]))
    width = max(len(r["input_ids"]) for r in rows)
    for r in rows:
        n = len(r["input_ids"])
        for key in ["input_ids", "response_mask", "old_logprobs", "advantages"]:
            r[key].extend([0]*(width-n))
        assert (tuple(r["input_ids"][:n]), tuple(r["old_logprobs"][:n]),
                r["group_id"], r["policy_version"]) == original[r["trajectory_id"]]
    return {k:[r[k] for r in rows] for k in rows[0]}


def check_torch(batch):
    """Compare physical packing to independent causal sequences at identical parameters."""
    import torch
    import torch.nn.functional as F

    generator = torch.Generator().manual_seed(52)
    table = torch.randn(32, 8, generator=generator, dtype=torch.float64, requires_grad=True)
    head = torch.randn(8, 32, generator=generator, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor(batch["input_ids"], dtype=torch.long)
    boundaries = torch.tensor(batch["cu_seqlens"], dtype=torch.int32)
    labels = torch.tensor(batch["shifted_targets"], dtype=torch.long)
    segment = torch.tensor(batch["sequence_id"])
    # SDPA boolean True means visible. Q/K/V have shape [batch, heads, length, dim].
    visible = (segment[:, None] == segment[None, :]).tril()

    def logits(tokens, mask=None):
        x = table[tokens][None, None, :, :]
        states = F.scaled_dot_product_attention(x, x, x, attn_mask=mask, is_causal=mask is None)
        return states[0, 0] @ head

    packed = logits(ids, visible)
    cuts = boundaries.tolist()
    separate = torch.cat([logits(ids[a:b]) for a, b in zip(cuts, cuts[1:])])
    torch.testing.assert_close(packed, separate)
    loss = F.cross_entropy(packed, labels, ignore_index=-100)
    # Construct targets independently inside each sequence before reduction.
    sum_loss = torch.zeros((), dtype=table.dtype)
    for a, b in zip(cuts, cuts[1:]):
        targets = torch.tensor(batch["labels"][a+1:b])
        sum_loss = sum_loss + F.cross_entropy(separate[a:b-1], targets, reduction="sum")
    reference_loss = sum_loss / batch["supervised_tokens"]
    torch.testing.assert_close(loss, reference_loss)
    packed_grads = torch.autograd.grad(loss, (table, head))
    separate_grads = torch.autograd.grad(reference_loss, (table, head))
    for actual, expected in zip(packed_grads, separate_grads):
        torch.testing.assert_close(actual, expected)
    return dict(torch_version=torch.__version__, device=str(ids.device), logits_shape=list(packed.shape),
                cu_seqlens_dtype=str(boundaries.dtype), loss_nats=loss.item(),
                max_logit_difference=(packed-separate).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", action="store_true", help="also run PyTorch CPU SDPA and gradient checks")
    args = parser.parse_args()
    shards = sampler(52, 12, 2)
    batches = [collate(block) for shard in shards for block in pack(shard, 7)]
    assert sum(len(b["sample_ids"]) for b in batches) == 12
    example = next(b for b in batches if b["sample_ids"] == ["A", "B"])
    recipe = dict(training_stage="sft", sampling_seed=52, domain_weight={"A": .6, "B": .4},
                  sequence_policy="independent-causal", planned_reads=12)
    ledger = [dict(batch_id=i, read_ids=b["read_ids"], sample_ids=b["sample_ids"],
                   processed_tokens=b["processed_tokens"], supervised_tokens=b["supervised_tokens"])
              for i, b in enumerate(batches)]
    assert sorted(i for entry in ledger for i in entry["read_ids"]) == list(range(12))
    output = dict(shards=shards, recipe=recipe, ledger=ledger, batch=example, experience=experience())
    if args.torch:
        output["torch_check"] = check_torch(example)
    print(json.dumps(output, indent=2))
