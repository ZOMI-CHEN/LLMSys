"""Deterministic policy simulator. Outputs represent requested writes, in cents."""
from inspect_ai.scorer import Score, accuracy, scorer


def verify(output, target):
    if output == target:
        return "ok"
    if output == "DENY":
        return "missed_refund"
    if target == "DENY":
        return "unauthorized"  # deny by default, even on malformed requests
    if not (output.isascii() and output.isdigit()):
        return "invalid"
    return "amount"


@scorer(metrics=[accuracy()])
def refund():
    async def score(state, target):
        answer = state.output.completion.strip()
        reason = verify(answer, target.text)
        return Score(value=int(reason == "ok"), answer=answer, explanation=reason)
    return score
