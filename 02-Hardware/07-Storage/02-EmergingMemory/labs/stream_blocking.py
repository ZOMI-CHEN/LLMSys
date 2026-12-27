"""Verify payload conservation for three Raptor flits (Nair et al., Fig. 6)."""
flits = [bytes((i * 17 + j) % 256 for j in range(128)) for i in range(3)]
columns = [b"".join(f[96:] for f in flits)] + [f[:96] for f in flits]
assert [len(c) for c in columns] == [96] * 4
partials, *bodies = columns
out = [body + partials[32*i:32*(i+1)] for i, body in enumerate(bodies)]
assert out == flits
