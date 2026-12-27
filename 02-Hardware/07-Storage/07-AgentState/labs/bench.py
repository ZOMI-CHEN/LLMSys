"""Single-query CPU benchmark. Python 3.12, numpy==2.3.5, faiss-cpu==1.13.2.
Run python3 bench.py > bench.json. The builder, exact baseline and warm-up
are excluded from timing. No external data, network or GPU required.
"""
import json
import platform
from time import perf_counter_ns

import faiss
import numpy as np


def measure():
    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(77)
    n, d, k, count = 20000, 64, 10, 2000
    base = rng.standard_normal((n, d), dtype=np.float32)
    queries = rng.standard_normal((count + 100, d), dtype=np.float32)
    exact = faiss.IndexFlatL2(d)
    exact.add(base)
    truth = exact.search(queries[100:], k)[1]
    graph = faiss.IndexHNSWFlat(d, 16)
    graph.hnsw.efConstruction = 80
    graph.add(base)
    sizes = [len(faiss.serialize_index(idx)) for idx in (exact, graph)]
    results = []
    for ef in [16, 64, 128]:
        graph.hnsw.efSearch = ef
        graph.search(queries[:100], k)
        rows, durations = [], []
        for i in range(100, len(queries)):
            query = queries[i:i+1]
            start = perf_counter_ns()
            ids = graph.search(query, k)[1][0]
            durations.append(perf_counter_ns() - start)
            rows.append(ids)
        hits = sum(len(set(a).intersection(b)) for a, b in zip(rows, truth))
        p50, p99 = np.percentile(durations, [50, 99], method="inverted_cdf")
        results.append(dict(efSearch=ef, queries=len(rows), hits=hits,
                            recall=hits/(count*k), qps=count*1e9/sum(durations),
                            p50_us=p50/1000, p99_us=p99/1000))
    return dict(faiss=faiss.__version__, numpy=np.__version__,
                python=platform.python_version(), arch=platform.machine(),
                flat_bytes=sizes[0], hnsw_bytes=sizes[1], results=results)


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
