#!/usr/bin/env python3
"""Generate the data for the four fixed HTML experiments in LLMSys 0.4."""

import argparse
import json

from llmsys_common import ROOT, backbone
from performance_model import (
    BATCHES, PRECISIONS as NATIVE, RATES, cache_sweep, engineering_cases, gemm_roofline,
    resources, serve, time_to_quality,
)

LAB = ROOT / '00-Overview/04-Performance/labs/performance-lab.html'
PRECISIONS = {
    'bf16': 2,
    'fp8': 1,
    'int4': 0.5,
}


def roofline_workloads(models):
    """Precompute work and traffic. The browser applies the selected hardware ceilings."""
    profiles = {'native': {}}
    for name, (peak, width) in NATIVE.items():
        rows = []
        for batch in BATCHES:
            result = gemm_roofline(batch, 6144, 6144, width, width, 2, peak*1000, 2)
            rows.append(dict(batch=batch, flops=result['flops'], bytes=result['hbm_bytes']))
        profiles['native'][name] = dict(peak=peak, rows=rows)
    for dtype, width in PRECISIONS.items():
        gemm = []
        for batch in BATCHES:
            result = gemm_roofline(batch, 6144, 6144, width, 2, 2, 1000, 2)
            gemm.append(dict(batch=batch, flops=result['flops'], bytes=result['hbm_bytes']))
        profiles.setdefault('gemm', {})[dtype] = gemm

    for name, model in models.items():
        profiles[name] = {}
        for dtype in PRECISIONS:
            rows = []
            for batch in BATCHES:
                result = resources(model, batch, 8192, dtype)
                rows.append(dict(batch=batch, flops=result['tflop_per_step']*1e12,
                                 bytes=(result['weight_read_gb']+result['state_traffic_gb'])*1e9))
            profiles[name][dtype] = rows
    return profiles


def build():
    models = {name:backbone(name) for name in ('dense', 'moe')}
    experiments = {
        'cache': cache_sweep(models['dense'], models['moe']),
        'roofline': roofline_workloads(models),
        'quality': {f'{speed:.1f}': [time_to_quality(extra, speed) for extra in range(0, 101, 10)]
                    for speed in (1.2, 1.6, 2.0)},
        'serving': {str(slots): [serve(rate, slots) for rate in RATES] for slots in (8, 16, 32)},
    }
    return dict(experiments=experiments, engineering=engineering_cases(models))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='refresh the data inside the HTML lab')
    args = parser.parse_args()
    data = build()
    if args.write:
        prefix, separator, tail = LAB.read_text().partition('<script id="data" type="application/json">')
        if not separator or '</script>' not in tail:
            raise ValueError('missing simulation data element')
        _, suffix = tail.split('</script>', 1)
        payload = json.dumps(data['experiments'], ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        LAB.write_text(prefix + separator + payload + '</script>' + suffix)
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
