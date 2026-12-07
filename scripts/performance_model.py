"""Reusable analytical budgets and teaching simulations for LLMSys."""

from collections import deque
from dataclasses import dataclass, field
import math
import random

from estimate_decode_workload import estimate as decode
from estimate_memory import estimate as memory
from estimate_model_flops import estimate as flops
from llmsys_common import backbone, cache_components, compressed_cache_components, load_config


DENSE_GQA_BYTES_PER_TOKEN = cache_components(backbone('dense'), 1, 1, 'bf16')['main_kv_bytes']
PRECISIONS = {
    'BF16': (0.5, 2),
    'FP8': (1.0, 1),
    'MXFP8': (1.0, 1 + 1/32),
    'FP4': (2.0, 0.5 + 1/16),
}
BATCHES = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
RATES = (4, 8, 12, 16, 20, 24, 32, 40, 56, 72, 96)


def gemm_roofline(m, k, n, weight_bytes, input_bytes, output_bytes, peak_tflops,
                  bandwidth_tb_s, extra_bytes=0):
    """Ideal one-pass traffic. Caller supplies the peak of the actual compute path."""
    if min(m, k, n, weight_bytes, input_bytes, output_bytes, peak_tflops, bandwidth_tb_s) <= 0 or extra_bytes < 0:
        raise ValueError('GEMM dimensions, precision widths, peak and bandwidth must be positive')
    operations = 2 * m * k * n
    traffic = weight_bytes*k*n + input_bytes*m*k + output_bytes*m*n + extra_bytes
    intensity = operations/traffic
    achieved = min(peak_tflops, bandwidth_tb_s*intensity)
    return dict(flops=operations, hbm_bytes=traffic, intensity=intensity,
                ridge=peak_tflops/bandwidth_tb_s, tflops=achieved,
                latency_ms=operations/(achieved*1e9))


def roofline(batch, precision, bandwidth_tb_s):
    peak_pf, operand_bytes = PRECISIONS[precision]
    result = gemm_roofline(batch, 6144, 6144, operand_bytes, operand_bytes, 2,
                           peak_pf*1000, bandwidth_tb_s)
    return dict(batch=batch, **{key:result[key] for key in ('intensity','ridge','tflops','latency_ms')})


def resources(config, batch, context, dtype):
    resident = memory(config, context, batch, dtype, 'bf16')
    reads = decode(config, batch, context, dtype, 'bf16')
    work = flops(config, 'decode', context, batch=batch)
    state_bytes = sum(reads[key] for key in
                      ('kv_read_bytes', 'kv_write_bytes', 'state_read_bytes', 'state_write_bytes'))
    return dict(batch=batch, context=context,
                backbone_gb=(resident['weight_bytes']-resident['ngram_table_bytes'])/1e9,
                host_table_gb=resident['ngram_table_bytes']/1e9,
                cache_gib=resident['language_cache_bytes']/2**30,
                weight_read_gb=reads['weight_bytes_expected']/1e9,
                state_traffic_gb=state_bytes/1e9,
                host_lookup_mb=reads['ngram_lookup_bytes_upper']/1e6,
                experts=reads['expected_unique_routed_experts_per_layer'],
                tflop_per_step=work['total_flops']/1e12)


def cache_sweep(dense, moe):
    """Compare layout capacity at identical context lengths and BF16 KV precision."""
    compressed = load_config('llmsys-v4-style-cache')
    rows = []
    for context in CONTEXTS:
        d = cache_components(dense, context, 1, 'bf16')
        m = cache_components(moe, context, 1, 'bf16')
        visible = cache_components(moe, context, 1, 'bf16', selected_history=True)
        v = compressed_cache_components(compressed, context, 1, 'bf16')
        rows.append(dict(context_k=context//1024, full_gqa_gib=4*d['main_kv_bytes']/2**30,
                         hybrid_gib=sum(d.values())/2**30, dsa_gib=sum(m.values())/2**30,
                         compressed_gib=sum(v.values())/2**30,
                         dsa_main_read_mib=visible['main_kv_bytes']/2**20,
                         dsa_index_read_mib=visible['index_key_bytes']/2**20))
    return rows


def expert_coverage(batch, hot_share, expert_count, top_k):
    """Each token independently chooses a pool, then Top-k distinct experts in it."""
    hot_count = expert_count // 4
    cold_count = expert_count - hot_count
    hot = hot_count*(1-(1-hot_share*top_k/hot_count)**batch)
    cold = cold_count*(1-(1-(1-hot_share)*top_k/cold_count)**batch)
    return dict(batch=batch, experts=hot+cold, hot_load_pct=100*hot_share,
                hottest_group_multiple=hot_share/(hot_count/expert_count))


def message_latency(payload_kib, alpha_us, bandwidth_gb_s):
    transfer = payload_kib*1024/(bandwidth_gb_s*1000)
    return dict(payload_kib=payload_kib, startup_us=alpha_us,
                transfer_us=transfer, message_us=alpha_us+transfer)


def queue_wait(utilization_pct, cv):
    service_ms = 40
    rho = utilization_pct/100
    wait = rho*service_ms*(1+cv**2)/(2*(1-rho))
    return dict(utilization_pct=utilization_pct, service_cv=cv, waiting_ms=wait,
                residence_ms=wait+service_ms)


def scaling(ranks, bandwidth_gb_s, alpha_us, overlap):
    # 1 GB gradient bucket per replica, fixed global work, 120 ms at one rank.
    ring_ms = 2 * (ranks-1) * alpha_us / 1000 + 1000 * 2 * (ranks-1)/ranks / bandwidth_gb_s
    compute_ms = 120 / ranks
    # overlap is the fraction of compute time available for overlap.
    step_ms = compute_ms + max(0, ring_ms - overlap * compute_ms)
    return dict(ranks=ranks, ring_ms=ring_ms, compute_ms=compute_ms,
                step_ms=step_ms, efficiency_pct=100 * 120 / (ranks * step_ms))


def time_to_quality(extra_pct, speed):
    baseline_tokens = 1e12
    baseline_rate = 100_000
    baseline_days = baseline_tokens / baseline_rate / 86400
    return dict(extra_pct=extra_pct, speed=speed, fp8_days=baseline_days,
                low_precision_days=baseline_days * (1 + extra_pct/100) / speed)


@dataclass
class Request:
    arrival: float
    prompt: int
    output: int
    emitted: list = field(default_factory=list)


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction)-1]


def serve(rate, slots, ttft_slo_ms=250, tpot_slo_ms=70, *, cache_budget_tokens=None):
    """Finite open-loop trace. Admit FCFS and run one nonpreemptible GPU round."""
    rng = random.Random(14)
    arrival = 0.0
    requests = []
    for _ in range(240):
        arrival += rng.expovariate(rate)
        requests.append(Request(arrival, rng.choice((256, 512, 1024, 2048)),
                                rng.choice((8, 16, 24, 32))))
    if cache_budget_tokens is not None and cache_budget_tokens < max(r.prompt + r.output - 1 for r in requests):
        raise ValueError('cache budget cannot fit the largest request in the trace')
    pending = deque(requests)
    active = []
    now = 0.0
    peak_history_tokens = 0
    while pending or active:
        if not active:
            now = max(now, pending[0].arrival)
        prompt_tokens = 0
        reserved = sum(r.prompt + r.output - 1 for r in active)
        while pending and pending[0].arrival <= now and len(active) < slots:
            request = pending[0]
            reservation = request.prompt + request.output - 1
            if cache_budget_tokens is not None and reserved + reservation > cache_budget_tokens:
                break
            pending.popleft()
            reserved += reservation
            active.append(request)
            prompt_tokens += request.prompt
        decode_count = sum(bool(request.emitted) for request in active)
        # Prefill runs first and emits token 1. Existing requests decode afterward.
        prefill_end = now + (0.003 + prompt_tokens/125_000 if prompt_tokens else 0)
        now = prefill_end + (0.006 + decode_count*0.00075 if decode_count else 0)
        for request in active:
            request.emitted.append(now if request.emitted else prefill_end)
        history_tokens = sum(r.prompt + len(r.emitted)-1 for r in active)
        peak_history_tokens = max(peak_history_tokens, history_tokens)
        active = [request for request in active if len(request.emitted) < request.output]
    ttft = [1000 * (r.emitted[0]-r.arrival) for r in requests]
    tpot = [1000 * (r.emitted[-1]-r.emitted[0])/(r.output-1) for r in requests]
    itl = [1000 * (end-start) for r in requests for start,end in zip(r.emitted, r.emitted[1:])]
    qualified = [r for r, first, gap in zip(requests, ttft, tpot)
                 if first <= ttft_slo_ms and gap <= tpot_slo_ms]
    good = len(qualified)
    return dict(rate=rate, slots=slots, p99_ttft_ms=percentile(ttft, .99),
                p99_tpot_ms=percentile(tpot, .99), p99_itl_ms=percentile(itl, .99),
                median_user_tok_s=1000/percentile(tpot, .5),
                output_tok_s=sum(r.output for r in requests)/now,
                completed_req_s=len(requests)/now, goodput_req_s=good/now,
                attainment_pct=100*good/len(requests),
                goodput_tok_s=sum(r.output for r in qualified)/now,
                peak_history_tokens=peak_history_tokens,
                peak_gqa_gib=peak_history_tokens*DENSE_GQA_BYTES_PER_TOKEN/2**30)


def task_cost(success_pct, deadline_pct):
    # Same task mix. Cost includes failed attempts, tools and internal retries.
    success = success_pct / 100
    return dict(success_pct=success_pct, dense_usd=.10/.40, moe_usd=.20/success,
                dense_goodput_req_s=2*.40*deadline_pct/100,
                moe_goodput_req_s=2*success*deadline_pct/100)



def alpha_beta(payload_bytes, startup_us, bandwidth_gb_s):
    return (startup_us*1e-6) + payload_bytes/(bandwidth_gb_s*1e9)


def phase_transfer(config, prompt, batch, layers, startup_us, bandwidth_gb_s):
    """PD transfers per request; AF sends and returns one activation per layer."""
    state = cache_components(config, prompt, 1, 'bf16')
    kv = sum(state.values())
    activation = batch*config['hidden_size']*2
    return dict(pd_bytes=kv, af_message_bytes=activation, af_bytes=2*layers*activation,
                pd_ms=1000*alpha_beta(kv, startup_us, bandwidth_gb_s),
                af_ms=2000*layers*alpha_beta(activation, startup_us, bandwidth_gb_s))


def training_budget(step_flops, tokens_per_step, gpus, peak_tflops, mfu, active, total_tokens):
    peak = gpus*peak_tflops*1e12
    step = step_flops/(peak*mfu)
    steady = tokens_per_step/step
    return dict(step_ms=step*1000, steady_tok_s=steady, wall_tok_s=steady*active,
                days=total_tokens/(steady*active*86400))


def moe_rank_budget(config, batch, hot_share, ranks, peak_tflops, hbm_tb_s,
                    startup_us, link_gb_s):
    """Expected hot and cold rank loads. Serial dispatch, routed experts, combine."""
    ffn = config['ffn']
    experts, top_k, inner = (ffn[k] for k in ('routed_experts','top_k','expert_intermediate_size'))
    per_rank = experts//ranks
    if ranks%4 or experts%ranks or experts//4 < top_k:
        raise ValueError('ranks must partition the hot and cold expert pools')
    matrix_weights = 3*config['hidden_size']*inner
    rows = {}
    for label, rank_count, mass in [('hot',ranks//4,hot_share),('cold',3*ranks//4,1-hot_share)]:
        per_expert_prob = mass*top_k/(rank_count*per_rank)
        assignments = batch*mass*top_k/rank_count
        distinct = per_rank*(1-(1-per_expert_prob)**batch)
        weight_bytes = 2*matrix_weights*distinct
        arithmetic = 2*matrix_weights*assignments
        remote = assignments*(1-1/ranks)*config['hidden_size']*2
        local_time = max(arithmetic/(peak_tflops*1e12), weight_bytes/(hbm_tb_s*1e12))
        rows[label] = dict(assignments=assignments, expert_count=distinct, weight_gb=weight_bytes/1e9,
                           intensity=arithmetic/weight_bytes if weight_bytes else 0,
                           expert_ms=1000*local_time, remote_kib=remote/1024)
    # Token sources are uniform; busiest ingress (or its reverse on return) sets the bound here.
    phase = alpha_beta(max(row['remote_kib'] for row in rows.values())*1024, startup_us, link_gb_s)
    return dict(**rows, resident_expert_gb=2*matrix_weights*per_rank*config['layers']/1e9,
                phase_ms=phase*1000, layer_ms=1000*phase*2+max(r['expert_ms'] for r in rows.values()))


def rollout_queue(seconds, generated, valid_fraction, reward_capacity, train_capacity,
                  max_age_seconds=None):
    """Deterministic one-second FIFO buckets; reward capacity handles valid candidates."""
    fifo = deque()
    acquired = min(generated*valid_fraction, reward_capacity)
    rows = []
    for second in range(1, seconds+1):
        fifo.append((second, acquired))
        dropped, trained, weighted_age = 0, 0, 0
        while fifo:
            created, count = fifo[0]
            age = second-created
            if max_age_seconds is not None and age > max_age_seconds:
                dropped += count
                fifo.popleft()
                continue
            if trained == train_capacity:
                break
            used = min(count, train_capacity-trained)
            trained += used
            weighted_age += age*used
            fifo.popleft()
            if count > used:
                fifo.appendleft((created, count-used))
        rows.append(dict(second=second, consumed=trained, dropped=dropped, backlog=sum(n for _,n in fifo),
                         mean_age_seconds=weighted_age/trained if trained else 0.0))
    return rows


def reasoning_budget(candidates, single_accuracy, generation_cost, verification_cost=0,
                     verifier_success=1):
    accuracy = (1-(1-single_accuracy)**candidates)*verifier_success
    cost = candidates*(generation_cost+verification_cost)
    return dict(candidates=candidates, accuracy_pct=100*accuracy, cost=cost,
                cost_per_correct=cost/accuracy if accuracy else None)


def fleet_economics(gpus, output_per_gpu, qualified_token_share, it_w_per_gpu, pue, usd_per_gpu_hour):
    output = gpus*output_per_gpu
    good = output*qualified_token_share
    watts = gpus*it_w_per_gpu*pue
    usd_s = gpus*usd_per_gpu_hour/3600
    return dict(output=output, token_goodput=good, facility_watts=watts, tokens_j=output/watts,
                good_tokens_j=good/watts, usd_million_output=1e6*usd_s/output,
                usd_million_good=1e6*usd_s/good if good else None)


def split_pool_capacity(prefill_gpus, decode_gpus, gpus_per_group, prefill_rate, decode_rate,
                        state_bytes, link_tb_s):
    if prefill_gpus%gpus_per_group or decode_gpus%gpus_per_group:
        raise ValueError('pool sizes must be multiples of the group size')
    prefill = prefill_gpus//gpus_per_group*prefill_rate
    decode = decode_gpus//gpus_per_group*decode_rate
    capacity = min(prefill, decode)
    return dict(prefill_req_s=prefill, decode_req_s=decode,
                required_tb_s=capacity*state_bytes/1e12,
                cut_req_s=link_tb_s*1e12/state_bytes,
                capacity_req_s=min(capacity, link_tb_s*1e12/state_bytes))


def vision_budget(width, height, patch, attention_width, text_tokens):
    if width%patch or height%patch:
        raise ValueError('resolution must be patch-aligned')
    patches = (width//patch)*(height//patch)
    prefill = patches+text_tokens
    return dict(patches=patches, encoder_attention_flops=4*attention_width*patches**2,
                prefill_tokens=prefill, prefill_pairs=prefill*(prefill+1)//2)


def video_budget(media_s, nfe, encoder_s, dit_s, vae_s, other_s):
    total = encoder_s+nfe*dit_s+vae_s+other_s
    return dict(seconds=total, rtf=total/media_s, rtfx=media_s/total)


def controller_budget(frequency_hz, perception_ms, semantic_ms, action_ms, execution_ms, queue_ms=0):
    deadline = 1000/frequency_hz
    total = perception_ms+semantic_ms+action_ms+execution_ms+queue_ms
    return dict(deadline_ms=deadline, total_ms=total, slack_ms=deadline-total)


def retry_budget(success, attempts, cost_per_attempt, joules_per_attempt):
    expected = sum((1-success)**i for i in range(attempts))
    completed = 1-(1-success)**attempts
    return dict(success_rate=completed, expected_attempts=expected,
                usd_per_task=expected*cost_per_attempt, joules_per_task=expected*joules_per_attempt,
                usd_per_success=expected*cost_per_attempt/completed if completed else None,
                joules_per_success=expected*joules_per_attempt/completed if completed else None)


def engineering_cases(models):
    dense, moe = models['dense'], models['moe']
    w01 = load_config('reference-workloads')['workloads']['W01']
    batch = w01['global_token_batch']
    train = {}
    for name, model in models.items():
        estimate = flops(model, 'train', w01['sequence_length'], tokens=batch)
        train[name] = {str(gpus):training_budget(estimate['total_flops'], batch, gpus, 2000,
                                                mfu, .92, w01['tokens'])
                       for gpus,mfu in [(128,.55), (1024,.50), (10240,.45)]}
        train[name]['flops'] = estimate['total_flops']
    phase = {name:phase_transfer(model, 8192, 32, model['layers'], 5, 100)
             for name,model in models.items()}
    return dict(training=train, pd_af=phase,
                pd_pool={str(p):split_pool_capacity(p,1024-p,8,80,30,phase['moe']['pd_bytes'],1)
                         for p in (256,280)},
                vision={str(n):vision_budget(n,n,16,768,512) for n in (224,448,896)},
                video={str(n):video_budget(10,n,.5,.8,3,.5) for n in (7,15,30)},
                control={str(delay):controller_budget(20,12,18,11,5,delay) for delay in (0,8)},
                retry=retry_budget(.6,2,.10,80),
                ep={str(share):moe_rank_budget(moe,32,share,32,2500,8,2,100)
                    for share in [.25,.8]},
                rl={name:rollout_queue(12,1000,.8,1000,600,age)
                    for name,age in [('fifo',None),('expiry',2)]},
                reasoning={str(p):[reasoning_budget(n,p,.02,.002) for n in (1,2,4,8,16)]
                           for p in [.1,.3,.6]},
                amdahl=[dict(ranks=n, **{str(f):1/(1-f+f/n) for f in (.5,.9,.99)})
                        for n in (1,2,4,8,16,32,64)],
                economy=fleet_economics(1024,1000,.85,1000,1.2,3),
                budget_serving={str(cap):serve(32,32, cache_budget_tokens=cap)
                                for cap in (16384,32768,65536)})
