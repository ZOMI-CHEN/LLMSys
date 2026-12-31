"""Python 3.9+, standard library. Run python3 integration.py [--check].
Regenerate browser inputs with python3 integration.py --write.
GB/s and MB are decimal. All bandwidths and rack budgets are teaching inputs.
"""
from pathlib import Path
from itertools import product
import json
import sys

# Endpoint graph, switch IDs are teaching labels. See figures gpu-server and
# baseboards. S0..3 each have two GPUs. E0/E1 are G593 FHHL branches.
GPU_SW = [0,0,1,1,2,2,3,3]
SOCKET = [0,0,1,1,0,1]
SYSTEMS = [
    ("HGX · 同交换芯片", [0,1,2,3], False),
    ("G593 · 本地扩展槽", [4,5], False),
    ("G593 · 对侧扩展槽", [4,5], True),
]
LOADS = [("网络接收", 0, 1, 0), ("host 送数", 1, 0, 0),
         ("混合输入与交换", 0.5, 0.5, 2)]
# Per GPU, per NIC, NIC switch to CPU, CPU to GPU switch, per socket,
# per direction of the CPU link, peer ingress per GPU pair, all in GB/s.
CAPS = [32,32,64,48,96,32,96]
HEIGHTS = [4, 6, 8, 10]
VR = dict(compute=18, switch=9, shelves=4, shelf_height=3, tor=2, gpu=4,
          upper=10, lower=8)


def mapping(system, ports):
    """One active ingress per GPU. Return NIC parents, bindings and affinity."""
    _, parents, remote = SYSTEMS[system]
    nic = [sw for sw in parents for _ in range(ports)]
    affinity = [[0 if sw == dst else 1 if SOCKET[sw] == SOCKET[dst] else 2
                 for sw in nic] for dst in GPU_SW]
    assigned = []
    for i, row in enumerate(affinity):
        level = 2 if remote else min(row)
        choices = [j for j, distance in enumerate(row) if distance == level]
        assigned.append(choices[i % len(choices)])
    return nic, assigned, affinity


def io(system=0, load=0, n=8, demand=32, ports=1):
    """Sum bytes per unit of useful input along each active directed path."""
    _, h, r, p = LOADS[load]
    nic, assigned, affinity = mapping(system, ports)
    demand_by_link = [{} for _ in CAPS]
    for i in range(n):
        dst, j = GPU_SW[i], assigned[i]
        src, cpu = nic[j], SOCKET[dst]
        staged = r if affinity[i][j] else 0
        cross = r if affinity[i][j] == 2 else 0
        for links, key, amount in zip(demand_by_link,
                (i, j, src, dst, cpu, cpu, dst),
                (1, r, staged, h+staged, h+staged, cross, p)):
            links[key] = links.get(key,0) + amount
    cost = [max(links.values())/cap for links,cap in zip(demand_by_link,CAPS)]
    rate = min(demand, 1/max(cost))
    return rate, [rate*c for c in cost]


def rack(height=6, power=40, per_kw=12, reserve=10, cooling=64,
         payload=600, ports=48):
    """Net budgets after all infrastructure. XE9680 mass only at 6U is sourced.
    Other heights use the same 107 kg for a controlled sensitivity analysis.
    """
    limits = [(42-reserve)//height, power//per_kw, cooling//per_kw,
              payload//107, ports//8]
    return min(limits), limits


def audit():
    assert [io(s)[0] for s in range(3)] == [16,8,8]
    assert [io(s,ports=2)[0] for s in range(3)] == [32,16,8]
    assert io(0,1)[0] == 24 and io(0,2,ports=2)[0] == 24
    assert rack() == (3, [5, 3, 5, 5, 6])
    assert rack(power=60)[0] == 5 and rack(power=60, payload=534)[0] == 4
    assert VR['upper']+VR['lower'] == VR['compute']
    assert VR['compute']*VR['gpu'] == 72
    assert VR['compute']+VR['switch']+VR['shelves']*VR['shelf_height'] == 39
    io_rows, rack_rows, maps = [], [], []
    for s,ports in product(range(3),[1,2]):
        nic, assigned, affinity = mapping(s, ports)
        assert all(row[j]==s for row,j in zip(affinity,assigned))
        maps.append([[s,ports], [nic,assigned,affinity]])
    for s,l,n,d,ports in product(range(3),range(3),range(1,9),range(4,65,4),[1,2]):
        rate, util = io(s,l,n,d,ports)
        # Independent check: packed devices fill one pair / socket first.
        _,h,r,p = LOADS[l]
        pair, socket = min(n,2), min(n,4)
        users = ((socket if s else pair)+ports-1)//ports
        amounts = (1,users*r,socket*r if s else 0,pair*(1 if s else h),
                   socket*(1 if s else h),socket*r if s==2 else 0,pair*p)
        assert all(abs(v-rate*a/c)<1e-10 for v,a,c in zip(util,amounts,CAPS))
        assert abs(max(rate/d,*util)-1) < 1e-10
        io_rows.append([[s,l,n,d,ports], [rate,util]])
    for args in product(HEIGHTS,[0,35,36,40,48,60,96],[8,12,16],[0,10,20],
                        [0,36,64,96],[106,321,534,600,1200],[0,24,48,80]):
        h,b,p,u,q,m,t = args
        valid = [k for k in range(11) if k*h+u <= 42 and k*p <= b
                 and k*p <= q and k*107 <= m and k*8 <= t]
        assert rack(*args)[0] == max(valid)
        rack_rows.append([args,rack(*args)])
    return io_rows,rack_rows,maps


if __name__ == '__main__':
    io_rows,rack_rows,maps = audit()
    print("I/O points:",len(io_rows),"rack combinations:",len(rack_rows))
    for s,system in enumerate(SYSTEMS):
        print(system[0], [round(io(s,0,n)[0],3) for n in range(1,9)])
    print("Rack (servers, five limits):",rack())
    print("VR NVL72:", VR["gpu"]*VR["compute"], "GPUs,",
          VR["compute"]+VR["switch"]+VR["shelf_height"]*VR["shelves"],
          "RU before management and other equipment")
    config = dict(systems=SYSTEMS, loads=LOADS, heights=HEIGHTS, vr=VR, gpu=GPU_SW, socket=SOCKET, caps=CAPS)
    path = Path(__file__).with_name("inputs.js")
    source = "const inputs = " + json.dumps(config,ensure_ascii=False,indent=2) + ";\n"
    if '--write' in sys.argv:
        path.write_text(source,encoding='utf-8')
    if '--check' in sys.argv:
        assert path.read_text(encoding='utf-8') == source
    if '--json' in sys.argv:
        print(json.dumps([io_rows,rack_rows,maps]))
