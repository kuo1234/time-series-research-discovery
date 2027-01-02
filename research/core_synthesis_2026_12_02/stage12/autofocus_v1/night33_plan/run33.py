"""CPU workers. Trusted site supplies sealed feature parents and atomically claims jobs."""
import argparse
import json
from io33 import digest, read, write
from multiscale import CONTROLS, GRAPH, PAIR, POLICIES, combine, pair, requests, scan, split, split_requests


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    for op in ('scan','ask','pair','split'):
        q = sub.add_parser(op)
        q.add_argument('source')
        if op in ('pair','split'):
            q.add_argument('packet')
        if op != 'ask':
            q.add_argument('output')
        if op == 'scan':
            q.add_argument('--arm', choices=('MIX',*CONTROLS), default='MIX')
        if op in ('pair','ask'):
            q.add_argument('--policy', required=True,
                           choices=POLICIES+(('SPLIT',) if op == 'ask' else ()))
    q = sub.add_parser('combine')
    q.add_argument('source')
    q.add_argument('context')
    q.add_argument('high')
    q.add_argument('output')
    q.add_argument('--policy', choices=('HIGH90','HIGH60','SPLIT'), required=True)
    a = p.parse_args()
    if a.command == 'combine':
        keys = 'parent graph score mirror centers' if a.policy == 'SPLIT' else PAIR
        result = combine(read(a.source, GRAPH), read(a.context, PAIR), read(a.high, keys), a.policy)
    elif a.command == 'scan':
        result = scan(read(a.source, 'n phase0 phase1'), a.arm)
    else:
        third = a.command == 'split' or getattr(a,'policy','') == 'SPLIT'
        parent = read(a.source, PAIR if third else GRAPH)
        if a.command == 'ask':
            starts = split_requests(parent) if third else requests(parent, a.policy)
            print(json.dumps(dict(parent=digest(parent), starts=starts.tolist())))
            return
        packet = read(a.packet, 'parent starts views')
        result = split(parent, packet) if third else pair(parent, a.policy, packet)
    write(a.output, result)
    print(json.dumps(dict(key=digest(result), centers=len(result.get('centers', [])))))


if __name__ == '__main__':
    main()
