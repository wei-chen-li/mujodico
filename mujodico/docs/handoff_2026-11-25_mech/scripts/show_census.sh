#!/bin/bash
# usage: show_census.sh <dir> <prefix> <Task> [a:b]
cd /storage/ice1/5/3/gchou3/mujodico-dev/mujodico_transfer_2026-11-24/mujodico-main-dev/mujodico/docs/handoff_2026-11-25_mech
source ../../../pace_env.sh
../../../.venv/bin/python scripts/census.py $1 $2 $3 ${4:-0:20} 2>&1 | grep -v Warn | python3 -c "
import sys, json
n = 0; st_ip = 0; st_h = 0; lift = 0
for l in sys.stdin:
    if l.startswith('{'):
        r = json.loads(l); n += 1
        st_ip += r.get('ip_first_strad') is not None; st_h += r.get('cls') == 'STRAD'
        lift += (r.get('r_ddp') or 1) < 0.3
        print('  s%2d ip %2d | handoff %-5s gL %5.1f gR %5.1f opp %5.2f | last IP %-5s gL %5.1f gR %5.1f opp %5.2f first-strad@%s | r_ddp %s' % (r['seed'], r['n_ip'], r.get('cls'), r.get('gL', -1), r.get('gR', -1), r.get('opp', 0), r.get('ip_cls'), r.get('ip_gL', -1), r.get('ip_gR', -1), r.get('ip_opp', 0), r.get('ip_first_strad'), r.get('r_ddp')))
    else: print(l.strip())
print('  n', n, '| IP reached a straddle:', st_ip, '| hand-off is a straddle:', st_h, '| lifted (r < 0.3) after the DDP its:', lift)
"
