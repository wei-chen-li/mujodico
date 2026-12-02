#!/bin/bash
# kill SHK1 / SHK2 restart solver processes on the old p29_c nodes (restarts return their input: 10/10); runs until those jobs end
while squeue -u $USER -h -n p29_c | grep -q .; do
  for n in $(squeue -u $USER -h -n p29_c -o %N | sort -u); do
    ssh -o BatchMode=yes -o ConnectTimeout=10 $n "ps -u $USER -o pid=,args= | grep '[p]lfv_dump.py GripperCubeStackSymH [0-9:]* SHK[12] ' | awk '{print \$1}' | xargs -r kill" 2>/dev/null
  done
  sleep 120
done
