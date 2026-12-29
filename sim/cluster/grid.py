"""Run energy_memory.py conditions listed on stdin-like args 'e,arm,scale,n,dt,cfl,seed' in turn."""

import subprocess
import sys

for a in sys.argv[1:]:
    subprocess.run([sys.executable, "sim/energy_memory.py", *a.split(",")], check=False)
