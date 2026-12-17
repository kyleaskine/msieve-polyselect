"""AS660 common-target sensitivity to GPU timing and the production q band."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'20261213_stopping'))
import cost

run = Path(sys.argv[1]) if len(sys.argv)>1 else HERE
data = json.loads((run/'results.json').read_text())
assert list(data['settings']['polys']) == ['s0007','s0010']
targets = (900,1000,1100,1200,1350)
cost.write(run,targets)
print('Range (M), s0010 yield change vs s0007 (%), lower and upper 95% bounds')
for low,high in [(80,500),(80,920),(150,920),(220,920)]:
    print(low,high,*(round(x,3) for x in cost.yield_gain(data,low*1e6,high*1e6)))
print('Equal time per root, target (M) and GPU hours saved by s0010')
for t,_,pair in cost.table(cost.equal_timing(data),targets=targets):
    if pair:
        print(t,round((pair[0][1]-pair[1][1])*24,2))
