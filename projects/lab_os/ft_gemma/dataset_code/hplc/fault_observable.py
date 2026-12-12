import collections
import json
import sys

c=collections.Counter()
with open(sys.argv[1]) as file:
 for line in file:
  x=json.loads(line); msgs=json.loads(x['row']['prompt']); f=x['meta']['faults'][0]['fault_type']; w=any(json.loads(z['content']).get('warnings') for z in msgs if z['role']=='tool'); c[(f,bool(w))]+=1
print(c)
