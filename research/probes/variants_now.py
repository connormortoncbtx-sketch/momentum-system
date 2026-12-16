import sys, os; sys.path.insert(0, "."); sys.path.insert(0, "automation")
import automation.counterfactual as C
C.VOUT = "/tmp/variants_preview.jsonl"
C.run_variants()
import json
for l in open(C.VOUT):
    r = json.loads(l); print(f"::notice::{r['date']} slot{r['slot']} {r['variant']:9} {r['ror']*100:+6.1f}%  credit/width {r['credit_frac']:.2f} {r['event']}")
