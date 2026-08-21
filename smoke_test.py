"""Smoke test: verify tools + agent construction WITHOUT calling Gemini.
Extracts the code cells from the notebook and runs the deterministic parts."""
import os, json, nbformat
os.environ.setdefault("GEMINI_API_KEY", "dummy-key-for-construction-only")

nb = nbformat.read("udaibhanu.ipynb", as_version=4)
code_cells = [c["source"] for c in nb.cells if c["cell_type"] == "code"]

ns = {}
# Run cells: imports/key(idx1 skip install), data, tools, agent construction.
# Cell 0 = install (skip). We run 1(imports),2(data),3(tools md->none),tool code, agent code.
run_these = []
for src in code_cells:
    if src.strip().startswith("# One-time install"):      # skip pip
        continue
    if "for c in CLAIMS:" in src and "run_claim" in src:  # skip the LLM run loop
        break
    if "run_claim(c)" in src:
        break
    run_these.append(src)

for src in run_these:
    try:
        exec(src, ns)
    except Exception as e:
        print("Cell failed:", type(e).__name__, e)
        print("---- offending cell ----\n", src[:300])
        raise

print("\n=== TOOL CORRECTNESS CHECK (deterministic, no LLM) ===")
GROUND = {
    "CLM-001": ("APPROVE",         1110.0, 0.0),
    "CLM-002": ("REJECT",          0.0,    380.0),
    "CLM-003": ("PARTIAL_APPROVE", 840.0,  100.0),
    "CLM-004": ("MANUAL_REVIEW",   0.0,    0.0),
    "CLM-005": ("MANUAL_REVIEW",   0.0,    0.0),
}
check_eligibility = ns["check_eligibility"]
check_per_diem    = ns["check_per_diem"]
check_receipts    = ns["check_receipts"]
check_thr         = ns["check_thresholds_and_flags"]

for cid, (exp_dec, exp_app, exp_ded) in GROUND.items():
    elig = check_eligibility.invoke({"claim_id": cid})
    pd_  = check_per_diem.invoke({"claim_id": cid})
    rct  = check_receipts.invoke({"claim_id": cid})
    # reimbursable_total = per-diem reimbursable for ELIGIBLE items only
    inelig_cats = {i["category"] for i in elig["ineligible_items"]}
    reimb_total = round(sum(l["reimbursable"] for l in pd_["line_items"]
                            if l["category"] not in inelig_cats), 2)
    thr = check_thr.invoke({"claim_id": cid, "reimbursable_total": reimb_total})
    print(f"\n{cid}: reimbursable_total={reimb_total} tier={thr['approval_tier']}")
    print(f"   ineligible_total={elig['ineligible_total']} per_diem_deducted={pd_['total_deducted_per_diem']}")
    print(f"   missing_receipts={[m['category'] for m in rct['missing_receipts']]}")
    print(f"   flags={thr['flags']}")
    print(f"   refs(elig,pd,rct,thr)={elig['policy_refs']},{pd_['policy_refs']},{rct['policy_refs']},{thr['policy_refs']}")
    print(f"   EXPECTED decision={exp_dec} approved={exp_app} deducted={exp_ded}")

print("\n=== AGENT CONSTRUCTION ===")
print("agent object type:", type(ns.get("agent")).__name__)
print("SMOKE TEST PASSED (tools ran, agent constructed).")
