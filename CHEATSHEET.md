# Interview Cheat Sheet — Travel Reimbursement Approval Agent

Study this before the interview. If you can say the "Why" column in your own words, you're ready.

---

## The 5 claims and their correct decisions

| Claim | Decision | approved / deducted | Why (say this out loud) |
|---|---|---|---|
| **CLM-001** | APPROVE | 1110 / 0 | Every item eligible, all receipts present, nothing over a per-diem cap (lodging $180 < $200, meals $60 < $75). Total $1,110 is in an approvable tier (POL-APR-02). |
| **CLM-002** | REJECT | 0 / 380 | Spa and minibar are both ineligible (POL-CAT-02). Nothing is reimbursable, so it's a full reject — not a manual review. |
| **CLM-003** | PARTIAL_APPROVE | 840 / 100 | Lodging is $250/night but the cap is $200/night (POL-PD-02), so $100 is deducted. Airfare and meals are fine. Reimburse $840, deduct $100. |
| **CLM-004** | MANUAL_REVIEW | 0 / 0 | THREE triggers at once: business-class airfare (POL-AIR-01), missing lodging receipt (POL-RCT-01/02), and total > $2,000 (POL-APR-03). A human decides; amounts stay 0. |
| **CLM-005** | MANUAL_REVIEW | 0 / 0 | The $220 dinner is > $25 and has no receipt. A missing required receipt routes to review (POL-RCT-02) so a reviewer can request it — it is NOT silently rejected. |

---

## The three questions you WILL be asked, and your answers

**Q: "Why isn't the $1,110 claim (CLM-001) sent to a manager for approval?"**
> POL-APR-01 says the agent auto-approves up to $500, but the policy's *Decision Guidance*
> section defines "Approve" as any total within POL-APR-01 **or** POL-APR-02 (i.e. up to
> $2,000). I took the Decision-Guidance reading and documented it. Only totals over $2,000
> (POL-APR-03) exceed the agent's authority and go to Manual Review.

**Q: "Why is the $2,400 business-class fare in CLM-004 not deducted?"**
> POL-AIR-01 says business/first class is a policy *exception* routed to Manual Review, and
> explicitly says it is NOT auto-deducted because a pre-approval may exist. So the agent
> doesn't decide — it defers to a human, and leaves the amounts at 0.

**Q: "What if the LLM hallucinates a reimbursement amount?"**
> It can't. The LLM never does arithmetic — all amounts and policy checks come from
> deterministic Python tools. The LLM only chooses which tools to call, adjudicates
> conflicts, and writes the explanation. The final decision is validated against a Pydantic
> schema, and any failure falls back to MANUAL_REVIEW.

---

## Architecture in one breath
> "The LLM orchestrates; deterministic tools compute. I used LangChain 1.x's `create_agent`
> (the LangGraph-based successor to AgentExecutor) to run the tool-calling loop, five Python
> tools do all the policy logic and math, and the final answer is coerced into a Pydantic
> schema with a MANUAL_REVIEW fail-safe."

## The tools (what each one does)
1. `policy_lookup` — returns the text of POL-* rules (grounding).
2. `check_eligibility` — flags ineligible items (POL-CAT-01/02).
3. `check_per_diem` — applies the meal/lodging/transport caps (POL-PD-01/02/03).
4. `check_receipts` — finds missing required receipts (POL-RCT-01/02).
5. `check_thresholds_and_flags` — approval tier, business-class exception, late submission,
   duplicates (POL-APR-*, POL-AIR-01, POL-TIME-01).

Design rule: tools **never stop at the first problem** — they report every finding, so a
claim like CLM-004 surfaces all three policy refs, not just one.

## One known simplification (mention it before they find it)
> On CLM-005 the per-diem tool shows a notional $145 deduction on the dinner (it scores $220
> against a 1-day $75 cap). But the claim routes to Manual Review for the missing receipt and
> the MANUAL_REVIEW rule zeroes both amounts, so the output is correct. I deliberately didn't
> add per-head meal logic because the policy doesn't define a per-person rule — inventing one
> would be inventing policy.
