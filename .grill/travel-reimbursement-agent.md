# Grill: Travel Reimbursement Approval Agent (candidate assignment)
Date: 2026-08-21

## Intent
Build the assignment notebook with the real goal of **getting hired**, not just passing a
checklist. Winning = being the obvious hire to an AI-engineer reviewer who judges agent
design and who has personally verified the correct decisions for the 5 sample claims.

## Constraints
- Single runnable Jupyter notbook (`udaibhanu.ipynb`), top-to-bottom, no manual steps.
- Free-tier / open-source / local tools only. Stack chosen: **Gemini API + LangChain**
  (`create_tool_calling_agent` + `AgentExecutor`).
- Final code cell must emit a JSON array, one object per claim, with EXACTLY the fields:
  claim_id, decision (APPROVE|PARTIAL_APPROVE|REJECT|MANUAL_REVIEW), approved_amount,
  deducted_amount, missing_docs, policy_refs, confidence, explanation, tools_used.
- Must include a data-driven dashboard + a UI, and a "Design Notes & Reasoning" section.
- Timeboxed 2-3 days; small working prototype beats broad fragile one.

## Key decisions
- Decision: Reviewer treated as an **AI engineer judging agent design**. Reason: assignment
  is dense with agentic language ("show how the LLM decides when to use tools", MCP). This
  rules out a rules-engine-with-LLM-explanation wrapper, which this audience sees through.
- Decision: **LLM orchestrates, tools compute.** The LLM decides which tools to call and
  adjudicates conflicts + writes explanations; all math/policy logic lives in deterministic
  Python tools. Reason: satisfies AI-engineer's want for real tool-calling AND guarantees
  correct numbers (LLM never does arithmetic). Alternative rejected: let the LLM compute
  amounts (hallucination risk, fails "reliability" criterion).
- Decision: **Pydantic `with_structured_output` on the final decision step**, wrapped so any
  validation failure falls back to MANUAL_REVIEW. Reason: spec demands exact schema; this is
  the "reliability/fallback" the rubric rewards. Alternative rejected: parse the agent's free
  text (brittle).
- Decision: **Tools run to completion and aggregate** (no fail-fast). Reason: CLM-004 has 3
  simultaneous manual-review triggers; must surface all policy_refs, not stop at the first.
- Decision: **Approval-tier Reading A** — agent auto-emits APPROVE for compliant claims up to
  $2,000 (POL-APR-01 + POL-APR-02 both "approvable tiers"); only >$2,000 (POL-APR-03) forces
  MANUAL_REVIEW. Reason: the policy's "Decision Guidance" section lumps APR-01 and APR-02
  under "Approve", overriding the literal "by the agent" phrasing in APR-01. MUST be stated
  in Design Notes. Alternative (Reading B: agent only auto-approves <=$500) rejected on that
  basis.
- Decision: For **MANUAL_REVIEW claims, approved_amount = 0 and deducted_amount = 0.** Reason:
  nothing is adjudicated yet; a human decides. Critically, business-class fare in CLM-004 is
  explicitly NOT auto-deducted (POL-AIR-01), so $2,400 must not land in deducted_amount.

## Ground-truth decisions for the 5 claims (used to validate the agent)
- CLM-001 APPROVE  -> approved 1110 / deducted 0. All eligible, under caps, tier POL-APR-02.
- CLM-002 REJECT   -> approved 0 / deducted 380. Spa + minibar both POL-CAT-02 ineligible.
- CLM-003 PARTIAL  -> approved 840 / deducted 100. Lodging $250/night > $200 cap (POL-PD-02).
- CLM-004 MANUAL   -> 0 / 0. POL-AIR-01 (biz class) + POL-RCT-01 (missing lodging receipt) +
                      POL-APR-03 (>$2000). Surface all three refs.
- CLM-005 MANUAL   -> 0 / 0. $220 meal > $25 needs receipt, missing -> POL-RCT-02 routes to
                      review (NOT reject).

## Surfaced assumptions
- Screener likely does NOT run the notebook -> all cell outputs must be committed/visible in
  the pushed .ipynb; narrative must read as a story for a non-runner.
- Both reviewers = technical; the live interview will probe "why?" on every decision.

## Open questions
- Whether LangChain installs cleanly on Python 3.14 (bleeding edge). Fallback plan if not:
  google-genai SDK (already installed) with a hand-written tool loop.
- Candidate's ability to verbally defend each decision in the live interview is the real risk
  identified during grilling; the notebook is written to double as study material for that.

## Out of scope
- Production concerns (auth, persistence, multi-currency, real receipt OCR).
- Inventing additional claims — only the 5 provided are evaluated.
