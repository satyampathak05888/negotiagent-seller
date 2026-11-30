# NegotiAgent AI – Seller
AgentX: The Agentic Commerce Challenge (Techfest, IIT Bombay) · Team Crazy

An autonomous seller agent that negotiates with AI buyer agents, decides discounts and pricing, protects a minimum margin and follows business policies. Pure Python standard library: no installs.

## Run
```
python negotiagent.py demo    # one negotiation transcript + audit_log.json
python negotiagent.py bench   # 2000 negotiations vs a fixed-discount baseline
python negotiagent.py test    # 3000 hostile negotiations, checks policy invariants
python negotiagent.py serve   # JSON API: POST /start, POST /offer (port 8080)
```

API example:
```
POST /start  {"sku":"PHN-02","qty":50}   -> {"session":"ab12cd34","action":"counter","price":373.33,...}
POST /offer  {"session":"ab12cd34","price":330}  -> {"action":"counter|accept|reject","price":...,"message":...}
```

## Architecture
Buyer offer -> Policy Engine -> Pricing Engine -> AI Decision Engine -> Negotiation Engine -> Accept / Counter / Reject (+ audit log)

| Engine | What it does | Math |
|---|---|---|
| Pricing | Dynamic list price from demand and stock; profit-optimal price | `P* = C·ε/(ε−1)`, list × (1 + 0.15(D−1) − 0.10(inv−1)) clamped to [0.9, 1.15] |
| Negotiation | Time-dependent concession, reward buyer concessions | `P(t) = P_start − (P_start − P_res)·(t/T)^(1/β)`, reciprocity `Δs = λ·Δb` |
| AI Decision | Bayesian estimate of the buyer's hidden budget, picks the offer with best expected profit | `P(B\|offers) ∝ P(offers\|B)·P(B)`, `EU(p) = P(accept\|p)·(p−C)·Q` |
| Policy | Hard rules, last word on every message | `P_min = max(C/(1−m), list·(1−discount_cap(Q)))`, stock check, human approval above a value threshold |

Extras: Thompson-sampling bandit that learns which concession strategy (boulware / linear / conceder) earns the most; Nash bargaining reference price `(C + B̂)/2` logged with every decision; volume-bundle counteroffers ("100 units at X each"); lowball walk-away; full audit log with the reason for each decision.

## Results (2000 simulated negotiations, mixed buyers)
| Metric | NegotiAgent | Fixed-discount baseline |
|---|---|---|
| Deal rate | 43.0% | 40.0% |
| Total profit | 4,263,929 | 4,019,501 |
| Profit vs oracle (knows buyer budget) | 70.2% | 66.2% |
| Policy violations | **0** | 153 |

Many buyers have budgets below our floor, so no profitable deal exists for them. That is why the deal rate is not higher.

## Extending
- Plug an LLM into `Decision.message` for natural-language replies (the numbers stay decided by the engines).
- Replace `BuyerAgent` with the organizers' buyer agent: only `open_session` and `respond` need to be called.
- Edit `Policy` and `default_catalog()` to match the competition's products and rules.
