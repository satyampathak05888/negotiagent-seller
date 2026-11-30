**NegotiAgent AI – Seller: an autonomous seller agent that negotiates with AI buyers and never breaks business rules**

**Problem.** As shoppers send AI buyer agents to haggle for them, sellers need an agent that responds in seconds, at any hour, without giving away margin or refusing to move.

**Solution.** NegotiAgent is a seller agent built from four cooperating engines.
1. **Pricing Engine:** sets a dynamic list price from demand and stock level, and computes the profit-optimal price P* = C·ε/(ε−1) from price elasticity.
2. **Negotiation Engine:** concedes along a time-dependent curve (firm, linear or generous) and answers each buyer concession with a proportional one of its own.
3. **AI Decision Engine:** keeps a Bayesian estimate of the buyer's hidden budget, updated after every offer, and picks the counteroffer with the highest expected profit, P(accept)·(price − cost)·quantity.
4. **Policy Engine:** enforces hard rules (minimum margin, maximum discount, volume-tier discounts, stock limits, human approval above a set order value). It checks every outgoing message last, so the agent cannot violate policy even if the other engines misjudge the buyer.

The final output is always Accept, Counteroffer or Reject, with a plain-language message and a logged reason.

**Innovation.**
- Policy checking is separate from optimisation: the optimiser is free to be aggressive, and the policy layer guarantees safety.
- A Thompson-sampling bandit learns across negotiations which concession style earns the most profit.
- When a buyer's offer is below the floor, the agent proposes volume bundles (e.g. "100 units at a lower unit price") instead of only refusing, so both sides can still gain.
- A Nash-bargaining reference price is logged with each decision to show the deal is fair.
- Every decision is logged with its reason, so the agent is explainable.

**Results.** On 2,000 simulated negotiations with buyers of mixed budgets and strategies, NegotiAgent earned 70.2% of the profit an all-knowing seller could earn, against 66.2% for a fixed-discount baseline, with a higher deal rate (43.0% vs 40.0%) and zero policy violations (baseline: 153). In a test of 3,000 hostile negotiations with random offers, no price fell below the margin floor.

**Cost estimate.** The decision logic is pure arithmetic and runs on a single small CPU in milliseconds with no GPU, so the compute cost per negotiation is effectively zero. An optional language model, used only to phrase messages, would add roughly a fraction of a rupee per negotiation at current API prices. A small deployment (one cloud instance, API server and database) is expected to cost in the range of a few thousand rupees per month. These are estimates and not measured figures.

**Build summary.** Python (standard library only), exposed as a JSON API with two calls, /start and /offer, so any buyer agent can connect to it. Products, margins and policies are plain configuration. The repository includes the code, README, benchmark and test scripts.

**Impact.** Small sellers get 24x7 automated negotiation with guaranteed margin protection.
