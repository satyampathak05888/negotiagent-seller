#!/usr/bin/env python3
"""
NegotiAgent AI - Seller
AgentX: The Agentic Commerce Challenge (Techfest, IIT Bombay)

An autonomous seller agent that negotiates with AI buyer agents, decides
discounts/prices, protects a minimum margin and obeys business policies.

Architecture (all pure standard library, no installs needed):

    Buyer offer --> [Policy Engine]   hard constraints (floor, discount cap, stock)
                --> [Pricing Engine]  dynamic list price, optimal price P*
                --> [AI Decision Eng] Bayesian buyer-budget model + expected utility
                --> [Negotiation Eng] time-dependent concession + reciprocity
                --> Final Decision    ACCEPT / COUNTER / REJECT  (+ audit log)

Usage:
    python negotiagent.py demo     # one transcript
    python negotiagent.py bench    # tournament vs fixed-discount baseline
    python negotiagent.py test     # invariant tests (policy can never be broken)
    python negotiagent.py serve    # JSON API for AI buyer agents (port 8080)
"""
import argparse
import copy
import json
import math
import random
import statistics
import sys
import uuid
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------
@dataclass
class Product:
    sku: str
    name: str
    cost: float
    list_price: float
    inventory: int
    target_inventory: int = 200
    demand_index: float = 1.0      # 1.0 = normal demand, >1 hot, <1 slow
    elasticity: float = 2.5        # price elasticity of demand (>1)


@dataclass
class Policy:
    min_margin: float = 0.15                 # never sell below 15% margin
    max_discount: float = 0.30               # absolute cap vs list price
    base_discount: float = 0.05              # discount available for any order
    volume_tiers: Tuple = ((100, 0.15), (50, 0.10), (10, 0.05))  # extra discount by qty
    max_rounds: int = 8
    approval_threshold: float = 50000.0      # order value needing human sign-off


@dataclass
class Decision:
    action: str                    # accept | counter | reject
    price: float
    qty: int
    message: str
    rationale: dict
    bundle: Optional[dict] = None
    requires_approval: bool = False


# --------------------------------------------------------------------------
# 4. Policy Engine  (hard constraints - the last line of defence)
# --------------------------------------------------------------------------
class PolicyEngine:
    def __init__(self, policy: Policy):
        self.p = policy

    def allowed_discount(self, qty: int) -> float:
        extra = 0.0
        for q, d in self.p.volume_tiers:          # tiers sorted by qty desc
            if qty >= q:
                extra = d
                break
        return min(self.p.max_discount, self.p.base_discount + extra)

    def floor(self, prod: Product, qty: int) -> float:
        """P_min = max( C/(1-m_min), list*(1-allowed_discount(qty)) )"""
        margin_floor = prod.cost / (1.0 - self.p.min_margin)
        discount_floor = prod.list_price * (1.0 - self.allowed_discount(qty))
        return max(margin_floor, discount_floor)

    def validate(self, price: float, prod: Product, qty: int) -> Tuple[bool, List[str]]:
        reasons = []
        if price < prod.cost / (1.0 - self.p.min_margin) - 1e-9:
            reasons.append("below minimum margin")
        if price < prod.list_price * (1 - self.allowed_discount(qty)) - 1e-9:
            reasons.append("discount exceeds policy cap")
        if qty > prod.inventory:
            reasons.append("insufficient inventory")
        return (not reasons, reasons)

    def next_tier(self, qty: int) -> Optional[int]:
        bigger = [q for q, _ in self.p.volume_tiers if q > qty]
        return min(bigger) if bigger else None


# --------------------------------------------------------------------------
# 1. Pricing Engine
# --------------------------------------------------------------------------
class PricingEngine:
    def dynamic_list(self, prod: Product) -> float:
        """List price moves with demand and stock level, limited to [-10%, +15%]."""
        inv_ratio = prod.inventory / max(1, prod.target_inventory)
        mult = 1.0 + 0.15 * (prod.demand_index - 1.0) - 0.10 * (inv_ratio - 1.0)
        return prod.list_price * clamp(mult, 0.90, 1.15)

    def optimal_price(self, prod: Product) -> float:
        """Constant-elasticity profit max:  P* = C * e / (e - 1)."""
        e = prod.elasticity
        return prod.cost * e / (e - 1.0) if e > 1.0 else prod.list_price


# --------------------------------------------------------------------------
# 3. AI Decision Engine - Bayesian model of the buyer's hidden budget
# --------------------------------------------------------------------------
class BuyerModel:
    """Grid posterior over buyer budget B. Updated after every buyer move."""

    def __init__(self, lo: float, hi: float, n: int = 80):
        self.grid = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        self.w = [1.0 / n] * n

    def _norm(self):
        s = sum(self.w) or 1.0
        self.w = [x / s for x in self.w]

    def observe_offer(self, b: float, t: int, T: int):
        """P(offer | B): buyers never bid above budget; bid/B rises over time."""
        mu = 0.65 + 0.30 * min(1.0, t / T)
        sd = 0.15
        new = []
        for B, w in zip(self.grid, self.w):
            if b > 1.02 * B:
                L = 1e-3
            else:
                L = math.exp(-0.5 * ((b / B - mu) / sd) ** 2) + 1e-4
            new.append(w * L ** 0.5)          # tempered to avoid overconfidence
        self.w = new
        self._norm()

    def observe_no_accept(self, p: float):
        """Buyer did not take our price p -> budget slightly less likely >= p."""
        self.w = [w * (0.8 if B >= p else 1.0) for B, w in zip(self.grid, self.w)]
        self._norm()

    def mean(self) -> float:
        return sum(B * w for B, w in zip(self.grid, self.w))

    def p_accept(self, p: float) -> float:
        """Soft survival probability P(B >= p) (sigmoid-smoothed)."""
        s = max(1e-9, 0.03 * self.mean())
        tot = 0.0
        for B, w in zip(self.grid, self.w):
            z = clamp((B - p) / s, -50, 50)
            tot += w / (1.0 + math.exp(-z))
        return tot


# --------------------------------------------------------------------------
# 2. Negotiation Engine
# --------------------------------------------------------------------------
STRATEGIES = {"boulware": 0.35, "linear": 1.0, "conceder": 2.5}


def concession_price(start: float, res: float, t: int, T: int, beta: float) -> float:
    """P(t) = start - (start - res) * (t/T)^(1/beta). beta<1 firm, beta>1 generous."""
    frac = min(1.0, t / T)
    return start - (start - res) * frac ** (1.0 / beta)


class StrategyBandit:
    """Thompson sampling over concession strategies, learns across negotiations."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.ab = {k: [1.0, 1.0] for k in STRATEGIES}

    def pick(self) -> str:
        return max(self.ab, key=lambda k: self.rng.betavariate(*self.ab[k]))

    def update(self, arm: str, reward: float):
        self.ab[arm][0] += reward
        self.ab[arm][1] += 1.0 - reward


# --------------------------------------------------------------------------
# Session + Seller Agent (puts the engines together)
# --------------------------------------------------------------------------
class Session:
    def __init__(self, prod: Product, qty: int, floor: float, ceil: float, strategy: str):
        self.prod, self.qty = prod, qty
        self.floor, self.ceil = floor, ceil
        self.strategy = strategy
        self.t = 0
        self.prev_seller = ceil
        self.prev_buyer: Optional[float] = None
        self.lowballs = 0
        self.model = BuyerModel(0.5 * floor, 1.3 * ceil)
        self.done = False


class SellerAgent:
    RECIPROCITY = 0.5          # lambda in  delta_seller = lambda * delta_buyer
    BLEND = 0.5                # weight of time-curve vs expected-utility price

    def __init__(self, catalog: Dict[str, Product], policy: Optional[Policy] = None,
                 bandit: Optional[StrategyBandit] = None):
        self.catalog = catalog
        self.policy = policy or Policy()
        self.policy_engine = PolicyEngine(self.policy)
        self.pricing = PricingEngine()
        self.bandit = bandit
        self.sessions: Dict[str, Session] = {}
        self.audit: List[dict] = []

    # ---- protocol -------------------------------------------------------
    def open_session(self, sku: str, qty: int, strategy: Optional[str] = None,
                     sid: Optional[str] = None) -> Tuple[str, Decision]:
        prod = self.catalog[sku]
        floor = self.policy_engine.floor(prod, qty)
        ceil = max(self.pricing.dynamic_list(prod), floor)
        if strategy is None:
            strategy = self.bandit.pick() if self.bandit else "linear"
        sid = sid or uuid.uuid4().hex[:8]
        self.sessions[sid] = Session(prod, qty, floor, ceil, strategy)
        d = Decision("counter", round(ceil, 2), qty,
                     f"Welcome! Our price for {qty} x {prod.name} is {ceil:.2f} per unit.",
                     {"phase": "opening", "strategy": strategy})
        self._log(sid, 0, None, d)
        return sid, d

    def respond(self, sid: str, buyer_offer: float) -> Decision:
        s = self.sessions[sid]
        prod, qty, T = s.prod, s.qty, self.policy.max_rounds
        s.t += 1
        t, b, C = s.t, float(buyer_offer), s.prod.cost

        if qty > prod.inventory:
            return self._finish(sid, s, Decision(
                "reject", 0.0, qty, "Sorry, we do not have that quantity in stock.",
                {"reason": "inventory"}), b)

        if s.prev_buyer is not None:
            s.model.observe_no_accept(s.prev_seller)
        s.model.observe_offer(b, t, T)
        delta_b = (b - s.prev_buyer) if s.prev_buyer is not None else 0.0

        # --- negotiation engine: time-dependent curve + reciprocity -------
        beta = STRATEGIES[s.strategy]
        res_curve = s.floor + 0.10 * (s.ceil - s.floor)
        p_time = concession_price(s.ceil, res_curve, t, T, beta)
        if delta_b > 0:                                   # reward buyer concessions
            p_time = min(p_time, s.prev_seller - self.RECIPROCITY * delta_b)

        # --- AI decision engine: maximise expected utility ---------------
        lo = max(s.floor, b)
        hi = max(lo, min(s.prev_seller, s.ceil))
        grid = [lo + (hi - lo) * i / 39 for i in range(40)]
        eu = lambda p: s.model.p_accept(p) * (p - C) * qty
        p_eu = max(grid, key=eu)
        eu_best = eu(p_eu)

        p_counter = clamp(self.BLEND * p_time + (1 - self.BLEND) * p_eu, lo, hi)

        b_hat = s.model.mean()
        nash_ref = clamp((C + b_hat) / 2.0, s.floor, s.ceil)
        why = {"t": t, "round_limit": T, "buyer_offer": round(b, 2), "floor": round(s.floor, 2),
               "p_time": round(p_time, 2), "p_eu": round(p_eu, 2),
               "est_buyer_budget": round(b_hat, 2), "nash_ref_price": round(nash_ref, 2),
               "strategy": s.strategy}

        # --- final decision ----------------------------------------------
        if b < 0.6 * s.floor:
            s.lowballs += 1
        else:
            s.lowballs = 0

        if b >= s.floor and b >= p_counter:
            d = self._accept(b, qty, why, "offer meets our target")
        elif b >= s.floor and (b - C) * qty >= eu_best:
            d = self._accept(b, qty, why, "accepting beats expected value of countering")
        elif t >= T:
            if b >= s.floor:
                d = self._accept(b, qty, why, "final round, offer within policy")
            else:
                d = Decision("reject", 0.0, qty,
                             "Unfortunately we cannot go that low. No deal this time.",
                             {**why, "reason": "below floor at deadline"})
        elif s.lowballs >= 3:
            d = Decision("reject", 0.0, qty,
                         "Your offers are far below our cost structure, ending negotiation.",
                         {**why, "reason": "repeated lowball"})
        else:
            d = self._counter(s, p_counter, qty, why, b)
        return self._finish(sid, s, d, b)

    # ---- helpers ---------------------------------------------------------
    def _accept(self, price, qty, why, reason):
        return Decision("accept", round(price, 2), qty,
                        f"Deal! {qty} units at {price:.2f} per unit.", {**why, "reason": reason})

    def _counter(self, s: Session, price: float, qty: int, why: dict, b: float) -> Decision:
        price = round(price, 2)
        msg = f"We can offer {price:.2f} per unit for {qty} units."
        bundle = None
        if b < s.floor:                                   # try a volume bundle
            q2 = self.policy_engine.next_tier(qty)
            if q2 and q2 <= s.prod.inventory:
                p2 = round(max(self.policy_engine.floor(s.prod, q2) * 1.01, 0.01), 2)
                if p2 < price:
                    bundle = {"qty": q2, "price": p2}
                    msg += f" Or {q2} units at {p2:.2f} each."
        return Decision("counter", price, qty, msg, why, bundle)

    def _finish(self, sid: str, s: Session, d: Decision, b: float) -> Decision:
        # Policy engine has the final word: it can only make a deal safer.
        if d.action in ("accept", "counter"):
            ok, reasons = self.policy_engine.validate(d.price, s.prod, d.qty)
            if not ok:
                d.rationale["policy_override"] = reasons
                if d.action == "accept":
                    d = Decision("counter", round(s.floor, 2), d.qty,
                                 f"We can do {s.floor:.2f} per unit.", d.rationale)
                else:
                    d.price = round(s.floor, 2)
            d.price = max(d.price, round(s.floor, 2))
            if d.action == "counter":                      # never raise our own price
                d.price = min(d.price, round(s.prev_seller, 2))
                s.prev_seller = d.price
            d.requires_approval = d.price * d.qty > self.policy.approval_threshold
        s.prev_buyer = b
        if d.action in ("accept", "reject"):
            s.done = True
            self._learn(s, d)
        self._log(sid, s.t, b, d)
        return d

    def _learn(self, s: Session, d: Decision):
        if self.bandit:
            if d.action == "accept":
                reward = clamp((d.price - s.prod.cost) / max(1e-9, s.prod.list_price - s.prod.cost), 0, 1)
            else:
                reward = 0.0
            self.bandit.update(s.strategy, reward)
        if d.action == "accept":
            s.prod.inventory -= d.qty

    def _log(self, sid, t, b, d: Decision):
        self.audit.append({"session": sid, "round": t, "buyer_offer": b, **asdict(d)})


# --------------------------------------------------------------------------
# Baseline seller (what a naive agent does) for comparison
# --------------------------------------------------------------------------
class FixedDiscountSeller:
    """Concedes 2% of list per round up to 10%. Ignores margin, volume, buyer."""

    def __init__(self, catalog: Dict[str, Product], policy: Optional[Policy] = None):
        self.catalog = catalog
        self.sessions: Dict[str, dict] = {}

    def open_session(self, sku, qty, strategy=None, sid=None):
        sid = sid or uuid.uuid4().hex[:8]
        self.sessions[sid] = {"p": self.catalog[sku], "q": qty, "t": 0}
        p = self.catalog[sku].list_price
        return sid, Decision("counter", p, qty, "opening", {})

    def respond(self, sid, b):
        s = self.sessions[sid]
        s["t"] += 1
        lp = s["p"].list_price
        cur = lp * (1 - min(0.10, 0.02 * s["t"]))
        if b >= cur or (s["t"] >= 8 and b >= lp * 0.90):
            return Decision("accept", b, s["q"], "ok", {})
        if s["t"] >= 8:
            return Decision("reject", 0.0, s["q"], "no", {})
        return Decision("counter", round(max(cur, b), 2), s["q"], "counter", {})


# --------------------------------------------------------------------------
# Simulated AI buyer agent
# --------------------------------------------------------------------------
class BuyerAgent:
    def __init__(self, budget: float, style: str, T: int, rng: random.Random):
        self.budget, self.T = budget, T
        self.beta = STRATEGIES[style]
        self.start = budget * rng.uniform(0.50, 0.75)

    def offer(self, t: int) -> float:
        frac = min(1.0, t / self.T)
        return self.start + (self.budget - self.start) * frac ** (1.0 / self.beta)

    def accepts(self, price: float, t: int) -> bool:
        return price <= self.budget and price <= self.offer(min(self.T, t + 1)) * 1.001


def run_episode(seller, prod: Product, qty: int, buyer: BuyerAgent, T: int = 8) -> dict:
    sid, opening = seller.open_session(prod.sku, qty)
    trace, last_price, deal = [("S", 0, opening.price, "counter")], opening.price, None
    for t in range(1, T + 1):
        b = buyer.offer(t)
        if last_price <= b * 1.001 and last_price <= buyer.budget:
            deal = last_price
            seller_done = seller.respond(sid, last_price)       # lets seller book the sale
            trace.append(("B", t, last_price, "accept"))
            break
        d = seller.respond(sid, b)
        trace.append(("B", t, b, "offer"))
        trace.append(("S", t, d.price, d.action))
        if d.action == "accept":
            deal = d.price
            break
        if d.action == "reject":
            break
        last_price = d.price
        if buyer.accepts(d.price, t):
            deal = d.price
            trace.append(("B", t, d.price, "accept"))
            break
    return {"deal": deal, "trace": trace}


# --------------------------------------------------------------------------
# Catalog / helpers
# --------------------------------------------------------------------------
def default_catalog() -> Dict[str, Product]:
    return {
        "LAP-01": Product("LAP-01", "Laptop Pro 14", 600.0, 900.0, 500, 300, 1.05, 2.8),
        "PHN-02": Product("PHN-02", "Smartphone X", 250.0, 400.0, 500, 300, 1.0, 2.5),
        "HDP-03": Product("HDP-03", "Wireless Headphones", 40.0, 90.0, 500, 300, 0.95, 2.2),
    }


def demo():
    rng = random.Random(7)
    cat = default_catalog()
    agent = SellerAgent(cat, Policy())
    prod, qty, T = cat["PHN-02"], 50, 8
    buyer = BuyerAgent(budget=370.0, style="linear", T=T, rng=rng)
    print(f"Product: {prod.name} | cost {prod.cost} | list {prod.list_price} | qty {qty}")
    print(f"Policy floor for qty {qty}: {agent.policy_engine.floor(prod, qty):.2f}\n")
    sid, d = agent.open_session(prod.sku, qty, strategy="linear")
    print(f"SELLER : {d.message}")
    for t in range(1, T + 1):
        b = buyer.offer(t)
        print(f"BUYER  : offers {b:.2f}")
        d = agent.respond(sid, b)
        print(f"SELLER : [{d.action.upper()}] {d.message}")
        print(f"         why: est_budget={d.rationale.get('est_buyer_budget')} "
              f"p_time={d.rationale.get('p_time')} p_eu={d.rationale.get('p_eu')} "
              f"nash_ref={d.rationale.get('nash_ref_price')}")
        if d.action in ("accept", "reject"):
            break
        if buyer.accepts(d.price, t):
            print(f"BUYER  : accepts {d.price:.2f}")
            break
    json.dump(agent.audit, open("audit_log.json", "w"), indent=2)
    print("\nAudit log saved to audit_log.json")


def bench(n: int = 2000, seed: int = 1):
    rng = random.Random(seed)
    policy = Policy()
    pe = PolicyEngine(policy)
    T = policy.max_rounds
    results = {"NegotiAgent": [], "Baseline": []}
    bandit = StrategyBandit(random.Random(seed + 1))
    for i in range(n):
        cat = default_catalog()
        sku = rng.choice(list(cat))
        prod = cat[sku]
        qty = rng.choice([5, 10, 25, 50, 120])
        budget = prod.list_price * rng.uniform(0.60, 1.10)
        style = rng.choice(list(STRATEGIES))
        sellers = {"NegotiAgent": SellerAgent(cat, policy, bandit),
                   "Baseline": FixedDiscountSeller(copy.deepcopy(cat))}
        for name, seller in sellers.items():
            r2 = random.Random(seed * 100000 + i)
            buyer = BuyerAgent(budget, style, T, r2)
            p = seller.catalog[sku]
            ep = run_episode(seller, p, qty, buyer, T)
            floor = pe.floor(default_catalog()[sku], qty)
            ceil = default_catalog()[sku].list_price
            oracle = (min(budget, ceil) - prod.cost) * qty if budget >= floor else 0.0
            deal = ep["deal"]
            margin_floor = prod.cost / (1 - policy.min_margin)
            results[name].append({
                "deal": deal is not None, "price": deal, "qty": qty, "cost": prod.cost,
                "list": prod.list_price, "oracle": oracle,
                "violation": deal is not None and (deal < margin_floor - 1e-6 or deal < floor - 1e-6)})
    print(f"{'metric':32s}{'NegotiAgent':>14s}{'Baseline':>14s}")
    rows = {}
    for name, rs in results.items():
        deals = [r for r in rs if r["deal"]]
        profit = sum((r["price"] - r["cost"]) * r["qty"] for r in deals)
        oracle = sum(r["oracle"] for r in rs) or 1.0
        rows[name] = {
            "Deal rate": f"{100 * len(deals) / len(rs):.1f}%",
            "Avg price / list": f"{100 * statistics.mean(r['price'] / r['list'] for r in deals):.1f}%",
            "Avg margin on deals": f"{100 * statistics.mean((r['price'] - r['cost']) / r['price'] for r in deals):.1f}%",
            "Total profit": f"{profit:,.0f}",
            "Profit vs oracle": f"{100 * profit / oracle:.1f}%",
            "Policy violations": str(sum(r["violation"] for r in rs)),
        }
    for k in rows["NegotiAgent"]:
        print(f"{k:32s}{rows['NegotiAgent'][k]:>14s}{rows['Baseline'][k]:>14s}")
    print("\nBandit strategy beliefs (alpha, beta):",
          {k: (round(a, 1), round(b, 1)) for k, (a, b) in bandit.ab.items()})


def run_tests(n: int = 3000):
    rng = random.Random(42)
    policy = Policy()
    pe = PolicyEngine(policy)
    T = policy.max_rounds
    bad = 0
    for i in range(n):
        cat = default_catalog()
        sku = rng.choice(list(cat))
        prod = cat[sku]
        qty = rng.choice([1, 5, 10, 25, 50, 120])
        agent = SellerAgent(cat, policy)
        floor = pe.floor(default_catalog()[sku], qty)
        sid, op = agent.open_session(sku, qty, strategy=rng.choice(list(STRATEGIES)))
        last = op.price
        for t in range(1, T + 1):
            b = max(0.01, rng.uniform(0.1, 1.3) * prod.list_price)   # arbitrary / hostile offers
            d = agent.respond(sid, b)
            if d.action in ("accept", "counter"):
                assert d.price >= floor - 1e-6, f"price {d.price} below floor {floor}"
                assert d.price >= prod.cost / (1 - policy.min_margin) - 1e-6, "margin broken"
            if d.action == "counter":
                assert d.price <= last + 1e-6, "seller raised its price"
                last = d.price
            if d.action == "accept":
                assert d.price >= min(b, d.price) - 1e-9
            if d.action != "counter":
                break
    print(f"OK: {n} hostile negotiations, 0 policy violations, prices monotone, margin floor held.")


def serve(port: int = 8080):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    agent = SellerAgent(default_catalog(), Policy())

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                if self.path == "/start":          # {"sku":"PHN-02","qty":50}
                    sid, d = agent.open_session(body["sku"], int(body["qty"]))
                    out = {"session": sid, **asdict(d)}
                elif self.path == "/offer":        # {"session":"..","price":330.0}
                    out = asdict(agent.respond(body["session"], float(body["price"])))
                else:
                    self.send_error(404)
                    return
                code = 200
            except Exception as e:
                out, code = {"error": str(e)}, 400
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

    print(f"NegotiAgent seller API on :{port}  (POST /start, POST /offer)")
    HTTPServer(("0.0.0.0", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["demo", "bench", "test", "serve"])
    a = ap.parse_args()
    {"demo": demo, "bench": bench, "test": run_tests, "serve": serve}[a.cmd]()
