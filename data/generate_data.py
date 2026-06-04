"""
Synthetic data generator for a mobile bank.

Generates ~25k users over 9 months (Oct 2024 - Jun 2025) into SQLite.
Realistic patterns: lognormal amounts, payday spikes, partial churn,
multiple revenue streams, refunds, credit products.

Tables:
    users              profile + acquisition channel + balance
    sessions           app sessions
    transactions       financial events (card, p2p, top_up, atm, transfer, refund, credit_payment)
    ab_assignments     experiment assignments
    ab_metrics         per-user experiment metrics

Run:  python data/generate_data.py
"""

from __future__ import annotations
import os, sqlite3
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_USERS = 25_000
START = datetime(2024, 10, 1)
END = datetime(2025, 6, 30)
DB_PATH = os.path.join(os.path.dirname(__file__), "bank.db")

CHANNELS = ["organic", "paid_search", "social_ads", "referral", "partner_bank"]
CHANNEL_W = [0.32, 0.22, 0.18, 0.18, 0.10]

CITIES = [
    "Moscow", "Saint-Petersburg", "Novosibirsk", "Yekaterinburg", "Kazan",
    "Nizhny-Novgorod", "Samara", "Rostov", "Ufa", "Krasnoyarsk",
    "Voronezh", "Perm", "Volgograd", "Krasnodar", "Tyumen",
]
CITY_W = np.array([3.0,1.8,0.9,0.8,0.8,0.7,0.7,0.7,0.6,0.6,0.6,0.5,0.5,0.6,0.5])
CITY_W = CITY_W / CITY_W.sum()

INCOME_SEG = ["low", "mid", "high"]
INCOME_W = [0.40, 0.45, 0.15]

PLATFORMS = ["ios", "android"]
PLATFORM_W = [0.42, 0.58]

# MCC: (mean RUB, lognormal sigma, share among card payments)
MCC = {
    "groceries":     (650,  0.6, 0.28),
    "transport":     (180,  0.7, 0.12),
    "restaurants":   (1200, 0.7, 0.13),
    "online_retail": (2500, 0.9, 0.15),
    "entertainment": (900,  0.8, 0.05),
    "utilities":     (3200, 0.5, 0.06),
    "travel":        (8000, 1.0, 0.04),
    "health":        (2200, 0.8, 0.05),
    "telecom":       (550,  0.4, 0.07),
    "other":         (1100, 1.0, 0.05),
}
MCC_NAMES = list(MCC.keys())
MCC_SHARE = np.array([v[2] for v in MCC.values()])
MCC_SHARE = MCC_SHARE / MCC_SHARE.sum()

# ── Helpers ────────────────────────────────────────────────────────────────

def lognormal(mean, sigma, cap):
    return round(min(float(RNG.lognormal(np.log(mean), sigma)), cap), 2)

def sample_dt(reg, end):
    span = (end - reg).days
    if span <= 0:
        return reg
    day_off = int(RNG.triangular(0, span * 0.4, span))
    ts = reg + timedelta(days=day_off)
    if RNG.random() < 0.18:
        target = 1 if RNG.random() < 0.5 else 15
        candidate = ts.replace(day=min(target, 28))
        if candidate >= reg and candidate <= end:
            ts = candidate
    hour = int(RNG.choice([10,11,12,13,14,18,19,20,21,22],
                          p=[.05,.07,.10,.13,.10,.10,.13,.13,.12,.07]))
    return ts.replace(hour=hour, minute=int(RNG.integers(0,60)),
                      second=int(RNG.integers(0,60)))

# ── 1. Users ──────────────────────────────────────────────────────────────

def gen_users():
    print("Generating users…")
    rows = []
    for uid in range(1, N_USERS+1):
        reg_day = int(RNG.beta(2.4, 1.4) * (END - START).days)
        reg_dt = START + timedelta(days=reg_day)
        age = int(np.clip(RNG.normal(33, 10), 18, 75))
        band = "<25" if age<25 else "25-34" if age<35 else "35-44" if age<45 else "45-54" if age<55 else "55+"
        income = RNG.choice(INCOME_SEG, p=INCOME_W)
        platform = RNG.choice(PLATFORMS, p=PLATFORM_W)

        # Initial balance — depends on income
        if income == "high":
            balance = round(float(RNG.lognormal(np.log(45000), 0.8)), 2)
        elif income == "mid":
            balance = round(float(RNG.lognormal(np.log(18000), 0.9)), 2)
        else:
            balance = round(float(RNG.lognormal(np.log(5000), 1.0)), 2)

        # Credit limit — only some users, depends on income
        has_credit = RNG.random() < {"low": 0.15, "mid": 0.35, "high": 0.55}[income]
        credit_limit = round(float(RNG.lognormal(np.log({"low":15000,"mid":40000,"high":120000}[income]), 0.6)), 0) if has_credit else 0

        # Subscription status — realistic conversion rates
        # Overall ~4-5% have paid subscription, higher in high-income
        sub_prob = {"low": 0.02, "mid": 0.05, "high": 0.12}[income]
        has_subscription = int(RNG.random() < sub_prob)

        rows.append((uid, reg_dt.strftime("%Y-%m-%d"),
                     RNG.choice(CHANNELS, p=CHANNEL_W),
                     RNG.choice(CITIES, p=CITY_W),
                     age, band,
                     RNG.choice(["M","F"], p=[0.52,0.48]),
                     income, platform,
                     round(balance, 2), round(credit_limit, 2), has_subscription))
    return rows

# ── 2. Sessions ────────────────────────────────────────────────────────────

def gen_sessions(users_raw):
    print("Generating sessions…")
    # Activity rate from income + subscription — no user_type leakage
    rows = []
    for (uid, reg_str, ch, city, age, band, gender, income, platform, bal, credit, sub) in users_raw:
        reg = datetime.strptime(reg_str, "%Y-%m-%d")
        # Base monthly session rate: income + subscription driven
        base_rate = {"low": 3.0, "mid": 8.0, "high": 18.0}[income]
        if sub:
            base_rate *= 1.5
        # Some users never log in — ~12% of low, ~3% of mid, ~1% of high
        never_prob = {"low": 0.12, "mid": 0.03, "high": 0.01}[income]
        if RNG.random() < never_prob:
            continue

        months_active = max(1, (END - reg).days / 30)
        # Churn: some users stop being active over time
        # Monthly churn probability depends on income
        churn_monthly = {"low": 0.08, "mid": 0.03, "high": 0.01}[income]
        active_months = 0
        max_months = int(months_active)
        for m in range(max_months):
            if RNG.random() > churn_monthly ** 0.5:  # not churned yet
                active_months += 1
            else:
                break
        active_months = max(active_months, 1)

        n_sessions = int(RNG.poisson(base_rate * active_months))
        for _ in range(n_sessions):
            ts = sample_dt(reg, END)
            # Session duration: shorter for quick check, longer for active use
            duration = int(np.clip(RNG.lognormal(np.log(120), 0.9), 5, 3600))
            rows.append((uid, ts.strftime("%Y-%m-%d %H:%M:%S"), duration))
    return rows

# ── 3. Transactions ──────────────────────────────────────────────────────

def gen_transactions(users_raw):
    print("Generating transactions…")
    income_mult = {"low": 0.7, "mid": 1.0, "high": 1.6}
    rows = []
    txn_id = 0
    for (uid, reg_str, ch, city, age, band, gender, income, platform, bal, credit, sub) in users_raw:
        reg = datetime.strptime(reg_str, "%Y-%m-%d")
        months_active = max(1, (END - reg).days / 30)

        # Base txn rate from income + subscription
        base_rate = {"low": 4.0, "mid": 10.0, "high": 22.0}[income]
        if sub:
            base_rate *= 1.3

        # Churn — same logic as sessions
        never_prob = {"low": 0.12, "mid": 0.03, "high": 0.01}[income]
        if RNG.random() < never_prob:
            continue
        churn_monthly = {"low": 0.08, "mid": 0.03, "high": 0.01}[income]
        active_months = 0
        max_months = int(months_active)
        for m in range(max_months):
            if RNG.random() > churn_monthly ** 0.5:
                active_months += 1
            else:
                break
        active_months = max(active_months, 1)

        n_txns = int(RNG.poisson(base_rate * income_mult[income] * active_months))
        for _ in range(n_txns):
            ts = sample_dt(reg, END)
            # Transaction type distribution
            if sub:
                ttype = RNG.choice(
                    ["card_payment","p2p_out","p2p_in","top_up","transfer_out","atm_withdraw","credit_payment","refund"],
                    p=[0.50, 0.15, 0.08, 0.08, 0.04, 0.04, 0.07, 0.04])
            else:
                ttype = RNG.choice(
                    ["card_payment","p2p_out","p2p_in","top_up","transfer_out","atm_withdraw","credit_payment","refund"],
                    p=[0.55, 0.17, 0.09, 0.07, 0.04, 0.04, 0.02, 0.02])

            if ttype == "card_payment":
                mcc = RNG.choice(MCC_NAMES, p=MCC_SHARE)
                mean_amt, sigma, _ = MCC[mcc]
                amt = lognormal(mean_amt * income_mult[income], sigma, 80_000)
                channel = "card"
                fee = 0.0
                status = "success"
            elif ttype in ("p2p_out", "p2p_in"):
                amt = lognormal(1500 * income_mult[income], 0.9, 200_000)
                channel = "mobile"
                # P2P fee: free up to 5k, then 0.5%
                fee = round(amt * 0.005, 2) if amt > 5000 and ttype == "p2p_out" else 0.0
                status = "success"
            elif ttype == "top_up":
                amt = lognormal(8000 * income_mult[income], 0.7, 500_000)
                channel = "mobile"
                fee = 0.0
                status = "success"
            elif ttype == "transfer_out":
                amt = lognormal(15000 * income_mult[income], 0.9, 500_000)
                channel = "mobile"
                # Transfer fee: 0.5% (min 50₽, max 1500₽)
                fee = min(max(round(amt * 0.005, 2), 50), 1500)
                status = "success"
            elif ttype == "atm_withdraw":
                amt = lognormal(5000, 0.6, 100_000)
                channel = "atm"
                # ATM fee: free for first 3 per month, then 100₽ per withdrawal
                # (simplified — just a flat probability of being charged)
                fee = 100.0 if RNG.random() < 0.3 else 0.0
                status = "success"
            elif ttype == "credit_payment":
                amt = lognormal(3000 * income_mult[income], 0.7, 50_000)
                channel = "mobile"
                fee = 0.0
                status = "success"
            elif ttype == "refund":
                # Refund — negative amount, tied to a previous card payment
                amt = -lognormal(2000 * income_mult[income], 0.8, 50_000)
                channel = "card"
                fee = 0.0
                status = "success"
            else:
                continue

            # Failure rate: varies by type
            if ttype == "refund":
                fail_p = 0.0
            elif ttype == "top_up":
                fail_p = 0.04
            elif ttype == "card_payment":
                fail_p = 0.02
            else:
                fail_p = 0.025

            if RNG.random() < fail_p:
                status = "failed"
                fee = 0.0

            mcc_val = mcc if ttype == "card_payment" else None
            txn_id += 1
            rows.append((txn_id, uid, ts.strftime("%Y-%m-%d %H:%M:%S"),
                         ttype, round(amt, 2), mcc_val, channel, status, fee))
    return rows

# ── 4. A/B Experiments ────────────────────────────────────────────────────

def gen_experiments(users_raw, txns_df):
    print("Generating experiments…")
    user_map = {}
    for (uid, reg_str, ch, city, age, band, gender, income, platform, bal, credit, sub) in users_raw:
        user_map[uid] = {"reg": reg_str, "income": income, "platform": platform}

    assignments = []
    metrics = []

    # ─── Exp 1: new_p2p_flow ─────────────────────────────────────────
    # H1 from EDA: simplify P2P flow → more P2P activity
    # Realistic outcome: count goes up, avg size goes down, TPV ~flat
    exp1_start = datetime(2025, 2, 15)
    exp1_users = [(uid, u) for uid, u in user_map.items()
                  if datetime.strptime(u["reg"],"%Y-%m-%d") < exp1_start]
    RNG.shuffle(exp1_users)
    exp1_users = exp1_users[:8000]

    for uid, u in exp1_users:
        group = "treatment" if RNG.random() < 0.5 else "control"
        assignments.append(("new_p2p_flow", uid, group, exp1_start.strftime("%Y-%m-%d")))

        income = u["income"]
        # Base P2P activity — depends on income
        base_p2p_prob = {"low": 0.25, "mid": 0.45, "high": 0.60}[income]
        has_p2p = RNG.random() < base_p2p_prob

        if not has_p2p:
            tpv, n_p2p = 0.0, 0
        else:
            n_p2p = int(RNG.poisson({"low":2,"mid":3,"high":4}[income]))
            avg_size = {"low": 1200, "mid": 2800, "high": 5500}[income]
            tpv = 0.0
            for _ in range(n_p2p):
                tpv += lognormal(avg_size, 0.9, 200_000)

        # Treatment: more transactions, smaller each
        if group == "treatment" and n_p2p > 0:
            n_p2p += int(RNG.poisson(0.5))  # +0.5 on average
            # Each transaction is smaller: shrink avg by ~25%
            tpv = tpv * RNG.normal(0.75, 0.08)
        elif group == "treatment" and has_p2p:
            # Some zero-users start doing P2P
            n_p2p = int(RNG.poisson(1.5))
            avg_size = {"low":800,"mid":1500,"high":3000}[income]
            tpv = sum(lognormal(avg_size*0.7, 0.9, 200_000) for _ in range(n_p2p))

        metrics.append(("new_p2p_flow", uid, group, round(tpv,2), n_p2p, None, None))

    # ─── Exp 2: fee_increase_atm ─────────────────────────────────────
    # H2 from EDA: ATM users with low balances are most churn-prone
    # Business wants to raise fee → test retention impact
    exp2_start = datetime(2025, 4, 1)
    exp2_users = [(uid, u) for uid, u in user_map.items()
                  if datetime.strptime(u["reg"],"%Y-%m-%d") < exp2_start]
    RNG.shuffle(exp2_users)
    exp2_users = exp2_users[:6000]

    for uid, u in exp2_users:
        group = "treatment" if RNG.random() < 0.5 else "control"
        assignments.append(("fee_increase_atm", uid, group, exp2_start.strftime("%Y-%m-%d")))

        income = u["income"]
        # 7-day retention depends on income
        base_ret = {"low": 0.42, "mid": 0.60, "high": 0.78}[income]
        if group == "treatment":
            # Low-income more sensitive to fee increase
            drop = {"low": 0.07, "mid": 0.04, "high": 0.02}[income]
            base_ret = max(0.05, base_ret - drop)
        retained = int(RNG.random() < base_ret)
        metrics.append(("fee_increase_atm", uid, group, None, None, retained, None))

    # ─── Exp 3: subscription_promo (Simpson's paradox) ──────────────
    # H3 from EDA: low-income untapped for subscription
    # Bug: routing skewed treatment toward low-income
    exp3_start = datetime(2025, 5, 10)
    exp3_users = [(uid, u) for uid, u in user_map.items()
                  if datetime.strptime(u["reg"],"%Y-%m-%d") < exp3_start]
    RNG.shuffle(exp3_users)
    exp3_users = exp3_users[:9000]

    treat_p = {"low": 0.62, "mid": 0.50, "high": 0.34}
    base_sub = {"low": 0.025, "mid": 0.06, "high": 0.12}
    lift = 0.012  # +1.2pp absolute within each segment

    for uid, u in exp3_users:
        income = u["income"]
        group = "treatment" if RNG.random() < treat_p[income] else "control"
        assignments.append(("subscription_promo", uid, group, exp3_start.strftime("%Y-%m-%d")))

        p = base_sub[income] + (lift if group == "treatment" else 0)
        subscribed = int(RNG.random() < p)
        metrics.append(("subscription_promo", uid, group, None, None, None, subscribed))

    a_df = pd.DataFrame(assignments, columns=["experiment","user_id","variant","assigned_at"])
    m_df = pd.DataFrame(metrics, columns=["experiment","user_id","variant",
                                           "p2p_tpv","p2p_count","retained_7d","subscribed"])
    return a_df, m_df

# ── 5. Write SQLite ───────────────────────────────────────────────────────

def write_db(users_raw, sessions, txns, assigns, metrics):
    print(f"Writing {DB_PATH}…")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.executescript("""
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            registration_date TEXT NOT NULL,
            channel TEXT NOT NULL,
            city TEXT NOT NULL,
            age INTEGER NOT NULL,
            age_band TEXT NOT NULL,
            gender TEXT NOT NULL,
            income_segment TEXT NOT NULL,
            platform TEXT NOT NULL,
            balance REAL NOT NULL,
            credit_limit REAL NOT NULL,
            has_subscription INTEGER NOT NULL
        );
        CREATE TABLE sessions (
            user_id INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            duration_s INTEGER NOT NULL
        );
        CREATE TABLE transactions (
            txn_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            ts TEXT NOT NULL,
            txn_type TEXT NOT NULL,
            amount REAL NOT NULL,
            mcc_category TEXT,
            channel TEXT NOT NULL,
            status TEXT NOT NULL,
            fee REAL NOT NULL
        );
        CREATE TABLE ab_assignments (
            experiment TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            variant TEXT NOT NULL,
            assigned_at TEXT NOT NULL,
            PRIMARY KEY (experiment, user_id)
        );
        CREATE TABLE ab_metrics (
            experiment TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            variant TEXT NOT NULL,
            p2p_tpv REAL,
            p2p_count INTEGER,
            retained_7d INTEGER,
            subscribed INTEGER
        );
        CREATE INDEX idx_txn_user ON transactions(user_id);
        CREATE INDEX idx_txn_ts ON transactions(ts);
        CREATE INDEX idx_sess_user ON sessions(user_id);
    """)

    cur.executemany("INSERT INTO users VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", users_raw)
    sessions.to_sql("sessions", con, if_exists="append", index=False)
    txns.to_sql("transactions", con, if_exists="append", index=False)
    assigns.to_sql("ab_assignments", con, if_exists="append", index=False)
    metrics.to_sql("ab_metrics", con, if_exists="append", index=False)

    con.commit(); con.close()
    print(f"  → {DB_PATH} ({os.path.getsize(DB_PATH)/1024/1024:.0f} MB)")

# ── Main ──────────────────────────────────────────────────────────────────

def main():
    users_raw = gen_users()
    sessions = pd.DataFrame(gen_sessions(users_raw),
                            columns=["user_id","started_at","duration_s"])
    txns = pd.DataFrame(gen_transactions(users_raw),
                        columns=["txn_id","user_id","ts","txn_type","amount",
                                 "mcc_category","channel","status","fee"])
    assigns, metrics = gen_experiments(users_raw, txns)

    print(f"\n  users:        {len(users_raw):>10,}")
    print(f"  sessions:     {len(sessions):>10,}")
    print(f"  transactions: {len(txns):>10,}")
    print(f"  ab_assign:    {len(assigns):>10,}")
    print(f"  ab_metrics:   {len(metrics):>10,}")

    write_db(users_raw, sessions, txns, assigns, metrics)
    print("Done.")

if __name__ == "__main__":
    main()
