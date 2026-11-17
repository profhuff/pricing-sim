import streamlit as st
import pandas as pd
import numpy as np
import random
import time
import os
import threading
import uuid

# ============================================================
# CONFIGURATION
# ============================================================

# Game structure
ROUNDS = 10

# Cost & demand scale
UNIT_COST = 20.0
FIXED_COST = 3600.0
BASE_DEMAND = 10_000

# Price bounds & defaults
MIN_PRICE = UNIT_COST
MAX_PRICE = 120.0
START_PRICE_SUGGESTED = 0.0  # conceptual starting suggestion (not used directly now)

# Category elasticity
P_REF = 60.0
BETA_SERVICE = 0.0
BETA_PRODUCT = 1.0
DEMAND_MIN_FACTOR = 0.3
DEMAND_MAX_FACTOR = 1.2

# Competitor behavior
UNDERCUT_RATE = 0.05         # Bot A undercuts last player price by 5%
PRICE_NOISE_RANGE = 0.015
BOT_B_FIXED_PRICE = 68.0     # Bot B anchor price

# Hidden pause behavior
ROUND_TARGET_MIN = 20.0
ROUND_TARGET_MAX = 40.0
ROUND_AUTO_MAX = 40.0

# Instructor panel code (not real security, just hidden)
INSTRUCTOR_CODE = "haas206"  # change if you like

# Testing only: PRICING_SIM_FAST=1 skips the "waiting for the other firms" pause.
FAST = os.environ.get("PRICING_SIM_FAST") == "1"


# ============================================================
# CLASS STORE (shared by every player while the app is running)
# ============================================================

@st.cache_resource
def class_store():
    # One copy for the whole running app, so the instructor dashboard can see
    # every player's rounds. It empties when the app restarts or goes to sleep.
    return {"lock": threading.Lock(), "players": {}, "since": time.time()}


def store_register(pid, name, market):
    s = class_store()
    with s["lock"]:
        if pid in s["players"]:
            return s["players"][pid]["name"]
        taken = {p["name"] for p in s["players"].values()}
        shown, k = name, 2
        while shown in taken:
            shown = f"{name} ({k})"
            k += 1
        s["players"][pid] = {"name": shown, "market": market, "joined": time.time(),
                             "rounds": [], "done": False}
        return shown


def store_round(pid, name, market, entry):
    s = class_store()
    with s["lock"]:
        p = s["players"].get(pid)
        if p is None:  # the instructor cleared results mid-game: start a new record
            p = s["players"][pid] = {"name": name, "market": market, "joined": time.time(),
                                     "rounds": [], "done": False}
        p["rounds"].append(dict(entry))


def store_done(pid):
    s = class_store()
    with s["lock"]:
        if pid in s["players"]:
            s["players"][pid]["done"] = True


def store_snapshot():
    s = class_store()
    with s["lock"]:
        players = {pid: {**p, "rounds": list(p["rounds"])} for pid, p in s["players"].items()}
        return players, s["since"]


def store_clear():
    s = class_store()
    with s["lock"]:
        s["players"].clear()
        s["since"] = time.time()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def wide_table(data, **kw):
    try:
        st.dataframe(data, width="stretch", **kw)
    except Exception:
        st.dataframe(data, use_container_width=True, **kw)


def softmax_shares(prices, alpha):
    prices = np.array(prices, dtype=float)
    attrs = np.exp(-alpha * prices)
    return attrs / attrs.sum()


def compute_total_demand(p_avg, beta):
    if beta <= 0:
        return BASE_DEMAND

    rel = (p_avg - P_REF) / P_REF
    M = BASE_DEMAND * np.exp(-beta * rel)
    return float(np.clip(M,
                         DEMAND_MIN_FACTOR * BASE_DEMAND,
                         DEMAND_MAX_FACTOR * BASE_DEMAND))


def bot_prices(last_player_price):
    # Firm 1 (undercutter)
    base_A = max(last_player_price, UNIT_COST + 0.5)
    noise_A = 1 + np.random.uniform(-PRICE_NOISE_RANGE, PRICE_NOISE_RANGE)
    p_A = base_A * (1 - UNDERCUT_RATE) * noise_A

    # Firm 2 (fixed competitor)
    noise_B = 1 + np.random.uniform(-PRICE_NOISE_RANGE, PRICE_NOISE_RANGE)
    p_B = BOT_B_FIXED_PRICE * noise_B

    return (
        float(np.clip(p_A, MIN_PRICE, MAX_PRICE)),
        float(np.clip(p_B, MIN_PRICE, MAX_PRICE)),
    )


def simulate_round(player_price, last_player_price, beta, alpha):
    pA, pB = bot_prices(last_player_price)
    p_avg = (player_price + pA + pB) / 3
    total_demand = compute_total_demand(p_avg, beta)

    shares = softmax_shares([player_price, pA, pB], alpha)
    demands = shares * total_demand

    profits = [(p - UNIT_COST) * q - FIXED_COST
               for p, q in zip([player_price, pA, pB], demands)]

    return {
        "player_price": float(player_price),
        "bot_a_price": float(pA),
        "bot_b_price": float(pB),
        "player_share": float(shares[0]),
        "bot_a_share": float(shares[1]),
        "bot_b_share": float(shares[2]),
        "player_demand": float(demands[0]),
        "bot_a_demand": float(demands[1]),
        "bot_b_demand": float(demands[2]),
        "player_profit": float(profits[0]),
        "bot_a_profit": float(profits[1]),
        "bot_b_profit": float(profits[2]),
        "total_demand": float(total_demand),
        "avg_price": float(p_avg),
    }


# ============================================================
# SESSION INITIALIZATION
# ============================================================

def hold_benchmark(beta, alpha, hold=P_REF):
    # Total profit from holding one price every round against the same bots,
    # using their expected prices (no noise).
    last, total = 50.0, 0.0
    for _ in range(ROUNDS):
        pA = float(np.clip(max(last, UNIT_COST + 0.5) * (1 - UNDERCUT_RATE), MIN_PRICE, MAX_PRICE))
        pB = BOT_B_FIXED_PRICE
        demand = compute_total_demand((hold + pA + pB) / 3, beta)
        share = softmax_shares([hold, pA, pB], alpha)[0]
        total += (hold - UNIT_COST) * share * demand - FIXED_COST
        last = hold
    return total


def init_session_state():
    st.session_state.round = 1
    st.session_state.history = []
    st.session_state.game_over = False

    # Assign market type + alpha
    market_type = random.choice(["service", "product"])
    st.session_state.market_type = market_type

    if market_type == "service":
        st.session_state.beta = BETA_SERVICE
        st.session_state.alpha = 0.05   # mild sensitivity
    else:
        st.session_state.beta = BETA_PRODUCT
        st.session_state.alpha = 0.12   # stronger sensitivity

    # Initial last player price: behaves as if last human price was $50 for Round 1
    st.session_state.last_player_price = 50.0

    st.session_state.round_start_time = time.time()
    st.session_state.round_wait_target = random.uniform(
        ROUND_TARGET_MIN, ROUND_TARGET_MAX
    )

    # Instructor state (kept across Restart)
    st.session_state.is_instructor = st.session_state.get("is_instructor", False)

    # Player identity for the class dashboard
    st.session_state.player_id = uuid.uuid4().hex
    st.session_state.display_name = None


def restart_game():
    keep = {k: st.session_state[k] for k in ("is_instructor", "nickname_raw")
            if k in st.session_state}
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    for k, v in keep.items():
        st.session_state[k] = v
    st.rerun()


# ============================================================
# APP START
# ============================================================

if "round" not in st.session_state:
    init_session_state()

# ---------------- INSTRUCTOR SIDEBAR -----------------
with st.sidebar:
    st.header("Instructor")
    if not st.session_state.is_instructor:
        code = st.text_input("Instructor code", type="password")
        if code == INSTRUCTOR_CODE:
            st.session_state.is_instructor = True
            st.rerun()
    else:
        st.caption("Instructor tools are active.")
        st.subheader("Session settings")
        st.write({
            "Market type": st.session_state.market_type,
            "Elasticity (beta)": st.session_state.beta,
            "Share sensitivity (alpha)": st.session_state.alpha,
        })

        st.subheader("Download data")
        if st.session_state.history:
            df_hist = pd.DataFrame(st.session_state.history)
            csv = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download current run (CSV)",
                data=csv,
                file_name="pricing_sim_run.csv",
                mime="text/csv"
            )
        else:
            st.write("No rounds played yet.")

        st.subheader("Class dashboard")
        st.checkbox("Show class dashboard", value=False, key="show_dash")
        st.checkbox("Refresh every 5 seconds", value=True, key="auto_refresh")


# ============================================================
# INSTRUCTOR DASHBOARD
# ============================================================

def money(x):
    return f"${x:,.0f}"


def render_dashboard():
    players, since = store_snapshot()
    st.title("Class Dashboard")
    st.caption("Results stay only while the app is running. Download the CSV before "
               "the app restarts or goes to sleep.")
    st.button("Refresh now", key="dash_refresh")

    n_done = sum(p["done"] for p in players.values())
    n_rounds = sum(len(p["rounds"]) for p in players.values())
    c1, c2, c3 = st.columns(3)
    c1.metric("Players", len(players))
    c2.metric("Finished", n_done)
    c3.metric("Rounds played", n_rounds)

    if not players:
        st.info("No one has started yet.")
        return

    # Progress, best cumulative profit first
    rows = []
    for p in players.values():
        r = p["rounds"]
        rows.append({
            "Player": p["name"],
            "Market": p["market"].title(),
            "Rounds": len(r),
            "Latest price": r[-1]["player_price"] if r else float("nan"),
            "Cumulative profit": r[-1]["cum_player_profit"] if r else 0.0,
            "Finished": "Yes" if p["done"] else "No",
        })
    prog = pd.DataFrame(rows).sort_values("Cumulative profit", ascending=False)
    prog["Latest price"] = prog["Latest price"].map(lambda x: "" if pd.isna(x) else f"${x:,.2f}")
    prog["Cumulative profit"] = prog["Cumulative profit"].map(money)
    st.subheader("Progress")
    wide_table(prog, hide_index=True)

    long = [{"player": p["name"], "market": p["market"], **e}
            for p in players.values() for e in p["rounds"]]
    if not long:
        return
    df = pd.DataFrame(long)
    labels = {"product": "Product market", "service": "Service market"}

    st.subheader("Average price by round")
    avg = df.pivot_table(index="round", columns="market", values="player_price", aggfunc="mean")
    st.line_chart(avg.rename(columns=labels))
    st.caption("The average of the players’ own prices each round, by market.")

    st.subheader("Each player’s price path")
    pick = st.radio("Market", ["Product", "Service"], horizontal=True, key="dash_market")
    sub_df = df[df["market"] == pick.lower()]
    if sub_df.empty:
        st.write("No one is playing in this market yet.")
    else:
        st.line_chart(sub_df.pivot_table(index="round", columns="player", values="player_price"))

        st.subheader("Total profit by player")
        tot = sub_df.groupby("player")["player_profit"].sum().sort_values(ascending=False)
        st.bar_chart(tot.rename("Total profit"))

    st.subheader("Average total profit, finished players")
    fin = [(p["market"], sum(e["player_profit"] for e in p["rounds"]))
           for p in players.values() if p["done"]]
    if fin:
        f = pd.DataFrame(fin, columns=["market", "total"]).groupby("market")["total"].agg(["mean", "count"])
        f.index = [labels.get(i, i) for i in f.index]
        f = f.rename(columns={"mean": "Average total profit", "count": "Players"})
        f["Average total profit"] = f["Average total profit"].map(money)
        wide_table(f)
    else:
        st.write("No one has finished yet.")

    cols = ["player", "market", "round", "player_price", "bot_a_price", "bot_b_price",
            "player_share", "player_demand", "player_profit", "cum_player_profit",
            "total_demand", "avg_price"]
    st.download_button(
        "Download all rounds (CSV)",
        data=df[cols].to_csv(index=False).encode("utf-8"),
        file_name="pricing_sim_class.csv",
        mime="text/csv",
        key="dash_csv",
    )

    with st.expander("Clear results for a new section"):
        sure = st.checkbox("Yes, clear every player’s results", key="dash_sure")
        st.button("Clear class results", disabled=not sure, key="dash_clear", on_click=clear_class)


def clear_class():
    store_clear()
    st.session_state.dash_sure = False


if st.session_state.is_instructor and st.session_state.get("show_dash"):
    every = 5 if st.session_state.get("auto_refresh", True) else None
    if hasattr(st, "fragment"):
        st.fragment(run_every=every)(render_dashboard)()
    else:
        render_dashboard()
    st.stop()

# ---------------- MAIN UI ---------------------------

st.title("Pricing Simulation: Competition")

if st.session_state.market_type == "service":
    st.info("You are operating in a **Service Market**. Demand is relatively insensitive to price.")
else:
    st.info("You are operating in a **Product Market**. Demand responds strongly to price level.")

st.write(
    """
You are the pricing manager of a firm in a three-firm market.

You have been **matched with two other firms**, each run by a different manager.
Each round you choose a **price**, and after all firms submit their prices,
the market opens and demand is allocated.

Your goal is to **maximize cumulative profit**.

### Cost Information
- **Variable cost:** $20 per unit  
- **Fixed cost:** $3,600 per round  
- **Profit each round** = (Price − $20) × (Units Sold) − $3,600

### Key Points
- Your only choice is **price**.
- Competitor firms also set their prices each round.
- Market demand responds to both **relative prices** and the **overall price level**.
- After each round, you will see your **share, demand, profit, and cumulative profit**.
"""
)

st.info(
    "**Where the market stands.** All three firms have been charging about $60. "
    "At that price the market buys about 10,000 units a round, about 3,300 per firm, "
    "so each firm earns about ($60 − $20) × 3,300 − $3,600 = $128,400 a round."
)

# ---------------- JOIN -----------------------------
if not st.session_state.get("display_name"):
    nick = st.session_state.get("nickname_raw")
    if not nick:
        with st.form("join"):
            typed = st.text_input("Your name or a nickname (your instructor will see it)",
                                  max_chars=30)
            go = st.form_submit_button("Start")
        if go and typed.strip():
            nick = typed.strip()
            st.session_state.nickname_raw = nick
        elif go:
            st.warning("Enter a name or nickname to start.")
    if not nick:
        st.stop()
    st.session_state.display_name = store_register(
        st.session_state.player_id, nick, st.session_state.market_type)
    st.session_state.round_start_time = time.time()
    st.rerun()

# ============================================================
# GAME OVER VIEW
# ============================================================

if st.session_state.game_over:
    st.header("Game Over – Results")

    if not st.session_state.history:
        st.info("No rounds were played.")
    else:
        df = pd.DataFrame(st.session_state.history)

        st.subheader("Round-by-round results (your firm)")

        f = df.copy()
        f["player_price"] = f["player_price"].apply(lambda x: f"${x:,.2f}")
        f["player_share"] = f["player_share"].apply(lambda x: f"{x*100:.1f}%")
        f["player_demand"] = f["player_demand"].apply(lambda x: f"{int(x):,}")
        f["player_profit"] = f["player_profit"].apply(lambda x: f"${x:,.0f}")
        f["cum_player_profit"] = f["cum_player_profit"].apply(lambda x: f"${x:,.0f}")
        f["avg_price"] = f["avg_price"].apply(lambda x: f"${x:,.2f}")
        f["total_demand"] = f["total_demand"].apply(lambda x: f"{int(x):,}")

        wide_table(
            f[[
                "round", "player_price", "player_share",
                "player_demand", "player_profit",
                "cum_player_profit", "avg_price", "total_demand"
            ]]
        )

        final_profit = df["player_profit"].sum()
        st.metric("Total cumulative profit", f"${final_profit:,.0f}")

        bench = hold_benchmark(st.session_state.beta, st.session_state.alpha)
        gap = final_profit - bench
        if abs(gap) <= 0.01 * abs(bench):
            st.write(f"Holding $60 every round would have earned about **${bench:,.0f}**, "
                     "about the same as you did.")
        else:
            st.write(f"Holding $60 every round would have earned about **${bench:,.0f}**. "
                     f"You earned **${abs(gap):,.0f} {'more' if gap > 0 else 'less'}**.")

        st.subheader("Price path (all firms)")
        st.line_chart(df.set_index("round")[["player_price", "bot_a_price", "bot_b_price"]])

        st.subheader("Your demand per round")
        st.bar_chart(df.set_index("round")[["player_demand"]])

        st.subheader("Your profit per round")
        st.bar_chart(df.set_index("round")[["player_profit"]])

    if st.button("Restart"):
        restart_game()


# ============================================================
# ACTIVE GAME VIEW
# ============================================================

else:
    r = st.session_state.round
    beta = st.session_state.beta
    alpha = st.session_state.alpha

    st.header(f"Round {r} of {ROUNDS}")

    # LAST ROUND RESULTS
    if st.session_state.history:
        last = st.session_state.history[-1]
        st.subheader("Last round results")

        firms = ["You", "Firm 1", "Firm 2"]
        prices = [last["player_price"], last["bot_a_price"], last["bot_b_price"]]
        shares = [last["player_share"] * 100,
                  last["bot_a_share"] * 100,
                  last["bot_b_share"] * 100]
        demands = [last["player_demand"], last["bot_a_demand"], last["bot_b_demand"]]
        profits = [last["player_profit"], last["bot_a_profit"], last["bot_b_profit"]]

        def fmt_money(x): return f"${x:,.0f}"
        def fmt_price(x): return f"${x:,.2f}"
        def fmt_int(x): return f"{int(x):,}"

        d = pd.DataFrame({
            "Firm": firms,
            "Price ($)": [fmt_price(p) for p in prices],
            "Share (%)": [f"{s:.1f}%" for s in shares],
            "Demand (units)": [fmt_int(d) for d in demands],
            "Profit ($)": [fmt_money(p) for p in profits],
        }).style.set_properties(**{"text-align": "left"})

        wide_table(d)

        st.caption(
            f"Total demand: **{fmt_int(last['total_demand'])} units**, "
            f"Avg price: **${last['avg_price']:.2f}**"
        )

        st.metric("Your cumulative profit", fmt_money(last["cum_player_profit"]))

        st.subheader("All rounds so far")
        h = pd.DataFrame(st.session_state.history)
        so_far = pd.DataFrame({
            "Round": h["round"],
            "Your price": h["player_price"].map(fmt_price),
            "Firm 1 price": h["bot_a_price"].map(fmt_price),
            "Firm 2 price": h["bot_b_price"].map(fmt_price),
            "Your share": (h["player_share"] * 100).map(lambda s: f"{s:.1f}%"),
            "Your units": h["player_demand"].map(fmt_int),
            "Your profit": h["player_profit"].map(fmt_money),
            "Cumulative profit": h["cum_player_profit"].map(fmt_money),
        })
        wide_table(so_far, hide_index=True)

    else:
        st.write("**Round 1:** Set your first price. You have not yet observed competitors.")

    # PRICE INPUT
    default_price = (
        st.session_state.history[-1]["player_price"]
        if st.session_state.history
        else P_REF   # round 1 starts at the market's current price ($60)
    )

    player_price = st.number_input(
        "Set your price ($):",
        min_value=float(MIN_PRICE),
        max_value=float(MAX_PRICE),
        value=float(default_price),
        step=1.0,
        format="%.2f"
    )

    # SUBMIT PRICE
    if st.button("Submit price"):
        # FAKE PAUSE
        elapsed = time.time() - st.session_state.round_start_time
        target = 0 if FAST else min(st.session_state.round_wait_target, ROUND_AUTO_MAX)
        wait_time = max(0, target - elapsed)

        msg = st.empty()
        msg.info("Waiting for the other firms to submit their prices...")
        time.sleep(wait_time)
        msg.empty()

        # SIMULATE
        last_p = st.session_state.last_player_price
        result = simulate_round(player_price, last_p, beta, alpha)

        prev = st.session_state.history[-1]["cum_player_profit"] if st.session_state.history else 0
        entry = {
            "round": r,
            **result,
            "cum_player_profit": prev + result["player_profit"]
        }

        st.session_state.history.append(entry)
        store_round(st.session_state.player_id, st.session_state.display_name,
                    st.session_state.market_type, entry)
        st.session_state.last_player_price = float(player_price)

        # NEXT ROUND
        st.session_state.round += 1
        if st.session_state.round > ROUNDS:
            st.session_state.game_over = True
            store_done(st.session_state.player_id)
        else:
            st.session_state.round_start_time = time.time()
            st.session_state.round_wait_target = random.uniform(
                ROUND_TARGET_MIN, ROUND_TARGET_MAX
            )

        st.rerun()