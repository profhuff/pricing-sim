import streamlit as st
import pandas as pd
import numpy as np
import random
import time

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
UNDERCUT_RATE = 0.05         # Firm 1 undercuts last player price by 5%
PRICE_JITTER_DOLLARS = 1     # ±$1 jitter for Firm 1
BOT_B_HIGH_ANCHOR = 80.0     # Firm 2 aims for high prices
BOT_B_MARGIN_UP = 8.0        # Firm 2 tries to stay this much above player
BOT_B_MAX_GAP = 25.0         # Max allowed gap vs cheapest competitor
BOT_B_FIXED_BASE = 68.0      # Base anchor when player price is low

# Hidden pause behavior
ROUND_TARGET_MIN = 20.0
ROUND_TARGET_MAX = 60.0
ROUND_AUTO_MAX = 40.0

# Instructor panel code (not real security, just hidden)
INSTRUCTOR_CODE = "haas206"  # change if you like


# ============================================================
# HELPER FUNCTIONS
# ============================================================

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
    """
    Compute competitor prices based on the player's last price.

    Firm 1: undercutter with human-like jitter (integer prices).
    Firm 2: high-price leader that adjusts when the gap is too large.
    """
    # -------- Firm 1 (aggressive undercutter) --------
    base_A = max(last_player_price, UNIT_COST + 1)
    target_A = base_A * (1 - UNDERCUT_RATE)
    jitter = random.randint(-PRICE_JITTER_DOLLARS, PRICE_JITTER_DOLLARS)  # -1, 0, or +1
    p_A = int(round(target_A + jitter))

    # Ensure within bounds
    p_A = int(np.clip(p_A, MIN_PRICE, MAX_PRICE))

    # -------- Firm 2 (high-price leader) --------
    # Default high-price target
    # If player is very low, anchor near BOT_B_FIXED_BASE; otherwise push above player and Firm 1
    comp_min_last = min(last_player_price, p_A)
    target_high = max(BOT_B_HIGH_ANCHOR, last_player_price + BOT_B_MARGIN_UP, BOT_B_FIXED_BASE)

    # Constrain gap vs cheapest competitor so it "jumps" down when too far away
    max_allowed = comp_min_last + BOT_B_MAX_GAP
    if target_high > max_allowed:
        target_high = max_allowed

    p_B = int(round(target_high))
    p_B = int(np.clip(p_B, MIN_PRICE, MAX_PRICE))

    return p_A, p_B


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

    # Random firm labels for competitors (e.g., Firm K, Firm T)
    letters = random.sample(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 2)
    st.session_state.firm1_label = letters[0]
    st.session_state.firm2_label = letters[1]

    st.session_state.round_start_time = time.time()
    st.session_state.round_wait_target = random.uniform(
        ROUND_TARGET_MIN, ROUND_TARGET_MAX
    )

    # Instructor state
    st.session_state.is_instructor = False


def restart_game():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()


# ============================================================
# APP START
# ============================================================

if "round" not in st.session_state:
    init_session_state()

firm1_label = st.session_state.firm1_label
firm2_label = st.session_state.firm2_label

# ---------------- INSTRUCTOR SIDEBAR -----------------
with st.sidebar:
    st.header("Instructor")
    if not st.session_state.is_instructor:
        code = st.text_input("Instructor code", type="password")
        if code == INSTRUCTOR_CODE:
            st.session_state.is_instructor = True
            st.success("Instructor tools unlocked.")
    else:
        st.caption("Instructor tools are active.")
        st.subheader("Session settings")
        st.write({
            "Market type": st.session_state.market_type,
            "Elasticity (beta)": st.session_state.beta,
            "Share sensitivity (alpha)": st.session_state.alpha,
            "Firm 1 label": firm1_label,
            "Firm 2 label": firm2_label,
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

        st.dataframe(
            f[[
                "round", "player_price", "player_share",
                "player_demand", "player_profit",
                "cum_player_profit", "avg_price", "total_demand"
            ]],
            use_container_width=True
        )

        final_profit = df["player_profit"].sum()
        st.metric("Total cumulative profit", f"${final_profit:,.0f}")

        st.subheader("Price path (your firm and competitors)")
        price_df = df.set_index("round")[["player_price", "bot_a_price", "bot_b_price"]].copy()
        price_df.columns = [
            "Your firm",
            f"Firm {firm1_label}",
            f"Firm {firm2_label}",
        ]
        st.line_chart(price_df)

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

        firms = [
            "You",
            f"Firm {firm1_label}",
            f"Firm {firm2_label}",
        ]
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

        st.dataframe(d, use_container_width=True)

        st.caption(
            f"Total demand: **{fmt_int(last['total_demand'])} units**, "
            f"Avg price: **${last['avg_price']:.2f}**"
        )

        st.metric("Your cumulative profit", fmt_money(last["cum_player_profit"]))

    else:
        st.write("**Round 1:** Set your first price. You have not yet observed competitors.")

    # PRICE INPUT
    default_price = (
        st.session_state.history[-1]["player_price"]
        if st.session_state.history
        else MIN_PRICE   # default to min valid value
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
        target = min(st.session_state.round_wait_target, ROUND_AUTO_MAX)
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
        st.session_state.last_player_price = float(player_price)

        # NEXT ROUND
        st.session_state.round += 1
        if st.session_state.round > ROUNDS:
            st.session_state.game_over = True
        else:
            st.session_state.round_start_time = time.time()
            st.session_state.round_wait_target = random.uniform(
                ROUND_TARGET_MIN, ROUND_TARGET_MAX
            )

        st.rerun()
