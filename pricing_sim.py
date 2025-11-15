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

# Cost & demand scale (your scale)
UNIT_COST = 20.0
FIXED_COST = 3600.0
BASE_DEMAND = 10_000

# Price bounds & defaults
MIN_PRICE = UNIT_COST
MAX_PRICE = 120.0
START_PRICE_SUGGESTED = 60.0

# Softmax share sensitivity
ALPHA = 0.04

# Category elasticity
P_REF = 60.0
BETA_SERVICE = 0.0       # "service market" – low elasticity
BETA_PRODUCT = 1.0       # "product market" – high elasticity
DEMAND_MIN_FACTOR = 0.3  # clamp demand to [0.3*BASE_DEMAND, 1.2*BASE_DEMAND]
DEMAND_MAX_FACTOR = 1.2

# Competitor behavior
UNDERCUT_RATE = 0.02
PRICE_NOISE_RANGE = 0.015
BOT_B_FIXED_PRICE = 75.0

# Hidden pause behavior
ROUND_TARGET_MIN = 40.0
ROUND_TARGET_MAX = 80.0
ROUND_AUTO_MAX = 60.0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def softmax_shares(prices, alpha=ALPHA):
    prices = np.array(prices, dtype=float)
    attrs = np.exp(-alpha * prices)
    return attrs / attrs.sum()


def compute_total_demand(p_avg, beta):
    """Compute total category demand as a function of average price and elasticity."""
    if beta <= 0:
        return BASE_DEMAND

    rel_change = (p_avg - P_REF) / P_REF
    M = BASE_DEMAND * np.exp(-beta * rel_change)

    M_min = DEMAND_MIN_FACTOR * BASE_DEMAND
    M_max = DEMAND_MAX_FACTOR * BASE_DEMAND
    return float(np.clip(M, M_min, M_max))


def bot_prices(last_player_price):
    """Compute competitor prices based on the player's last price."""
    # Firm 1 (undercutter)
    base_A = max(last_player_price, UNIT_COST + 0.5)
    noise_A = 1 + np.random.uniform(-PRICE_NOISE_RANGE, PRICE_NOISE_RANGE)
    p_A = base_A * (1 - UNDERCUT_RATE) * noise_A

    # Firm 2 (fixed competitor)
    noise_B = 1 + np.random.uniform(-PRICE_NOISE_RANGE, PRICE_NOISE_RANGE)
    p_B = BOT_B_FIXED_PRICE * noise_B

    p_A = float(np.clip(p_A, MIN_PRICE, MAX_PRICE))
    p_B = float(np.clip(p_B, MIN_PRICE, MAX_PRICE))

    return p_A, p_B


def simulate_round(player_price, last_player_price, beta):
    """Run one round: player price + competitor rules -> prices, demand, profits."""
    pA, pB = bot_prices(last_player_price)

    p_avg = (player_price + pA + pB) / 3
    total_demand = compute_total_demand(p_avg, beta)

    shares = softmax_shares([player_price, pA, pB])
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


def init_session_state():
    """Initialize all Streamlit session_state variables for a new game."""
    st.session_state.round = 1
    st.session_state.history = []
    st.session_state.game_over = False

    # Randomly assign market type
    market_type = random.choice(["service", "product"])
    st.session_state.market_type = market_type
    st.session_state.beta = BETA_SERVICE if market_type == "service" else BETA_PRODUCT

    st.session_state.last_player_price = START_PRICE_SUGGESTED

    # Pause settings per round
    st.session_state.round_start_time = time.time()
    st.session_state.round_wait_target = random.uniform(
        ROUND_TARGET_MIN, ROUND_TARGET_MAX
    )


def restart_game():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


# ============================================================
# START APP
# ============================================================

if "round" not in st.session_state:
    init_session_state()

st.title("Pricing Simulation: Competition")

# Market type banner
if st.session_state.market_type == "service":
    st.info("You are operating in a **Service Market**. Demand is relatively insensitive to price.")
else:
    st.info("You are operating in a **Product Market**. Demand responds strongly to price level.")

# Intro + cost info
st.write(
    """
You are the pricing manager of a firm in a three-firm market.

You have been **matched with two other firms**, each run by a different manager.
Each round you choose a **price**, and after all firms set prices, the market opens and
demand is allocated among the three firms.

Your goal is to **maximize cumulative profit** over all rounds.

### Cost Information (important for pricing)
- **Variable cost:** $20 per unit  
- **Fixed cost:** $3,600 per round (overhead)  
- **Your profit each round** = (Price − $20) × (Units Sold) − $3,600

### Key Points
- Your only decision variable is **price**.
- Competitor firms also set prices each round.
- Market demand responds to both **relative prices** (which affects your share)
  and the **overall price level** (which affects total category demand).
- After each round, you will see your **market share, demand, profit, and cumulative profit**.
"""
)

# ============================================================
# GAME OVER
# ============================================================

if st.session_state.game_over:

    st.header("Game over – results")

    if not st.session_state.history:
        st.info("No rounds were played.")
    else:
        df = pd.DataFrame(st.session_state.history)

        st.subheader("Round-by-round results (your firm)")

        # Format table for display
        summary = df.copy()
        summary["player_price"] = summary["player_price"].apply(lambda x: f"${x:,.2f}")
        summary["player_share"] = summary["player_share"].apply(lambda x: f"{x*100:.1f}%")
        summary["player_demand"] = summary["player_demand"].apply(lambda x: f"{int(x):,}")
        summary["player_profit"] = summary["player_profit"].apply(lambda x: f"${x:,.0f}")
        summary["cum_player_profit"] = summary["cum_player_profit"].apply(lambda x: f"${x:,.0f}")
        summary["avg_price"] = summary["avg_price"].apply(lambda x: f"${x:,.2f}")
        summary["total_demand"] = summary["total_demand"].apply(lambda x: f"{int(x):,}")

        display_cols = [
            "round", "player_price", "player_share",
            "player_demand", "player_profit",
            "cum_player_profit", "avg_price", "total_demand"
        ]

        st.dataframe(summary[display_cols], use_container_width=True)

        final_profit = df["player_profit"].sum()
        st.metric("Total cumulative profit", f"${final_profit:,.0f}")

        st.subheader("Price path (all firms)")
        st.line_chart(df.set_index("round")[["player_price", "bot_a_price", "bot_b_price"]])

        st.subheader("Your demand per round")
        st.bar_chart(df.set_index("round")[["player_demand"]])

        st.subheader("Your profit per round")
        st.bar_chart(df.set_index("round")[["player_profit"]])

    if st.button("Restart game"):
        restart_game()


# ============================================================
# ACTIVE ROUND
# ============================================================

else:
    r = st.session_state.round
    beta = st.session_state.beta

    st.header(f"Round {r} of {ROUNDS}")

    # ----- Show last round table -----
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

        def fmt_price(x): return f"${x:,.2f}"
        def fmt_int(x): return f"{int(x):,}"
        def fmt_money(x): return f"${x:,.0f}"

        round_df = pd.DataFrame({
            "Firm": firms,
            "Price ($)": [fmt_price(p) for p in prices],
            "Share (%)": [f"{s:.1f}%" for s in shares],
            "Demand (units)": [fmt_int(d) for d in demands],
            "Profit ($)": [fmt_money(p) for p in profits]
        })

        styled = round_df.style.set_properties(**{
            'text-align': 'left'
        })

        st.dataframe(styled, use_container_width=True)

        st.caption(
            f"Total category demand: **{fmt_int(last['total_demand'])} units**, "
            f"Average price: **${last['avg_price']:.2f}**"
        )

        st.metric("Your cumulative profit", fmt_money(last["cum_player_profit"]))

    else:
        st.write(
            f"**Round 1:** You have not observed competitor prices yet. "
            f"You might start with a price around **${START_PRICE_SUGGESTED:.0f}**."
        )

    # ----- Price input -----
    default_price = (
        st.session_state.history[-1]["player_price"]
        if st.session_state.history else START_PRICE_SUGGESTED
    )

    player_price = st.number_input(
        "Set your price ($):",
        min_value=float(MIN_PRICE),
        max_value=float(MAX_PRICE),
        value=float(default_price),
        step=1.0,
        format="%.2f",
    )

    # ----- Submit -----
    if st.button("Submit price"):
        # Hidden pause logic with message
        elapsed = time.time() - st.session_state.round_start_time
        target = min(st.session_state.round_wait_target, ROUND_AUTO_MAX)
        wait_time = max(0, target - elapsed)

        wait_placeholder = st.empty()
        wait_placeholder.info("Waiting for the other firms to submit their prices...")
        time.sleep(wait_time)
        wait_placeholder.empty()

        # Simulate
        last_p = st.session_state.last_player_price
        round_result = simulate_round(player_price, last_p, beta)

        prev_cum = st.session_state.history[-1]["cum_player_profit"] if st.session_state.history else 0
        round_entry = {
            "round": r,
            **round_result,
            "cum_player_profit": prev_cum + round_result["player_profit"]
        }

        st.session_state.history.append(round_entry)
        st.session_state.last_player_price = float(player_price)

        # Prepare next round
        st.session_state.round += 1
        if st.session_state.round > ROUNDS:
            st.session_state.game_over = True
        else:
            # Reset pause timing for next round
            st.session_state.round_start_time = time.time()
            st.session_state.round_wait_target = random.uniform(
                ROUND_TARGET_MIN, ROUND_TARGET_MAX
            )

        st.rerun()