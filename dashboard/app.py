"""Streamlit dashboard. Run:  streamlit run dashboard/app.py

Uses the same service layer as the API (no retraining, no Colab needed).
All recommendations are decision support; nothing changes real prices.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.services.errors import AppError
from src.services.factory import build_services

st.set_page_config(page_title="Dynamic Pricing POC", layout="wide")
st.markdown(
    """
    <style>
    html {
        font-size: 18px !important;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMetricLabel"],
    [data-testid="stCaptionContainer"] {
        font-size: 1.05rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 2.25rem !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.9rem !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def services():
    return build_services()



def show_df(df, **kw):
    """st.dataframe that works across Streamlit versions (width API changed)."""
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def show_fig(fig):
    """st.plotly_chart across Streamlit versions."""
    fig.update_layout(font=dict(size=16), title_font=dict(size=20))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


S = services()
P = S.pricing

st.sidebar.title("Dynamic Pricing POC")
page = st.sidebar.radio("Page", [
    "Overview",
    # "Product",
    "Pricing simulator",
    # "Price comparison",
    "Revenue / profit simulation",
    "Recommendation history",
    "Model performance",
])
if st.sidebar.button("Reload model artifacts"):
    S.models.reload()
    st.cache_data.clear()
st.sidebar.caption(f"History DB: {S.repo.backend}")

if not S.models.is_ready():
    st.error("No model artifacts loaded.")
    st.code(S.models.status().get("error", ""), language="text")
    st.info("Export an M5 bundle from Colab notebook 07 into artifacts/models/, "
            "then click 'Reload model artifacts'.")
    st.stop()

status = S.models.status()
st.sidebar.success(f"Model {status['model_name']} · {status['model_version']}")


@st.cache_data(show_spinner=False)
def catalog(category: str | None = None) -> pd.DataFrame:
    return pd.DataFrame(P.list_products(category=category, limit=1000)["items"])


def display_product_name(name: str) -> str:
    return name.removeprefix("[SIMULATED] ").replace(" (SIM-", " - SIM-").removesuffix(")")


def currency_delta(current: float, recommended: float, change_pct: float | None) -> str:
    delta = recommended - current
    sign = "+" if delta >= 0 else "-"
    percentage = f"{change_pct:+.1%}" if change_pct is not None else "n/a"
    return f"{sign}${abs(delta):,.2f} ({percentage})"


def pick_product(key: str) -> str:
    cat = st.sidebar.selectbox("Category", ["All"] + sorted(catalog()["m5_category_code"].unique()), key=f"c{key}")
    df = catalog(None if cat == "All" else cat)
    names = df.set_index("product_id")["simulated_name"].to_dict()
    return st.selectbox("Product", df["product_id"].tolist(), key=f"p{key}",
                        format_func=lambda x: display_product_name(names[x]))


def constraint_inputs(prefix: str) -> dict:
    c1, c2, c3 = st.columns(3)
    cons = {"min_margin_pct": c1.slider("Min margin", 0.0, 0.6, S.cfg["pricing"]["min_margin_pct"], 0.01, key=prefix + "m"),
            "max_price_change_pct": c2.slider("Max price change", 0.01, 0.5, S.cfg["pricing"]["max_price_change_pct"], 0.01, key=prefix + "c"),
            "competitor_band_pct": c3.slider("Competitor band", 0.0, 0.5, S.cfg["pricing"]["competitor_band_pct"], 0.01, key=prefix + "b")}
    cons["objective"] = st.radio("Objective", ["profit", "revenue"], horizontal=True, key=prefix + "o")
    return cons


def show_rec(rec: dict) -> None:
    a, b, c, d, e = st.columns(5)
    a.metric("Current price", f"{rec['current_price']:.2f}")
    b.metric("Recommended", f"{rec['recommended_price']:.2f}", f"{(rec['price_change_pct'] or 0):+.1%}")
    profit_change = rec["profit_change_pct"]
    profit_delta = f"{profit_change:+.1%}" if profit_change is not None else "n/a"
    c.metric("Expected profit (current -> recommended)",
             f"{rec['expected_profit_current']:.2f} -> {rec['expected_profit_recommended']:.2f}",
             profit_delta)
    revenue_change = rec["revenue_change_pct"]
    revenue_delta = f"{revenue_change:+.1%}" if revenue_change is not None else "n/a"
    d.metric("Expected revenue (current -> recommended)",
             f"{rec['expected_revenue_current']:.2f} -> {rec['expected_revenue_recommended']:.2f}",
             revenue_delta)
    e.metric("Status", rec["status"].replace("_", " ").title())
    for line in rec["explanation"]:
        st.write("• " + line)
    for w in rec["warnings"]:
        st.warning(w)
    if rec["constraint_violations"]:
        st.error("Constraint violations: " + ", ".join(rec["constraint_violations"]))


def curve_fig(rec: dict, ycol: str, title: str) -> go.Figure:
    cv = rec["curve"]
    prices, values = cv["prices"], cv[ycol]
    lower, upper = rec["lower_bound"], rec["upper_bound"]
    feasible = (
        rec["status"] != "infeasible_hold"
        and lower is not None
        and upper is not None
        and lower <= upper
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=prices,
        y=values,
        mode="lines+markers",
        name=title,
        line=dict(color="#38bdf8", width=3, shape="linear"),
        marker=dict(color="#38bdf8", size=5, line=dict(color="#0b1220", width=1)),
        hovertemplate=f"Price: $%{{x:,.2f}}<br>{title}: %{{y:,.2f}}<extra></extra>"
        if ycol == "demand"
        else f"Price: $%{{x:,.2f}}<br>{title}: $%{{y:,.2f}}<extra></extra>",
    ))

    current_value = rec[f"expected_{ycol}_current"]
    recommended_value = rec[f"expected_{ycol}_recommended"]
    for label, price, value, color, symbol in (
        ("Current", rec["current_price"], current_value, "#4ade80", "circle"),
        ("Recommended", rec["recommended_price"], recommended_value, "#fb7185", "diamond"),
    ):
        fig.add_trace(go.Scatter(
            x=[price],
            y=[value],
            mode="markers",
            name=f"{label}: ${price:,.2f}",
            marker=dict(color=color, size=11, symbol=symbol,
                        line=dict(color="#0b1220", width=1.5)),
            hovertemplate=f"{label} price: $%{{x:,.2f}}<br>{title}: "
                          + ("%{y:,.2f}" if ycol == "demand" else "$%{y:,.2f}")
                          + "<extra></extra>",
        ))

    x_min, x_max = min(prices), max(prices)
    if feasible:
        feasible_min, feasible_max = max(x_min, lower), min(x_max, upper)
        if feasible_min <= feasible_max:
            fig.add_vrect(
                x0=feasible_min, x1=feasible_max,
                fillcolor="rgba(34, 197, 94, 0.12)", line_width=0, layer="below",
            )
            if x_min < lower:
                fig.add_vrect(
                    x0=x_min, x1=min(lower, x_max),
                    fillcolor="rgba(239, 68, 68, 0.10)", line_width=0, layer="below",
                )
            if upper < x_max:
                fig.add_vrect(
                    x0=max(upper, x_min), x1=x_max,
                    fillcolor="rgba(239, 68, 68, 0.10)", line_width=0, layer="below",
                )
        else:
            fig.add_vrect(
                x0=x_min, x1=x_max,
                fillcolor="rgba(239, 68, 68, 0.10)", line_width=0, layer="below",
            )
    else:
        fig.add_vrect(
            x0=x_min, x1=x_max,
            fillcolor="rgba(239, 68, 68, 0.10)", line_width=0, layer="below",
        )

    fig.add_vline(
        x=rec["current_price"],
        line=dict(color="#4ade80", width=2, dash="dot"),
    )
    fig.add_vline(
        x=rec["recommended_price"],
        line=dict(color="#fb7185", width=2, dash="dash"),
    )
    fig.add_annotation(
        x=rec["current_price"], y=1.04, xref="x", yref="paper",
        text=f"Current ${rec['current_price']:,.2f}",
        showarrow=False, xanchor="right", font=dict(color="#4ade80", size=13),
    )
    fig.add_annotation(
        x=rec["recommended_price"], y=1.13, xref="x", yref="paper",
        text=f"Recommended ${rec['recommended_price']:,.2f}",
        showarrow=False, xanchor="left", font=dict(color="#fb7185", size=13),
    )

    is_money = ycol != "demand"
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, x=0.02, y=0.98, xanchor="left"),
        xaxis=dict(
            title="Price ($)", tickprefix="$", tickformat=",.2f",
            range=[x_min, x_max], showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.18)", zeroline=False,
        ),
        yaxis=dict(
            title=f"{title} ($)" if is_money else f"{title} (units)",
            tickprefix="$" if is_money else "",
            tickformat=",.2f",
            showgrid=True, gridcolor="rgba(148, 163, 184, 0.18)", zeroline=False,
        ),
        height=470,
        autosize=True,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#111827", font_size=14),
        font=dict(size=14, color="#e5e7eb"),
        legend=dict(
            orientation="h", x=0.5, xanchor="center", y=-0.24,
            bgcolor="rgba(17, 24, 39, 0.7)", borderwidth=0,
        ),
        margin=dict(t=125, b=100, l=80, r=30),
    )
    return fig


def pricing_bound_candidates(rec: dict, constraints: dict, product: dict) -> tuple[dict, dict]:
    current = rec["current_price"]
    cost = rec["unit_cost"]
    max_change = constraints["max_price_change_pct"]
    margin = constraints["min_margin_pct"]
    competitor = rec.get("competitor_price")
    competitor_band = constraints.get("competitor_band_pct")

    lower = {
        "Minimum margin": cost / (1 - margin),
        "Maximum price decrease": current * (1 - max_change),
    }
    upper = {
        "Maximum price increase": current * (1 + max_change),
    }

    floor = product.get("synthetic_price_floor")
    ceiling = product.get("synthetic_price_ceiling")
    if floor is not None and pd.notna(floor):
        lower["Product price floor"] = float(floor)
    if ceiling is not None and pd.notna(ceiling):
        upper["Product price ceiling"] = float(ceiling)
    if competitor is not None and pd.notna(competitor) and competitor_band is not None:
        lower["Competitor lower band"] = competitor * (1 - competitor_band)
        upper["Competitor upper band"] = competitor * (1 + competitor_band)
    return lower, upper


def show_pricing_bound_summary(rec: dict, constraints: dict, product: dict) -> None:
    lower_candidates, upper_candidates = pricing_bound_candidates(rec, constraints, product)
    raw_lower = max(lower_candidates.values()) if lower_candidates else None
    raw_upper = min(upper_candidates.values()) if upper_candidates else None
    lower_drivers = [
        name for name, value in lower_candidates.items()
        if raw_lower is not None and abs(value - raw_lower) <= 1e-6 * max(1.0, abs(raw_lower))
    ]
    upper_drivers = [
        name for name, value in upper_candidates.items()
        if raw_upper is not None and abs(value - raw_upper) <= 1e-6 * max(1.0, abs(raw_upper))
    ]

    with st.expander("Active Pricing Constraints"):
        if rec["lower_bound"] is None or rec["upper_bound"] is None:
            st.markdown("**Feasible interval:** none; no price satisfies all active constraints.")
        else:
            increment = S.cfg["pricing"]["price_increment"]
            st.markdown(
                f"**Feasible interval:** ${rec['lower_bound']:,.2f} to "
                f"${rec['upper_bound']:,.2f} (price increment ${increment:.2f})"
            )

        if raw_lower is not None:
            st.markdown(
                f"**Lower bound driver(s):** {', '.join(lower_drivers)} "
                f"(raw threshold ${raw_lower:,.2f}; rounded up to the price increment)."
            )
            st.caption("Lower thresholds: " + " · ".join(
                f"{name}: ${value:,.2f}" for name, value in lower_candidates.items()
            ))
        if raw_upper is not None:
            st.markdown(
                f"**Upper bound driver(s):** {', '.join(upper_drivers)} "
                f"(raw threshold ${raw_upper:,.2f}; rounded down to the price increment)."
            )
            st.caption("Upper thresholds: " + " · ".join(
                f"{name}: ${value:,.2f}" for name, value in upper_candidates.items()
            ))


def simulate(pid: str, overrides: dict, cons: dict, mode: str | None) -> dict:
    return P.simulate(pid, overrides, cons, mode)["recommendation"]


if page == "Overview":
    st.header("Overview")
    cat = st.selectbox("Category", ["All"] + sorted(catalog()["m5_category_code"].unique()))
    n = st.slider("Products to evaluate", 10, 500, 100, 10)
    res = P.batch(category=None if cat == "All" else cat, limit=n)
    df = pd.DataFrame(res["results"])
    df["product_name"] = df["product_name"].map(display_product_name)
    df = df.rename(columns={"product_name": "Product"})[
        ["Product", "current_price", "recommended_price", "price_change_pct",
         "profit_change_pct", "status", "binding_constraints"]
    ]
    a, b, c = st.columns(3)
    a.metric("Products", res["n_products"]); b.metric("Price changes proposed", res["n_changed"])
    c.metric("Constraint conflicts", res["n_infeasible"])
    show_df(df)

# elif page == "Product":
#     st.header("Product inspector")
#     pid = pick_product("prod")
#     st.json(P.get_product(pid))
#     hist = P.history(product_id=pid, limit=20)
#     if hist:
#         st.subheader("Recent recommendations")
#         show_df(pd.DataFrame(hist)[["id", "created_at", "status", "current_price", "recommended_price"]])

elif page == "Pricing simulator":
    st.header("Pricing simulator")
    pid = pick_product("sim")
    base = P.get_product(pid)
    c1, c2, c3, c4 = st.columns(4)
    ov = {"current_price": c1.number_input("Current price", 0.01, value=float(base["current_price"])),
          "unit_cost": c2.number_input("Unit cost (synthetic)", 0.01, value=float(base["synthetic_unit_cost"])),
          "inventory": c3.number_input("Inventory", 0.0, value=float(base["synthetic_inventory_on_hand"])),
          "competitor_price": c4.number_input("Competitor price (synthetic)", 0.01, value=float(base["synthetic_competitor_price"]))}
    cons = constraint_inputs("sim")
    mode = st.selectbox("Demand mode", ["hybrid", "ml", "elasticity"])
    try:
        rec = simulate(pid, ov, cons, mode)
        show_rec(rec)
        st.subheader("Demand curve")
        show_fig(curve_fig(rec, "demand", "Expected weekly demand"))
        st.caption(
            "Green shading marks feasible prices; red shading marks infeasible prices. "
            f"Curve source: {rec['curve_source']}. Model estimate under observational data; not causal."
        )
        if st.button("Save as pending recommendation"):
            saved = P.recommend(pid, ov, cons, mode, save=True)
            st.success(f"Saved as pending #{saved['history_id']} (approve on the history page).")
    except AppError as e:
        st.error(e.message)

elif page == "Revenue / profit simulation":
    st.header(page)
    pid = pick_product(page[:3])
    cons = constraint_inputs(page[:3])
    mode = st.selectbox("Demand mode", ["hybrid", "ml", "elasticity"], key="dm" + page[:3])
    product = P.get_product(pid)
    rec = simulate(pid, {}, cons, mode)
    current_price = rec["current_price"]
    recommended_price = rec["recommended_price"]
    metric_revenue, metric_profit = rec["revenue_change_pct"], rec["profit_change_pct"]
    st.subheader("Recommendation at a glance")
    current_metric, recommended_metric, revenue_metric, profit_metric = st.columns(4)
    current_metric.metric("Current Price", f"${current_price:,.2f}")
    recommended_metric.metric(
        "Recommended Price",
        f"${recommended_price:,.2f}",
        currency_delta(current_price, recommended_price, rec["price_change_pct"]),
    )
    revenue_metric.metric(
        "Expected Revenue at Recommended Price",
        f"${rec['expected_revenue_recommended']:,.2f}",
        currency_delta(
            rec["expected_revenue_current"],
            rec["expected_revenue_recommended"],
            metric_revenue,
        ),
    )
    profit_metric.metric(
        "Expected Profit at Recommended Price",
        f"${rec['expected_profit_recommended']:,.2f}",
        currency_delta(
            rec["expected_profit_current"],
            rec["expected_profit_recommended"],
            metric_profit,
        ),
    )

    st.caption(f"Status: {rec['status'].replace('_', ' ').title()}")
    for line in rec["explanation"]:
        st.write("• " + line)
    for warning in rec["warnings"]:
        st.warning(warning)
    if rec["constraint_violations"]:
        st.error("Constraint violations: " + ", ".join(rec["constraint_violations"]))

    st.subheader("Expected Revenue vs. Price")
    show_fig(curve_fig(rec, "revenue", "Expected Revenue"))
    st.subheader("Expected Profit vs. Price")
    show_fig(curve_fig(rec, "profit", "Expected Profit"))
    st.caption("Green shading marks feasible prices; red shading marks prices outside the active constraints.")
    show_pricing_bound_summary(rec, cons, product)

elif page == "Recommendation history":
    st.header("Recommendation history & approval")
    status_f = st.selectbox("Status", ["all", "pending", "approved", "rejected"])
    items = P.history(status=None if status_f == "all" else status_f, limit=200)
    if not items:
        st.info("No recommendations yet. Save one from the Pricing simulator.")
    else:
        history = pd.DataFrame(items)
        history["product_name"] = history["payload"].map(
            lambda payload: display_product_name(payload.get("product_name", "Unknown product")))
        history = history.rename(columns={"product_name": "Product"})
        show_df(history[["id", "created_at", "Product", "status", "current_price",
                        "recommended_price", "decided_by", "decided_at"]])
        pend = [i for i in items if i["status"] == "pending"]
        if pend:
            sel = st.selectbox("Pending recommendation", [i["id"] for i in pend])
            who = st.text_input("Decided by", "analyst")
            note = st.text_input("Note")
            c1, c2 = st.columns(2)
            if c1.button("Approve"):
                P.decide(sel, "approved", who, note); st.success("Approved (recorded only; no price was changed).")
            if c2.button("Reject"):
                P.decide(sel, "rejected", who, note); st.success("Rejected.")

else:
    st.header("Model performance")
    m = P.metrics()
    st.subheader("Demand accuracy")
    dm = m["demand_metrics"] or {}
    if "val" in dm:
        show_df(pd.DataFrame({s: dm[s]["aggregate"] for s in ("train", "val", "test") if s in dm}).T)
    # st.subheader("Elasticity sources")
    # st.json(m["elasticity_source_counts"])
    st.subheader("Backtest (counterfactual estimates)")
    if m["backtest"]:
        sc = m["backtest"]["scenarios"]
        turnover_col = "Inventory turns (test period)"
        backtest_df = pd.DataFrame(sc).T[
            ["revenue", "profit", "average_margin", "inventory_turnover_period", "n_constraint_violations"]
        ].rename(columns={"inventory_turnover_period": turnover_col})
        show_df(backtest_df, column_config={
            turnover_col: st.column_config.NumberColumn(format="%.2fx")
        })
        st.caption(m["backtest"]["disclaimer"])
    else:
        st.info("No backtest summary in this bundle.")
    # st.subheader("Caveats")
    # for c in m["caveats"] or []:
    #     st.write("• " + c)