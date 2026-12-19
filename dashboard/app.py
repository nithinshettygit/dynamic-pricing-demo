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
    feasible_mask = [feasible and lower <= price <= upper for price in prices]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[price if ok else None for price, ok in zip(prices, feasible_mask)],
        y=[value if ok else None for value, ok in zip(values, feasible_mask)],
        mode="lines+markers", name=f"{title} (feasible)", line=dict(color="#16803c"),
        connectgaps=False,
    ))
    fig.add_trace(go.Scatter(
        x=[price if not ok else None for price, ok in zip(prices, feasible_mask)],
        y=[value if not ok else None for value, ok in zip(values, feasible_mask)],
        mode="lines+markers", name=f"{title} (infeasible)", line=dict(color="#8b9098", dash="dot"),
        connectgaps=False,
    ))
    x_min, x_max = min(prices), max(prices)
    if feasible:
        feasible_min, feasible_max = max(x_min, lower), min(x_max, upper)
        if feasible_min <= feasible_max:
            fig.add_vrect(x0=feasible_min, x1=feasible_max,
                          fillcolor="green", opacity=0.08, line_width=0,
                          annotation_text="Feasible interval", annotation_position="top left")
        else:
            fig.add_vrect(x0=x_min, x1=x_max, fillcolor="red", opacity=0.08,
                          line_width=0, annotation_text="No feasible price in plotted range",
                          annotation_position="top left")
        if lower > x_min:
            fig.add_vrect(x0=x_min, x1=min(lower, x_max), fillcolor="red", opacity=0.08,
                          line_width=0, annotation_text="Infeasible", annotation_position="top left")
        if upper < x_max:
            fig.add_vrect(x0=max(upper, x_min), x1=x_max, fillcolor="red", opacity=0.08,
                          line_width=0, annotation_text="Infeasible", annotation_position="top right")
    else:
        fig.add_vrect(x0=x_min, x1=x_max, fillcolor="red", opacity=0.08,
                      line_width=0, annotation_text="No feasible price", annotation_position="top left")

    current_color = "red" if rec["current_price_violations"] else "#555b66"
    fig.add_vline(x=rec["current_price"], line_dash="dash", line_color=current_color,
                  annotation_text="current")
    rec_feasible = rec["status"] != "infeasible_hold" and not rec["constraint_violations"]
    rec_label = "recommended" if rec_feasible else "held (infeasible)"
    fig.add_vline(x=rec["recommended_price"], line_color="green" if rec_feasible else "red",
                  annotation_text=rec_label)
    if ycol == "profit":
        fig.add_trace(go.Scatter(
            x=[rec["current_price"], rec["recommended_price"]],
            y=[rec["expected_profit_current"], rec["expected_profit_recommended"]],
            mode="markers+text", text=["Current profit", "Recommended profit"],
            textposition="top center", name="Current / recommended profit",
            marker=dict(color=["#555b66", "green" if rec_feasible else "red"], size=10),
        ))
    fig.update_layout(
        title=f"{title} - {rec['status'].replace('_', ' ').title()}",
        xaxis_title="Price", yaxis_title=title, height=420, margin=dict(t=55),
    )
    return fig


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
        st.caption(f"Curve source: {rec['curve_source']}. Model estimate under observational data; not causal.")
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
    # if page == "Price comparison":
    #     res = P.batch(category=None, limit=40, constraints=cons, demand_mode=mode)
    #     df = pd.DataFrame(res["results"]).head(25)
    #     fig = go.Figure([go.Bar(name="Current", x=df["product_id"], y=df["current_price"]),
    #                      go.Bar(name="Recommended", x=df["product_id"], y=df["recommended_price"])])
    #     fig.update_layout(barmode="group", height=420)
    #     show_fig(fig)
    #     show_df(df[["product_id", "current_price", "recommended_price", "price_change_pct", "status"]])
    rec = simulate(pid, {}, cons, mode)
    show_rec(rec)
    show_fig(curve_fig(rec, "revenue", "Expected revenue"))
    show_fig(curve_fig(rec, "profit", "Expected profit"))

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
