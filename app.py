import pandas as pd
import plotly.express as px
import streamlit as st
from src.scenario import expected_conversions
st.set_page_config(page_title="AttribuSense", layout="wide")

LABELS = {
    "first_pct": "First-click",
    "last_pct": "Last-click",
    "linear_pct": "Linear",
    "markov_pct": "Markov",
    "shapley_pct": "Shapley",
    "holdout_pct": "Holdout experiment",
    "truth_pct": "True effect",
}

st.title("AttribuSense")
tab_sim, tab_real, tab_budget = st.tabs(
    ["Simulation (known truth)", "Real data (GA4 sample)", "Budget simulator"])

# ---------------------------------------------------------------- simulation
with tab_sim:
    results = pd.read_csv("data/results.csv").set_index("channel")
    methods = [m for m in LABELS if m != "truth_pct"]

    st.caption(
        "Simulated data with known channel effects. Credit is shown as a "
        "share of total, so each method adds up to 100%."
    )

    picked = st.multiselect(
        "Methods to compare",
        options=methods,
        default=["last_pct", "markov_pct", "holdout_pct"],
        format_func=LABELS.get,
    )

    if picked:
        long = (results[picked + ["truth_pct"]]
                .rename(columns=LABELS)
                .reset_index()
                .melt(id_vars="channel", var_name="Method", value_name="Share (%)"))
        fig = px.bar(long, x="channel", y="Share (%)", color="Method", barmode="group")
        fig.update_layout(xaxis_title="Channel")
        st.plotly_chart(fig, width="stretch")
        st.caption("A channel with no bar has 0% share, for example direct under the "
                   "true effect and the holdout.")
    else:
        st.info("Pick at least one method.")

    st.subheader("How far is each method from the truth?")
    errors = pd.DataFrame({
        "Method": [LABELS[m] for m in methods],
        "Mean absolute error (points)": [
            round((results[m] - results["truth_pct"]).abs().mean(), 2) for m in methods
        ],
    }).sort_values("Mean absolute error (points)")
    st.dataframe(errors, hide_index=True)

    st.subheader("Direct: credit vs true effect")
    direct = results.loc["direct", methods]
    st.write(
        f"Direct has a true effect of {results.loc['direct', 'truth_pct']:.0f}%, "
        f"but last-click gives it {direct['last_pct']:.1f}% and Markov "
        f"{direct['markov_pct']:.1f}%."
    )
    st.warning(
        "Limits: these results come from one simulation (seed 42). The true "
        "effects were set by us, and the holdout is one noisy experiment. "
        "Attribution credit is not proof of cause."
    )

# ----------------------------------------------------------------- real data
with tab_real:
    st.caption(
        "Google Merchandise Store sample, Nov 2020 to Jan 2021. There is no "
        "ground truth here, so this page shows how much methods disagree, "
        "not which is correct."
    )

    VERSIONS = {
        "Unknown sessions removed": {
            "file": "data/ga4_drop_methods.csv",
            "conversions": 2799, "multi_channel": 299,
        },
        "Unknown sessions kept as a channel": {
            "file": "data/ga4_unknown_methods.csv",
            "conversions": 3983, "multi_channel": 978,
        },
    }
    choice = st.radio("How to treat sessions with no usable source", list(VERSIONS))
    info = VERSIONS[choice]
    real = pd.read_csv(info["file"]).set_index("channel")

    c1, c2, c3 = st.columns(3)
    c1.metric("Conversions", f"{info['conversions']:,}")
    c2.metric("With 2+ different channels", f"{info['multi_channel']:,}")
    c3.metric("Share of conversions",
              f"{100 * info['multi_channel'] / info['conversions']:.1f}%")

    long = (real.rename(columns=LABELS).reset_index()
            .melt(id_vars="channel", var_name="Method", value_name="Share (%)"))
    fig = px.bar(long, x="channel", y="Share (%)", color="Method", barmode="group")
    fig.update_layout(xaxis_title="Channel")
    st.plotly_chart(fig, width="stretch")

    gap = (real.max(axis=1) - real.min(axis=1)).round(1).rename("Gap (points)")
    st.subheader("Gap between highest and lowest method")
    st.dataframe(gap.reset_index(), hide_index=True)

    st.info(
        "Most conversions involve a single channel, and every method gives "
        "a single-channel journey the same credit, so the methods barely "
        "differ. In the simulation the methods also agreed closely and were "
        "all still wrong, so agreement is not evidence of accuracy."
    )
    st.warning(
        "Limits: less than half of sessions have a usable channel. How "
        "those sessions are treated moves the results far more than the "
        "choice of method. Small gaps may be noise, and no costs are "
        "available, so there is no budget analysis on real data."
    )
    # ------------------------------------------------------------ budget simulator
with tab_budget:
    st.caption(
        "Simulated data only. Costs are invented, and the response curve is "
        "the one built into the simulator. Move spend between paid channels "
        "and compare three views of what happens."
    )

    @st.cache_data
    def load_budget_inputs():
        budget = pd.read_csv("data/budget.csv").set_index("channel")
        exposure = pd.read_csv("data/user_exposure.csv.gz")
        params = pd.read_csv("data/channel_params.csv").set_index("channel")
        return budget, exposure, params["effect"].to_dict()

    budget, exposure, effects = load_budget_inputs()
    paid = list(budget.index)
    spend = budget["spend"]

    keep_total = st.checkbox("Keep total paid spend the same", value=True)
    cols = st.columns(len(paid))
    change = {}
    for col, channel in zip(cols, paid):
        change[channel] = col.slider(
            f"{channel}: change in spend (%)", -100, 200, 0, step=10)

    mult = {c: 1 + change[c] / 100 for c in paid}
    new_spend = {c: spend[c] * mult[c] for c in paid}
    if keep_total and sum(new_spend.values()) > 0:
        factor = spend.sum() / sum(new_spend.values())
        mult = {c: mult[c] * factor for c in paid}
        new_spend = {c: spend[c] * mult[c] for c in paid}

    delta_last = sum((new_spend[c] - spend[c]) / budget.loc[c, "last"] for c in paid)
    delta_true = sum((new_spend[c] - spend[c]) / budget.loc[c, "true"] for c in paid)
    delta_sim = (expected_conversions(exposure, effects, mult)
                 - expected_conversions(exposure, effects, {}))

    plan = pd.DataFrame({
        "Channel": paid,
        "Current spend": [round(spend[c]) for c in paid],
        "New spend": [round(new_spend[c]) for c in paid],
    })
    st.dataframe(plan, hide_index=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Last-click forecast", f"{delta_last:+,.0f} conversions")
    m2.metric("Incremental-cost forecast", f"{delta_true:+,.0f} conversions")
    m3.metric("Simulator response", f"{delta_sim:+,.0f} conversions")

    chart = pd.DataFrame({
        "View": ["Last-click forecast", "Incremental-cost forecast", "Simulator response"],
        "Change in conversions": [delta_last, delta_true, delta_sim],
    })
    st.plotly_chart(px.bar(chart, x="View", y="Change in conversions"), width="stretch")

    if max(mult.values()) > 2:
        st.warning(
            "A channel is above double its current spend. Straight-line "
            "forecasts are least reliable here, because returns shrink as "
            "spend grows."
        )
    st.info(
        "The first two forecasts assume each extra unit of spend buys "
        "conversions at a constant cost. The simulator response does not: "
        "extra touches add less each time."
    )
    st.warning(
        "These are modelled scenarios in a simulation, not proven causal "
        "effects. Costs are invented and the true response curve is known "
        "only because we built it."
    )