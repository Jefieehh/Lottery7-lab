import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="WinGo 30sec Lab", layout="centered")

DATA_PATH = "lottery_data.csv"
COLOR_MAP = {"Red": 0, "Green": 1, "Violet": 2}
INV_COLOR_MAP = {0: "Red", 1: "Green", 2: "Violet"}
DOT_COLOR = {"Red": "#e5484d", "Green": "#16a34a", "Violet": "#7e22ce"}

SEED_ROWS = [
    {"period": 20261223100050666, "number": 2, "size": "Small", "color": "Red"},
    {"period": 20261223100050667, "number": 3, "size": "Small", "color": "Green"},
    {"period": 20261223100050668, "number": 8, "size": "Big", "color": "Red"},
    {"period": 20261223100050669, "number": 5, "size": "Big", "color": "Green"},
    {"period": 20261223100050670, "number": 8, "size": "Big", "color": "Red"},
    {"period": 20261223100050671, "number": 0, "size": "Small", "color": "Violet"},
    {"period": 20261223100050672, "number": 0, "size": "Small", "color": "Violet"},
    {"period": 20261223100050673, "number": 5, "size": "Big", "color": "Green"},
    {"period": 20261223100050674, "number": 3, "size": "Small", "color": "Green"},
    {"period": 20261223100050675, "number": 3, "size": "Small", "color": "Green"},
]

st.markdown(
    """
    <style>
    .wingo-banner {
        background: linear-gradient(90deg, #ff6b6b, #ff8787);
        color: white;
        padding: 16px 20px;
        border-radius: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 14px;
    }
    .timer-box {
        background: #fff;
        color: #111827;
        font-family: monospace;
        font-size: 30px;
        font-weight: 800;
        padding: 6px 14px;
        border-radius: 8px;
        letter-spacing: 3px;
    }
    .pill-row { display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
    .ball {
        width: 30px; height: 30px; border-radius: 50%;
        display: inline-flex; align-items: center; justify-content: center;
        color: #fff; font-weight: 700; font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_fallback_df(min_rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    start_period = 20261223100050676
    nums = rng.integers(0, 10, size=min_rows)
    sizes = np.where(nums >= 5, "Big", "Small")
    colors = np.where(nums == 0, "Violet", np.where(nums % 2 == 0, "Red", "Green"))
    extra = pd.DataFrame(
        {
            "period": np.arange(start_period, start_period + min_rows, dtype=np.int64),
            "number": nums.astype(int),
            "size": sizes,
            "color": colors,
        }
    )
    seed_df = pd.DataFrame(SEED_ROWS)
    df = pd.concat([seed_df, extra], ignore_index=True)
    df["target_size"] = df["size"].map({"Big": 1.0, "Small": 0.0})
    df["target_color"] = df["color"].map(COLOR_MAP)
    return df


@st.cache_data
def load_data(path: str) -> tuple[pd.DataFrame, bool]:
    used_fallback = False
    try:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    except Exception:
        return make_fallback_df(200), True

    if df is None or df.empty:
        return make_fallback_df(200), True

    df["period"] = pd.to_numeric(df.get("period"), errors="coerce")
    df["number"] = pd.to_numeric(df.get("number"), errors="coerce")
    df["target_size"] = df.get("size", pd.Series(dtype=str)).astype(str).str.strip().map({"Big": 1.0, "Small": 0.0})
    df["target_color"] = df.get("color", pd.Series(dtype=str)).astype(str).str.strip().map(COLOR_MAP)
    df = df.dropna(subset=["period", "number", "target_size", "target_color"]).reset_index(drop=True)

    if len(df) < 30:
        return make_fallback_df(200), True

    df["period"] = df["period"].astype(np.int64)
    df["number"] = df["number"].astype(int)
    return df, used_fallback


def build_features(df: pd.DataFrame, lags: int = 5):
    work = df.copy()
    for i in range(1, lags + 1):
        work[f"prev_size_{i}"] = work["target_size"].shift(i)
        work[f"prev_num_{i}"] = work["number"].shift(i)
        work[f"prev_color_{i}"] = work["target_color"].shift(i)
    work[f"big_count_last_{lags}"] = work["target_size"].shift(1).rolling(lags).sum()
    work = work.dropna().reset_index(drop=True)
    feat_cols = [c for c in work.columns if c.startswith(("prev_", "big_count_"))]
    return work, feat_cols


def train_size_model(X_train, y_train, X_test, y_test, feat_cols):
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feat_cols)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feat_cols)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 3,
        "eta": 0.05,
        "seed": 42,
    }
    booster = xgb.train(params, dtrain, num_boost_round=100)
    probs = booster.predict(dtest)
    preds = (probs >= 0.5).astype(np.float32)
    acc = float(np.mean(preds == y_test))
    eps = 1e-15
    p_clip = np.clip(probs, eps, 1 - eps)
    logloss = float(-np.mean(y_test * np.log(p_clip) + (1 - y_test) * np.log(1 - p_clip)))
    return booster, acc, logloss


def train_color_model(X_train, y_train, X_test, y_test, feat_cols):
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feat_cols)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feat_cols)
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "max_depth": 3,
        "eta": 0.05,
        "seed": 42,
    }
    booster = xgb.train(params, dtrain, num_boost_round=100)
    probs = booster.predict(dtest)
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y_test))
    return booster, acc


def simulate_next_round(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    next_period = int(df["period"].iloc[-1]) + 1
    num = int(rng.integers(0, 10))
    size = "Big" if num >= 5 else "Small"
    color = "Violet" if num == 0 else ("Red" if num % 2 == 0 else "Green")
    return pd.DataFrame(
        [
            {
                "period": next_period,
                "number": num,
                "size": size,
                "color": color,
                "target_size": 1.0 if size == "Big" else 0.0,
                "target_color": COLOR_MAP[color],
            }
        ]
    )


raw_df, used_fallback = load_data(DATA_PATH)
if used_fallback:
    st.info("Using built-in 210-row sample history because lottery_data.csv was missing, broken, or had <30 rows.")

if "history_df" not in st.session_state:
    st.session_state.history_df = raw_df.copy()
if "sim_counter" not in st.session_state:
    st.session_state.sim_counter = 1000

st.sidebar.header("WinGo 30sec Controls")
live_timer = st.sidebar.checkbox("Live 30s Countdown", value=True)
auto_sim_on_rollover = st.sidebar.checkbox("Auto-Simulate on 30s Rollover (Demo)", value=True)
clock_offset = st.sidebar.slider("30s Clock Offset (sec)", 0, 29, 0)
lags = st.sidebar.slider("Lag Window", 3, 10, 5)
train_ratio = st.sidebar.slider("Train Split", 0.6, 0.9, 0.8, step=0.05)
enable_color = st.sidebar.checkbox("Show Color Prediction (Optional)", value=True)

if st.sidebar.button("Reset History to Sample"):
    st.session_state.history_df = make_fallback_df(200)
    st.rerun()

shifted_now = int(time.time()) + clock_offset
slot_id = shifted_now // 30
now_sec = shifted_now % 30
remaining = 30 - now_sec
if remaining == 30:
    remaining = 0

if "last_slot_id" not in st.session_state:
    st.session_state.last_slot_id = slot_id
    st.session_state.slot_logged = True
elif slot_id != st.session_state.last_slot_id:
    missed_slots = max(1, slot_id - st.session_state.last_slot_id)
    st.session_state.last_slot_id = slot_id
    if auto_sim_on_rollover:
        for _ in range(min(missed_slots, 3)):
            st.session_state.sim_counter += 1
            sim_row = simulate_next_round(st.session_state.history_df, st.session_state.sim_counter)
            st.session_state.history_df = pd.concat(
                [st.session_state.history_df, sim_row], ignore_index=True
            )
        st.session_state.slot_logged = True
    else:
        st.session_state.slot_logged = False

df_current = st.session_state.history_df
last_period = int(df_current["period"].iloc[-1])
next_period = last_period + 1

last5 = df_current.tail(5)
balls_html = "".join(
    f"<span class='ball' style='background:{DOT_COLOR.get(str(r.color), '#475569')}'>{int(r.number)}</span>"
    for r in last5.itertuples()
)

st.markdown(
    f"""
    <div class="wingo-banner">
        <div>
            <div style="font-size:13px;opacity:0.9;">WinGo 30sec • Next Period: <b>{next_period}</b></div>
            <div class="pill-row">{balls_html}</div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:12px;opacity:0.9;">Time remaining</div>
            <div class="timer-box">00:{remaining:02d}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if auto_sim_on_rollover:
    st.caption("Demo mode: every 30s rollover appends a simulated round so BIG/SMALL updates automatically (not a real RNG prediction).")
elif not st.session_state.slot_logged:
    st.warning("New 30s slot started — log the latest round below so features update for the next prediction.")

feat_df, feat_cols = build_features(df_current, lags=lags)
split = int(len(feat_df) * train_ratio)
X = feat_df[feat_cols].to_numpy(dtype=np.float32)
y_size = feat_df["target_size"].to_numpy(dtype=np.float32)
y_color = feat_df["target_color"].to_numpy(dtype=np.int32)

X_train, X_test = X[:split], X[split:]
y_size_train, y_size_test = y_size[:split], y_size[split:]

size_booster, size_acc, size_logloss = train_size_model(
    X_train, y_size_train, X_test, y_size_test, feat_cols
)

latest_X = feat_df[feat_cols].iloc[[-1]].to_numpy(dtype=np.float32)
big_prob = float(size_booster.predict(xgb.DMatrix(latest_X, feature_names=feat_cols))[0])
pred_size = "BIG" if big_prob >= 0.5 else "SMALL"
conf = big_prob if pred_size == "BIG" else (1.0 - big_prob)

c1, c2, c3 = st.columns(3)
c1.metric("Prediction (Main)", pred_size, f"{conf * 100:.1f}% prob")
c2.metric("Test Accuracy (Big/Small)", f"{size_acc * 100:.2f}%")
c3.metric("Test Log-Loss", f"{size_logloss:.4f}", delta=f"{0.6931 - size_logloss:+.4f} vs 0.6931")

if enable_color:
    y_color_train, y_color_test = y_color[:split], y_color[split:]
    color_booster, color_acc = train_color_model(
        X_train, y_color_train, X_test, y_color_test, feat_cols
    )
    color_probs = color_booster.predict(xgb.DMatrix(latest_X, feature_names=feat_cols))[0]
    best_idx = int(np.argmax(color_probs))
    st.subheader("Optional Color Prediction")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Color", INV_COLOR_MAP[best_idx], f"{color_probs[best_idx] * 100:.1f}%")
    k2.metric("Red", f"{color_probs[0] * 100:.1f}%")
    k3.metric("Green", f"{color_probs[1] * 100:.1f}%")
    k4.metric("Violet", f"{color_probs[2] * 100:.1f}%")
    st.caption(f"Color Test Accuracy (3-class baseline ~33.3%): {color_acc * 100:.2f}%")

with st.form("add_round_form", clear_on_submit=True):
    st.subheader("Log Latest 30s Result (Updates Next Prediction)")
    f1, f2, f3, f4 = st.columns(4)
    new_period_str = f1.text_input("Period", value=str(next_period))
    new_number = f2.number_input("Number (0-9)", min_value=0, max_value=9, value=3, step=1)
    new_size = f3.selectbox("Big / Small", ["Small", "Big"], index=0 if new_number < 5 else 1)
    new_color = f4.selectbox("Color", ["Green", "Red", "Violet"])
    submitted = st.form_submit_button("Save & Recalculate")

if submitted:
    digits = "".join(ch for ch in new_period_str if ch.isdigit())
    clean_period = int(digits) if digits else next_period
    new_row = pd.DataFrame(
        [
            {
                "period": clean_period,
                "number": int(new_number),
                "size": new_size,
                "color": new_color,
                "target_size": 1.0 if new_size == "Big" else 0.0,
                "target_color": COLOR_MAP[new_color],
            }
        ]
    )
    st.session_state.history_df = pd.concat([df_current, new_row], ignore_index=True)
    try:
        st.session_state.history_df[["period", "number", "size", "color"]].to_csv(DATA_PATH, index=False)
    except Exception:
        pass
    st.session_state.slot_logged = True
    st.rerun()

recent = df_current.tail(60)
fig = go.Figure(go.Scatter(x=recent["period"].astype(str), y=recent["number"], mode="lines+markers"))
fig.update_layout(template="plotly_dark", height=280, margin=dict(l=20, r=20, t=25, b=20))
st.plotly_chart(fig, use_container_width=True)

st.dataframe(df_current[["period", "number", "size", "color"]].tail(15).iloc[::-1], use_container_width=True)

if live_timer:
    time.sleep(1)
    st.rerun()