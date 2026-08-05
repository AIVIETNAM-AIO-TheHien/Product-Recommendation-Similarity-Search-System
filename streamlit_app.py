"""Interactive, evidence-backed demo for the recommender optimization work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.segmentation import (
    dat_ten_nhom,
    phan_nhom,
    tao_dac_trung_nguoi_dung,
)
from src.data.fake_data import make_fake_data
from src.data.loader import load_processed
from src.demo.dashboard_data import (
    DashboardBundle,
    DashboardDataError,
    best_fold_frame,
    load_dashboard_bundle,
    recommendation_frame,
)
from src.evaluate.temporal_cv import (
    make_expanding_window_folds,
    make_global_temporal_blocks,
)
from src.recommend.knn import KNNRecommender


PROJECT_ROOT = Path(__file__).resolve().parent
PAGE_LABELS = {
    "overview": "Tổng quan",
    "optuna": "Optuna 30",
    "evaluation": "Đánh giá",
    "lab": "Lab trực tiếp",
}
METRIC_LABELS = {
    "objective": "CV Precision@10",
    "mean_recall": "CV Recall@10",
    "mean_hitrate": "CV HitRate@10",
    "mean_coverage": "CV Coverage",
}
LOCKED_METRICS = {
    "precision@10": "Precision@10",
    "recall@10": "Recall@10",
    "hitrate@10": "HitRate@10",
    "coverage": "Coverage",
}


st.set_page_config(
    page_title="KNN Optimization Lab",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


APP_CSS = """
<style>
    #MainMenu, footer {visibility: hidden;}
    [data-testid="stHeader"] {background: rgba(7, 17, 31, 0.75);}
    .block-container {
        max-width: 1440px;
        padding-top: 1.35rem;
        padding-bottom: 3rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.2rem;
        border: 1px solid rgba(45, 212, 191, 0.25);
        border-radius: 24px;
        background:
            radial-gradient(circle at 88% 15%, rgba(56, 189, 248, 0.18), transparent 32%),
            radial-gradient(circle at 8% 85%, rgba(45, 212, 191, 0.18), transparent 28%),
            linear-gradient(135deg, #0D1B2F 0%, #0A1424 58%, #10233A 100%);
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.22);
        margin-bottom: 1rem;
    }
    .eyebrow {
        color: #5EEAD4;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }
    .hero h1 {
        color: #F8FAFC;
        font-size: clamp(2rem, 4vw, 3.35rem);
        line-height: 1.03;
        margin: 0 0 0.7rem;
        letter-spacing: -0.045em;
    }
    .hero p {
        color: #B8C7D9;
        font-size: 1.02rem;
        max-width: 820px;
        margin: 0;
        line-height: 1.65;
    }
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-top: 1.15rem;
        padding: 0.42rem 0.72rem;
        border-radius: 999px;
        background: rgba(45, 212, 191, 0.11);
        color: #99F6E4;
        border: 1px solid rgba(45, 212, 191, 0.25);
        font-size: 0.82rem;
        font-weight: 700;
    }
    .status-dot {
        width: 0.55rem;
        height: 0.55rem;
        border-radius: 50%;
        background: #2DD4BF;
        box-shadow: 0 0 16px rgba(45, 212, 191, 0.9);
    }
    .metric-card {
        min-height: 128px;
        padding: 1rem 1.05rem;
        border-radius: 18px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        background: linear-gradient(145deg, rgba(16,29,49,.96), rgba(12,24,41,.96));
        box-shadow: 0 12px 32px rgba(0,0,0,.14);
    }
    .metric-label {
        color: #8FA4BC;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .metric-value {
        color: #F8FAFC;
        font-size: 1.72rem;
        line-height: 1.1;
        font-weight: 800;
        margin-top: .48rem;
        letter-spacing: -.035em;
    }
    .metric-caption {
        color: #AFC0D3;
        font-size: .78rem;
        margin-top: .38rem;
        line-height: 1.4;
    }
    .section-kicker {
        color: #5EEAD4;
        font-size: .74rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .2rem;
    }
    .section-title {
        color: #F8FAFC;
        font-size: 1.62rem;
        font-weight: 800;
        letter-spacing: -.025em;
        margin-bottom: .35rem;
    }
    .section-copy {
        color: #9DB0C6;
        line-height: 1.6;
        margin-bottom: 1rem;
    }
    .chip-wrap {display:flex; flex-wrap:wrap; gap:.48rem; margin:.65rem 0 1rem;}
    .chip {
        display:inline-flex;
        gap:.35rem;
        padding:.38rem .62rem;
        border-radius:999px;
        color:#CFFAFE;
        background:rgba(6,182,212,.10);
        border:1px solid rgba(34,211,238,.2);
        font-size:.78rem;
        font-weight:700;
    }
    .chip b {color:#FFFFFF;}
    .flow-grid {
        display:grid;
        grid-template-columns:repeat(4,minmax(0,1fr));
        gap:.75rem;
        margin: .8rem 0 1.15rem;
    }
    .flow-step {
        padding:1rem;
        border-radius:16px;
        background:rgba(16,29,49,.78);
        border:1px solid rgba(148,163,184,.14);
    }
    .flow-number {
        color:#2DD4BF;
        font-size:.73rem;
        font-weight:900;
        letter-spacing:.08em;
    }
    .flow-title {color:#F8FAFC;font-weight:800;margin:.35rem 0 .25rem;}
    .flow-copy {color:#91A5BD;font-size:.79rem;line-height:1.45;}
    .notice {
        padding: .9rem 1rem;
        border-radius: 15px;
        margin: .65rem 0 1rem;
        line-height: 1.55;
        font-size: .9rem;
    }
    .notice-info {
        background: rgba(14, 165, 233, .09);
        border: 1px solid rgba(56, 189, 248, .22);
        color: #BAE6FD;
    }
    .notice-warn {
        background: rgba(245, 158, 11, .09);
        border: 1px solid rgba(251, 191, 36, .25);
        color: #FDE68A;
    }
    .notice-danger {
        background: rgba(244, 63, 94, .09);
        border: 1px solid rgba(251, 113, 133, .24);
        color: #FECDD3;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 12px;
        min-height: 2.7rem;
        font-weight: 750;
        border: 1px solid rgba(148,163,184,.20);
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(148,163,184,.14);
        border-radius: 14px;
        overflow: hidden;
    }
    @media (max-width: 900px) {
        .flow-grid {grid-template-columns:1fr 1fr;}
        .hero {padding:1.5rem;}
    }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_bundle(root: str) -> DashboardBundle:
    return load_dashboard_bundle(root)


@st.cache_resource(show_spinner=False)
def load_demo_context(root: str):
    """Load B1-B4 and mappings without opening the B5 evaluation."""

    X, T, maps, items = load_processed(Path(root) / "data" / "processed")
    blocks = make_global_temporal_blocks(X, T, n_blocks=5)
    _, X_dev, _ = make_expanding_window_folds(blocks)
    counts = np.diff(X_dev.indptr)
    return X_dev, maps, items, counts


@st.cache_resource(show_spinner=False)
def load_demo_recommender(root: str, params_key: tuple[Any, ...]):
    X_dev, _, _, _ = load_demo_context(root)
    mode, metric, norm, k, shrinkage, transform = params_key
    model = KNNRecommender(
        mode=mode,
        metric=metric,
        norm=norm,
        k=int(k),
        shrinkage=float(shrinkage),
        similarity_transform=transform,
    ).fit(X_dev)
    return model


@st.cache_data(show_spinner=False)
def run_kmeans_demo(n_users: int, k: int, seed: int):
    X, _, _, _ = make_fake_data(
        n_users=n_users,
        n_items=80,
        seed=seed,
    )
    features, feature_names = tao_dac_trung_nguoi_dung(X)
    labels, summary = phan_nhom(X, k=k, seed=seed)
    named_summary = dat_ten_nhom(summary)
    users = pd.DataFrame(features, columns=feature_names)
    users["nhom"] = labels
    name_map = named_summary.set_index("nhom")["ten_nhom"].to_dict()
    users["ten_nhom"] = users["nhom"].map(name_map)
    return users, named_summary


def _set_page(page: str) -> None:
    st.session_state["page"] = page


def _set_eval_view(view: str) -> None:
    st.session_state["eval_view"] = view


def metric_card(
    label: str,
    value: str,
    caption: str,
) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="section-kicker">{kicker}</div>
        <div class="section-title">{title}</div>
        <div class="section-copy">{copy}</div>
        """,
        unsafe_allow_html=True,
    )


def notice(copy: str, tone: str = "info") -> None:
    st.markdown(
        f'<div class="notice notice-{tone}">{copy}</div>',
        unsafe_allow_html=True,
    )


def parameter_chips(params: dict[str, Any]) -> None:
    labels = {
        "mode": "Mode",
        "metric": "Metric",
        "norm": "Norm",
        "k": "k",
        "shrinkage": "Shrinkage",
        "similarity_transform": "Transform",
    }
    chips = "".join(
        f'<span class="chip">{labels[key]} <b>{params[key]}</b></span>'
        for key in labels
        if key in params
    )
    st.markdown(f'<div class="chip-wrap">{chips}</div>', unsafe_allow_html=True)


def nav_bar() -> None:
    current = st.session_state.get("page", "overview")
    columns = st.columns(len(PAGE_LABELS))
    for column, (key, label) in zip(columns, PAGE_LABELS.items()):
        column.button(
            label,
            key=f"nav_{key}",
            type="primary" if key == current else "secondary",
            use_container_width=True,
            on_click=_set_page,
            args=(key,),
        )


def chart_style(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeOpacity=0)
        .configure_axis(
            gridColor="#23354C",
            domainColor="#3B4C62",
            labelColor="#AFC0D3",
            titleColor="#D8E3EF",
            tickColor="#3B4C62",
        )
        .configure_legend(
            labelColor="#AFC0D3",
            titleColor="#D8E3EF",
        )
        .properties(background="transparent")
    )


def render_overview(bundle: DashboardBundle) -> None:
    metadata = bundle.metadata
    section_header(
        "01 · Bức tranh tổng thể",
        "Hệ thống gợi ý sản phẩm bằng KNN",
        "Khám phá quá trình tối ưu, kết quả đánh giá và thử gợi ý trực tiếp.",
    )

    metrics = st.columns(5)
    with metrics[0]:
        metric_card(
            "Người dùng",
            f"{int(metadata['n_users']):,}",
            "Online Retail sau tiền xử lý",
        )
    with metrics[1]:
        metric_card(
            "Sản phẩm",
            f"{int(metadata['n_items']):,}",
            "StockCode trong ma trận",
        )
    with metrics[2]:
        metric_card(
            "Tương tác",
            f"{int(metadata['n_interactions']):,}",
            "Implicit binary feedback",
        )
    with metrics[3]:
        metric_card(
            "Study",
            "30 / 30",
            f"{int(metadata['unique_configurations'])} cấu hình duy nhất",
        )
    with metrics[4]:
        metric_card(
            "Best CV P@10",
            f"{float(metadata['best_cv_precision']):.5f}",
            f"Best trial #{int(metadata['best_trial'])}",
        )

    st.markdown("")
    parameter_chips(bundle.best_params)
    st.markdown(
        """
        <div class="flow-grid">
          <div class="flow-step">
            <div class="flow-number">BƯỚC 01</div>
            <div class="flow-title">Chia theo thời gian</div>
            <div class="flow-copy">5 block toàn cục; timestamp bằng nhau không bị cắt đôi.</div>
          </div>
          <div class="flow-step">
            <div class="flow-number">BƯỚC 02</div>
            <div class="flow-title">3 expanding folds</div>
            <div class="flow-copy">B1→B2, B1+B2→B3, B1+B2+B3→B4.</div>
          </div>
          <div class="flow-step">
            <div class="flow-number">BƯỚC 03</div>
            <div class="flow-title">Optuna 30 trials</div>
            <div class="flow-copy">Chọn cấu hình bằng mean CV Precision@10.</div>
          </div>
          <div class="flow-step">
            <div class="flow-number">BƯỚC 04</div>
            <div class="flow-title">Đánh giá trên B5</div>
            <div class="flow-copy">So sánh KNN với Popularity và Random trên cùng tập test.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    actions = st.columns([1, 1, 2])
    actions[0].button(
        "Khám phá trials",
        use_container_width=True,
        on_click=_set_page,
        args=("optuna",),
    )
    actions[1].button(
        "Xem đánh giá",
        use_container_width=True,
        on_click=_set_page,
        args=("evaluation",),
    )


def render_optuna(bundle: DashboardBundle) -> None:
    section_header(
        "02 · Search explorer",
        "Mổ xẻ 30 Optuna trials",
        "Lọc theo mode và metric, theo dõi best-so-far và xem các cấu hình nổi bật.",
    )
    trials = bundle.trials[bundle.trials["state"] == "COMPLETE"].copy()

    f1, f2, f3 = st.columns([1, 1, 1.1])
    selected_modes = f1.multiselect(
        "Mode",
        sorted(trials["mode"].dropna().unique()),
        default=sorted(trials["mode"].dropna().unique()),
    )
    selected_metrics = f2.multiselect(
        "Metric",
        sorted(trials["metric"].dropna().unique()),
        default=sorted(trials["metric"].dropna().unique()),
    )
    selected_measure = f3.selectbox(
        "Chỉ số hiển thị",
        list(METRIC_LABELS),
        format_func=lambda key: METRIC_LABELS[key],
    )

    filtered = trials[
        trials["mode"].isin(selected_modes)
        & trials["metric"].isin(selected_metrics)
    ].copy()
    if filtered.empty:
        st.warning("Không có trial phù hợp bộ lọc hiện tại.")
        return

    filtered = filtered.sort_values("trial")
    filtered["best_so_far"] = filtered[selected_measure].cummax()
    base = alt.Chart(filtered).encode(
        x=alt.X("trial:Q", title="Trial"),
        tooltip=[
            "trial:Q",
            "mode:N",
            "metric:N",
            "neighbors:Q",
            "shrinkage:Q",
            alt.Tooltip(f"{selected_measure}:Q", format=".6f"),
        ],
    )
    points = base.mark_circle(size=72, opacity=0.78).encode(
        y=alt.Y(
            f"{selected_measure}:Q",
            title=METRIC_LABELS[selected_measure],
            scale=alt.Scale(zero=False),
        ),
        color=alt.Color(
            "metric:N",
            scale=alt.Scale(
                domain=["cosine", "euclidean", "manhattan"],
                range=["#2DD4BF", "#38BDF8", "#F59E0B"],
            ),
        ),
        shape="mode:N",
    )
    best_line = base.mark_line(
        color="#F8FAFC",
        strokeDash=[5, 4],
        strokeWidth=2,
    ).encode(y="best_so_far:Q")

    left, right = st.columns([1.45, 1])
    with left:
        st.altair_chart(
            chart_style((points + best_line).properties(height=360)),
            use_container_width=True,
        )
    with right:
        scatter = (
            alt.Chart(filtered)
            .mark_circle(size=105, opacity=0.82)
            .encode(
                x=alt.X(
                    "duration_seconds:Q",
                    title="Thời gian trial (giây)",
                ),
                y=alt.Y(
                    f"{selected_measure}:Q",
                    title=METRIC_LABELS[selected_measure],
                    scale=alt.Scale(zero=False),
                ),
                color=alt.Color(
                    "mode:N",
                    scale=alt.Scale(
                        domain=["item_based", "user_based"],
                        range=["#2DD4BF", "#A78BFA"],
                    ),
                ),
                tooltip=[
                    "trial:Q",
                    "mode:N",
                    "metric:N",
                    "neighbors:Q",
                    "shrinkage:Q",
                    alt.Tooltip(f"{selected_measure}:Q", format=".6f"),
                    alt.Tooltip("duration_seconds:Q", format=".2f"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(chart_style(scatter), use_container_width=True)

    section_header(
        "Leaderboard",
        "Top cấu hình theo bộ lọc",
        "Bảng chỉ chứa validation metrics; không trộn với locked-test.",
    )
    top = filtered.nlargest(10, selected_measure)[
        [
            "trial",
            "mode",
            "metric",
            "norm",
            "neighbors",
            "shrinkage",
            selected_measure,
            "duration_seconds",
        ]
    ].copy()
    top = top.rename(
        columns={
            "trial": "Trial",
            "mode": "Mode",
            "metric": "Metric",
            "norm": "Norm",
            "neighbors": "k",
            "shrinkage": "Shrinkage",
            selected_measure: METRIC_LABELS[selected_measure],
            "duration_seconds": "Giây",
        }
    )
    st.dataframe(
        top.style.format(
            {
                METRIC_LABELS[selected_measure]: "{:.6f}",
                "Giây": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Tải CSV 30 trials",
        data=bundle.trials.to_csv(index=False).encode("utf-8"),
        file_name="optuna_30_cv_trials.csv",
        mime="text/csv",
    )


def render_temporal_view(bundle: DashboardBundle) -> None:
    section_header(
        "Temporal protocol",
        "5 block thời gian và 3 expanding folds",
        "Mỗi fold học từ quá khứ và validation ở block thời gian kế tiếp.",
    )
    blocks = bundle.blocks.copy()
    blocks["role"] = np.where(
        blocks["block"] == "B5",
        "Locked test",
        "Development",
    )
    bar = (
        alt.Chart(blocks)
        .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7)
        .encode(
            x=alt.X("block:N", title=None, sort=None),
            y=alt.Y("interactions:Q", title="Tương tác"),
            color=alt.Color(
                "role:N",
                scale=alt.Scale(
                    domain=["Development", "Locked test"],
                    range=["#2DD4BF", "#FB7185"],
                ),
            ),
            tooltip=[
                "block:N",
                "role:N",
                "interactions:Q",
                "users:Q",
                "start:N",
                "end:N",
            ],
        )
        .properties(height=310)
    )

    warm_cold = blocks.melt(
        id_vars=["block"],
        value_vars=["n_users_warm", "n_users_cold"],
        var_name="user_type",
        value_name="users_count",
    )
    warm_cold["user_type"] = warm_cold["user_type"].map(
        {
            "n_users_warm": "Warm",
            "n_users_cold": "Cold",
        }
    )
    stack = (
        alt.Chart(warm_cold)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("block:N", title=None, sort=None),
            y=alt.Y("users_count:Q", title="Người dùng"),
            color=alt.Color(
                "user_type:N",
                scale=alt.Scale(
                    domain=["Warm", "Cold"],
                    range=["#38BDF8", "#F59E0B"],
                ),
            ),
            tooltip=["block:N", "user_type:N", "users_count:Q"],
        )
        .properties(height=310)
    )
    left, right = st.columns(2)
    left.altair_chart(chart_style(bar), use_container_width=True)
    right.altair_chart(chart_style(stack), use_container_width=True)

    fold_choice = st.radio(
        "Chọn fold để giải thích",
        [1, 2, 3],
        horizontal=True,
        format_func=lambda number: f"Fold {number}",
    )
    fold_roles = {
        1: ("B1", "B2"),
        2: ("B1+B2", "B3"),
        3: ("B1+B2+B3", "B4"),
    }
    train_blocks, validation_block = fold_roles[fold_choice]
    notice(
        f"<b>Fold {fold_choice}:</b> Train = {train_blocks} · "
        f"Validation = {validation_block} · B5 = locked.",
        "info",
    )

    best_folds = best_fold_frame(bundle)
    fold_line = (
        alt.Chart(best_folds)
        .mark_line(point=alt.OverlayMarkDef(size=110), strokeWidth=3)
        .encode(
            x=alt.X("fold:O", title="Fold"),
            y=alt.Y(
                "precision:Q",
                title="Precision@10",
                scale=alt.Scale(zero=False),
            ),
            color=alt.value("#2DD4BF"),
            tooltip=[
                "fold:O",
                alt.Tooltip("precision:Q", format=".6f"),
                alt.Tooltip("recall:Q", format=".6f"),
                alt.Tooltip("hitrate:Q", format=".6f"),
                alt.Tooltip("coverage:Q", format=".6f"),
            ],
        )
        .properties(height=290)
    )
    st.altair_chart(chart_style(fold_line), use_container_width=True)
    fold_precision = " → ".join(
        f"{value:.4f}" for value in best_folds["precision"]
    )
    notice(
        f"Precision theo ba fold: {fold_precision}.",
        "warn",
    )


def _friendly_model_name(value: str) -> str:
    if value.startswith("KNN("):
        return "KNN 30-trial"
    if value.startswith("Popularity"):
        return "Popularity"
    if value.startswith("Random"):
        return "Random"
    return value


def render_locked_view(bundle: DashboardBundle) -> None:
    section_header(
        "Kết quả test",
        "Hiệu quả trên block thời gian B5",
        "So sánh KNN 30-trial với Popularity và Random trên cùng dữ liệu.",
    )
    frame = bundle.locked_test.copy()
    frame["model"] = frame["recommender"].map(_friendly_model_name)
    metric = st.radio(
        "Chọn metric",
        list(LOCKED_METRICS),
        horizontal=True,
        format_func=lambda key: LOCKED_METRICS[key],
    )

    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("model:N", title=None, sort=None),
            y=alt.Y(
                f"{metric}:Q",
                title=LOCKED_METRICS[metric],
                axis=alt.Axis(format=".3f"),
            ),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=["Random", "Popularity", "KNN 30-trial"],
                    range=["#64748B", "#F59E0B", "#38BDF8"],
                ),
                legend=None,
            ),
            tooltip=[
                "model:N",
                alt.Tooltip(f"{metric}:Q", format=".6f"),
                "n_users_danh_gia:Q",
            ],
        )
        .properties(height=330)
    )
    st.altair_chart(chart_style(chart), use_container_width=True)

    popularity = frame[frame["model"] == "Popularity"].iloc[0]
    knn = frame[frame["model"] == "KNN 30-trial"].iloc[0]
    deltas = st.columns(3)
    precision_delta = knn["precision@10"] / popularity["precision@10"] - 1
    recall_delta = knn["recall@10"] / popularity["recall@10"] - 1
    coverage_ratio = knn["coverage"] / popularity["coverage"]
    with deltas[0]:
        metric_card(
            "Precision delta",
            f"{precision_delta:+.1%}",
            "KNN thấp hơn Popularity",
        )
    with deltas[1]:
        metric_card(
            "Recall delta",
            f"{recall_delta:+.1%}",
            "KNN bắt được nhiều item đúng hơn",
        )
    with deltas[2]:
        metric_card(
            "Coverage",
            f"{coverage_ratio:.1f}×",
            "Độ phủ catalog so với Popularity",
        )


def render_grid_view(bundle: DashboardBundle) -> None:
    section_header(
        "So sánh phương pháp tối ưu",
        "Grid Search và Optuna",
        "Đối chiếu điểm CV tốt nhất, số lượt fit và thời gian tìm kiếm.",
    )
    frame = bundle.grid_comparison.copy()
    labels = {
        "legacy_grid_20": "Legacy grid 20",
        "optuna_first_20": "Optuna first 20",
        "optuna_all_30": "Optuna all 30",
    }
    frame["label"] = frame["method"].map(labels).fillna(frame["method"])
    order = list(labels.values())
    frame["label"] = pd.Categorical(
        frame["label"],
        categories=order,
        ordered=True,
    )
    frame = frame.sort_values("label").reset_index(drop=True)

    cards = st.columns(len(frame))
    for column, (_, row) in zip(cards, frame.iterrows()):
        with column:
            metric_card(
                str(row["label"]),
                f"{row['best_cv_precision']:.5f}",
                f"{row['search_seconds']:.1f}s · {int(row['cv_fits'])} CV fits",
            )

    st.markdown("")
    left, right = st.columns(2)
    cv_bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7)
        .encode(
            x=alt.X("label:N", title=None, sort=order),
            y=alt.Y(
                "best_cv_precision:Q",
                title="Best CV Precision@10",
                scale=alt.Scale(domain=[0, 0.07]),
            ),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    range=["#F59E0B", "#2DD4BF", "#38BDF8"],
                ),
                legend=None,
            ),
            tooltip=[
                "label:N",
                "scheduled_evaluations:Q",
                "unique_configurations:Q",
                alt.Tooltip("best_cv_precision:Q", format=".6f"),
            ],
        )
        .properties(height=320)
    )
    cv_labels = cv_bars.mark_text(
        dy=-10,
        color="#F8FAFC",
        fontWeight=700,
    ).encode(text=alt.Text("best_cv_precision:Q", format=".4f"))
    time_bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7)
        .encode(
            x=alt.X("label:N", title=None, sort=order),
            y=alt.Y(
                "search_seconds:Q",
                title="Search time (giây)",
                scale=alt.Scale(zero=True),
            ),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    range=["#F59E0B", "#2DD4BF", "#38BDF8"],
                ),
                legend=None,
            ),
            tooltip=[
                "label:N",
                alt.Tooltip("search_seconds:Q", format=".1f"),
                "cv_fits:Q",
            ],
        )
        .properties(height=320)
    )
    time_labels = time_bars.mark_text(
        dy=-10,
        color="#F8FAFC",
        fontWeight=700,
    ).encode(text=alt.Text("search_seconds:Q", format=".0f"))
    left.altair_chart(
        chart_style(cv_bars + cv_labels),
        use_container_width=True,
    )
    right.altair_chart(
        chart_style(time_bars + time_labels),
        use_container_width=True,
    )
    display = frame[
        [
            "label",
            "scheduled_evaluations",
            "unique_configurations",
            "cv_fits",
            "best_cv_precision",
            "search_seconds",
        ]
    ].rename(
        columns={
            "label": "Phương pháp",
            "scheduled_evaluations": "Lượt đánh giá",
            "unique_configurations": "Cấu hình duy nhất",
            "cv_fits": "CV fits",
            "best_cv_precision": "Best CV P@10",
            "search_seconds": "Thời gian (giây)",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Best CV P@10": "{:.6f}",
                "Thời gian (giây)": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_evaluation(bundle: DashboardBundle) -> None:
    if "eval_view" not in st.session_state:
        st.session_state["eval_view"] = "temporal"
    controls = st.columns(3)
    options = [
        ("temporal", "Temporal CV"),
        ("locked", "Locked test 30"),
        ("grid", "Grid vs Optuna"),
    ]
    for column, (key, label) in zip(controls, options):
        column.button(
            label,
            type="primary"
            if st.session_state["eval_view"] == key
            else "secondary",
            use_container_width=True,
            on_click=_set_eval_view,
            args=(key,),
        )
    st.markdown("")
    if st.session_state["eval_view"] == "temporal":
        render_temporal_view(bundle)
    elif st.session_state["eval_view"] == "locked":
        render_locked_view(bundle)
    else:
        render_grid_view(bundle)


def render_recommendation_lab(bundle: DashboardBundle) -> None:
    section_header(
        "KNN live inference",
        "Tạo gợi ý từ model 30-trial",
        "Chọn một khách hàng và số lượng sản phẩm muốn gợi ý.",
    )
    processed_dir = PROJECT_ROOT / "data" / "processed"
    required = [
        processed_dir / "user_item_matrix.npz",
        processed_dir / "timestamps.npz",
        processed_dir / "mappings.pkl",
        processed_dir / "items.csv",
    ]
    if not all(path.is_file() for path in required):
        notice(
            "Thiếu data/processed nên lab inference được tắt. Các trang report "
            "vẫn hoạt động vì chỉ đọc artifact đã commit.",
            "warn",
        )
        return

    try:
        X_dev, maps, _, counts = load_demo_context(str(PROJECT_ROOT))
    except Exception as exc:  # UI boundary: surface a friendly diagnostic.
        st.error(f"Không tải được processed data: {exc}")
        return

    active = np.argsort(-counts)
    candidate_indices = [
        int(index)
        for index in active
        if counts[index] > 0
    ][:50]
    idx2user = maps["idx2user"]
    sample_ids = [int(idx2user[index]) for index in candidate_indices]
    if "demo_customer" not in st.session_state:
        st.session_state["demo_customer"] = sample_ids[0]
    if "demo_sample_cursor" not in st.session_state:
        st.session_state["demo_sample_cursor"] = 0

    b1, b2, spacer = st.columns([1, 1, 2])
    if b1.button("Chọn khách mẫu", use_container_width=True):
        cursor = (st.session_state["demo_sample_cursor"] + 1) % len(sample_ids)
        st.session_state["demo_sample_cursor"] = cursor
        st.session_state["demo_customer"] = sample_ids[cursor]
    if b2.button("Khách hoạt động nhất", use_container_width=True):
        st.session_state["demo_customer"] = sample_ids[0]

    controls = st.columns([2, 1, 1])
    customer_id = controls[0].selectbox(
        "CustomerID",
        sample_ids,
        key="demo_customer",
    )
    top_n = controls[1].slider("Top-N", 5, 20, 10)
    controls[2].metric(
        "Lịch sử B1–B4",
        int(counts[maps["user2idx"][customer_id]]),
        "interactions",
    )

    if st.button(
        "Tạo gợi ý",
        type="primary",
        use_container_width=True,
    ):
        params = bundle.best_params
        params_key = (
            params["mode"],
            params["metric"],
            params["norm"],
            int(params["k"]),
            float(params["shrinkage"]),
            "inverse_plus_one",
        )
        with st.spinner("Đang fit KNN trên B1–B4 và tạo top-N…"):
            model = load_demo_recommender(str(PROJECT_ROOT), params_key)
            user_index = int(maps["user2idx"][customer_id])
            recommendations = model.recommend(user_index, n=top_n)
            history = X_dev.getrow(user_index).indices
            idx2item = maps["idx2item"]
            result = recommendation_frame(recommendations, idx2item)
            history_codes = [
                str(idx2item[int(index)])
                for index in history[-12:]
            ]
            st.session_state["recommendation_result"] = result
            st.session_state["history_codes"] = history_codes

    if "recommendation_result" in st.session_state:
        left, right = st.columns([1.4, 1])
        with left:
            st.dataframe(
                st.session_state["recommendation_result"],
                use_container_width=True,
                hide_index=True,
            )
        with right:
            st.markdown("**Một phần lịch sử StockCode**")
            history_text = " · ".join(st.session_state["history_codes"])
            notice(history_text or "Không có lịch sử.", "info")
            st.caption(
                "Public recommender interface trả về thứ hạng item, không "
                "làm thêm probability/score không tồn tại."
            )


def render_kmeans_lab() -> None:
    section_header(
        "K-Means",
        "Khám phá các nhóm hành vi",
        "Điều chỉnh số khách hàng, số cụm và xem kết quả phân nhóm tức thì.",
    )
    controls = st.columns(3)
    n_users = controls[0].slider("Số user giả", 80, 300, 160, step=20)
    k = controls[1].slider("Số cụm k", 2, 6, 4)
    seed = controls[2].number_input("Seed", 0, 999, 42)

    if st.button(
        "Chạy K-Means demo",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Đang tạo đặc trưng và phân cụm…"):
            users, summary = run_kmeans_demo(n_users, k, int(seed))
            st.session_state["kmeans_users"] = users
            st.session_state["kmeans_summary"] = summary

    if "kmeans_users" in st.session_state:
        users = st.session_state["kmeans_users"]
        summary = st.session_state["kmeans_summary"]
        scatter = (
            alt.Chart(users)
            .mark_circle(size=76, opacity=0.72)
            .encode(
                x=alt.X(
                    "hoat_dong_log:Q",
                    title="Mức hoạt động (log)",
                ),
                y=alt.Y(
                    "gu_dai_chung_log:Q",
                    title="Gu đại chúng (log)",
                ),
                color=alt.Color(
                    "ten_nhom:N",
                    title="Nhóm",
                    scale=alt.Scale(
                        range=[
                            "#2DD4BF",
                            "#38BDF8",
                            "#A78BFA",
                            "#F59E0B",
                            "#FB7185",
                            "#84CC16",
                        ]
                    ),
                ),
                tooltip=[
                    "ten_nhom:N",
                    alt.Tooltip("hoat_dong_log:Q", format=".3f"),
                    alt.Tooltip("diem_tb:Q", format=".3f"),
                    alt.Tooltip("gu_dai_chung_log:Q", format=".3f"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(chart_style(scatter), use_container_width=True)
        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True,
        )


def render_lab(bundle: DashboardBundle) -> None:
    recommendation_tab, kmeans_tab = st.tabs(
        ["Gợi ý KNN", "Phân nhóm K-Means"]
    )
    with recommendation_tab:
        render_recommendation_lab(bundle)
    with kmeans_tab:
        render_kmeans_lab()


def render_app() -> None:
    try:
        bundle = get_bundle(str(PROJECT_ROOT))
    except DashboardDataError as exc:
        st.error("Dashboard không thể khởi động vì artifact không hợp lệ.")
        st.code(str(exc))
        st.stop()

    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">AIO · Product Recommendation</div>
          <h1>KNN Optimization Lab</h1>
          <p>
            Khám phá quá trình tối ưu KNN, kết quả đánh giá và trải nghiệm
            gợi ý sản phẩm trực tiếp trên dữ liệu Online Retail.
          </p>
          <div class="status-badge">
            <span class="status-dot"></span>
            30 Optuna trials · 3 temporal folds · test B5
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    nav_bar()
    st.markdown("")

    page = st.session_state.get("page", "overview")
    if page == "overview":
        render_overview(bundle)
    elif page == "optuna":
        render_optuna(bundle)
    elif page == "evaluation":
        render_evaluation(bundle)
    elif page == "lab":
        render_lab(bundle)
    else:
        render_overview(bundle)


if __name__ == "__main__":
    render_app()
