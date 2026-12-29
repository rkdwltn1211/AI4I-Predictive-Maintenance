import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dashboard.features import RAW, DERIVED, LIMIT, build_features, signals
from dashboard.model_service import DATA, fingerprint, load_model, predict
from dashboard.shap_service import global_values, explain, label, shap
from dashboard.business import simulate

# ── 페이지 설정 ────────────────────────────────────────────────
st.set_page_config(
    page_title="설비 고장 예측 대시보드",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── 전역 CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    .main-title {
        font-size: 2rem; font-weight: 700; color: #ffffff;
        letter-spacing: -0.5px; margin-bottom: 0.2rem;
    }
    .main-subtitle {
        font-size: 0.85rem; color: #6b7280;
        margin-bottom: 1.5rem; letter-spacing: 0.5px;
    }
    .kpi-card {
        background: #1a1d27; border: 1px solid #2d3142;
        border-radius: 12px; padding: 1.2rem 1.5rem; margin-bottom: 0.5rem;
    }
    .kpi-label {
        font-size: 0.72rem; color: #6b7280;
        text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.4rem;
    }
    .kpi-value { font-size: 1.8rem; font-weight: 700; color: #ffffff; line-height: 1; }
    .kpi-sub   { font-size: 0.75rem; color: #10b981; margin-top: 0.3rem; }
    .kpi-alert { color: #ef4444; }

    .section-header {
        font-size: 1rem; font-weight: 600; color: #ffffff;
        border-left: 3px solid #3b82f6;
        padding-left: 0.75rem; margin: 1.5rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d27; border-radius: 8px;
        padding: 4px; gap: 4px; border: 1px solid #2d3142;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent; color: #9ca3af;
        border-radius: 6px; padding: 0.5rem 1.2rem;
        font-size: 0.85rem; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6 !important; color: #ffffff !important;
    }
    hr { border-color: #2d3142; }
    .info-box {
        background: #1a1d27; border: 1px solid #2d3142;
        border-radius: 8px; padding: 1rem 1.2rem;
        font-size: 0.85rem; color: #9ca3af; line-height: 1.8;
    }
    .info-box strong { color: #e0e0e0; }

    /* 위젯 글씨 */
    label, .stRadio label, .stCheckbox label {
        color: #ffffff !important;
        font-size: 0.85rem !important;
    }
    .stSelectbox div[data-baseweb="select"] span {
        color: #ffffff !important;
    }
    .stRadio div[role="radiogroup"] label p {
        color: #ffffff !important;
    }
    .stCheckbox span p,
    .stCheckbox label span,
    [data-testid="stCheckbox"] span,
    [data-testid="stCheckbox"] p {
        color: #ffffff !important;
    }

    .kpi-card { overflow-wrap:anywhere; padding:1rem; }
    .kpi-value { font-size:clamp(1.1rem, 2vw, 1.8rem); }
    .kpi-label, .main-subtitle { color: #a7b1c5; }
    @media(max-width: 700px) {
      .stTabs [data-baseweb="tab"] { padding: .3rem .45rem; }
      .stTabs [data-baseweb="tab"] p { font-size: .78rem; }
      .main-title { font-size:1.45rem; }
    }
</style>
""", unsafe_allow_html=True)

# ── Plotly 공통 테마 ───────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor='#1a1d27',
    plot_bgcolor='#1a1d27',
    font=dict(color='#cbd5e1', size=12),
    margin=dict(l=20, r=20, t=40, b=20),
    xaxis=dict(gridcolor='#2d3142', linecolor='#2d3142', zerolinecolor='#2d3142'),
    yaxis=dict(gridcolor='#2d3142', linecolor='#2d3142', zerolinecolor='#2d3142'),
    legend=dict(
        font=dict(color='#ffffff'),
        bgcolor='#1a1d27',
        bordercolor='#2d3142',
        borderwidth=1
    ),
)
COLOR_NORMAL  = '#3b82f6'
COLOR_FAILURE = '#ef4444'
COLOR_SEQ     = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']


@st.cache_resource
def resources(version):
    model, cutoff, metrics = load_model()
    return model, cutoff, metrics, shap.TreeExplainer(model[-1])


@st.cache_data
def load_data(version):
    df = pd.read_csv(DATA, index_col="UDI")
    x = build_features(df.rename(columns=RAW))
    df[DERIVED] = x[DERIVED]
    df["상태"] = df["Machine failure"].map({0: "정상", 1: "고장"})
    return df.rename(columns={"Tool wear [min]": "Tool_wear_min"}), x


@st.cache_data
def summary_values(version, _model, _x):
    return global_values(_model, _x)


def cards(items):
    for col, (name, value, sub, alert) in zip(st.columns(len(items)), items):
        color = "kpi-alert" if alert else ""
        col.markdown(f"""<div class="kpi-card"><div class="kpi-label">{name}</div>
        <div class="kpi-value {color}">{value}</div>
        <div class="kpi-sub {color}">{sub}</div></div>""", unsafe_allow_html=True)


try:
    version = fingerprint()
    model, threshold, metrics, explainer = resources(version)
    df, features = load_data(version)
except FileNotFoundError as exc:
    st.error(f"필수 파일이 없습니다. {exc.filename}")
    st.stop()
except Exception as exc:
    st.error(f"모델 또는 데이터 로딩 실패 · 패키지 버전과 파일을 확인하세요. {exc}")
    st.stop()

st.markdown('<div class="main-title">🏭 설비 고장 예측 대시보드</div>', unsafe_allow_html=True)
st.markdown(f'<div class="main-subtitle">AI4I 2020 합성 데이터 · Random Forest · 판정 기준 {threshold:.5f}</div>', unsafe_allow_html=True)
# ── 탭 구성 ───────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 EDA",
    "🔮 고장 예측",
    "🧠 SHAP 분석",
    "💰 비용 계산기"
])

# ════════════════════════════════════════════════════════════════
# 탭 1 — EDA
# ════════════════════════════════════════════════════════════════
with tab1:

    failures = int(df["Machine failure"].sum())
    rate = failures / len(df)
    cards([
        ("전체 데이터", f"{len(df):,}", "건", False),
        ("정상 건수", f"{len(df)-failures:,}", f"{1-rate:.2%}", False),
        ("고장 건수", f"{failures:,}", f"{rate:.2%} · 불균형 데이터", True),
        ("입력 변수", "9개", "원본 6개 + 파생 3개", False),
        ("최종 모델", "Random Forest", f"Test Recall {metrics['recall']:.2%} · AP {metrics['ap']:.4f}", False)
    ])
    st.caption("내부 Test 2,000건 중 고장 68건 · 과거 전체 데이터 탐색 이력이 있으며 현장 성능은 검증하지 않았습니다.")
    # ── ① 수치형 변수 분포 ─────────────────────────────────────
    st.markdown('<div class="section-header">① 수치형 변수 분포</div>', unsafe_allow_html=True)

    col_options = {
        'Air temperature [K]'     : 'Air temperature [K]',
        'Process temperature [K]' : 'Process temperature [K]',
        'Rotational speed [rpm]'  : 'Rotational speed [rpm]',
        'Torque [Nm]'             : 'Torque [Nm]',
        'Tool_wear_min'           : 'Tool wear [min]',
        'Temp_diff'               : 'Temp_diff (파생)',
        'Power'                   : 'Power (파생)',
        'Torque_Wear'             : 'Torque_Wear (파생)',
    }

    left, right = st.columns([1, 3])
    with left:
        sel_col    = st.selectbox("변수 선택", list(col_options.keys()),
                                  format_func=lambda x: col_options[x])
        show_split = st.checkbox("고장/정상 분리", value=True)
        chart_type = st.radio("차트 유형", ["히스토그램", "Box Plot"], horizontal=True)

    with right:
        if chart_type == "히스토그램":
            if show_split:
                fig = px.histogram(
                    df, x=sel_col, color='상태',
                    color_discrete_map={'정상': COLOR_NORMAL, '고장': COLOR_FAILURE},
                    barmode='overlay', opacity=0.7, nbins=50,
                    title=f'{col_options[sel_col]} 분포'
                )
            else:
                fig = px.histogram(
                    df, x=sel_col, nbins=50,
                    color_discrete_sequence=[COLOR_NORMAL],
                    title=f'{col_options[sel_col]} 분포'
                )
        else:
            if show_split:
                fig = px.box(
                    df, x='상태', y=sel_col, color='상태',
                    color_discrete_map={'정상': COLOR_NORMAL, '고장': COLOR_FAILURE},
                    title=f'{col_options[sel_col]} — 고장/정상 비교'
                )
            else:
                fig = px.box(
                    df, y=sel_col,
                    color_discrete_sequence=[COLOR_NORMAL],
                    title=f'{col_options[sel_col]} Box Plot'
                )

        fig.update_layout(
            **PLOTLY_LAYOUT,
            title_font_color='#ffffff',
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── ② 고장 유형별 발생 현황 ────────────────────────────────
    st.markdown('<div class="section-header">② 고장 유형별 발생 현황</div>', unsafe_allow_html=True)

    failure_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    failure_ko   = {'TWF': '공구 마모', 'HDF': '열 방출', 'PWF': '전력', 'OSF': '과부하', 'RNF': '랜덤'}

    failure_counts = df[failure_cols].sum().reset_index()
    failure_counts.columns = ['Type', 'Count']
    failure_counts['Label'] = failure_counts['Type'].map(failure_ko)
    failure_counts = failure_counts.sort_values('Count', ascending=False)

    fa_left, fa_right = st.columns([3, 2])
    with fa_left:
        fig2 = go.Figure(go.Bar(
            x=failure_counts['Label'],
            y=failure_counts['Count'],
            marker_color=COLOR_SEQ,
            text=failure_counts['Count'],
            textposition='outside',
            textfont=dict(color='#e0e0e0', size=12),
        ))
        fig2.update_layout(
            **PLOTLY_LAYOUT,
            title_text='고장 유형별 발생 건수',
            title_font_color='#ffffff',
            yaxis_title='발생 건수',
            showlegend=False
        )
        st.plotly_chart(fig2, use_container_width=True)


    with fa_right:
        summary = failure_counts[["Type", "Count"]].copy()
        summary["합성 규칙 및 참고 정보"] = summary.Type.map({
            "HDF": "온도차 < 8.6 K 및 RPM < 1,380",
            "OSF": "토크×마모 > L 11,000 / M 12,000 / H 13,000",
            "PWF": "동력 < 3,500 W 또는 > 9,000 W",
            "TWF": "200분 이상은 점검 참고 신호",
            "RNF": "무작위 유형",
        })
        st.dataframe(summary, hide_index=True, width="stretch")
        st.caption("유형 표시는 총 373건입니다. 복수 유형 고장 24건, 유형 미표시 고장 9건, 유형이 표시된 정상 18건이 있습니다.")

    st.divider()

    # ── ③ 고장 유형별 센서값 비교 ─────────────────────────────
    st.markdown('<div class="section-header">③ 고장 유형별 센서값 비교</div>', unsafe_allow_html=True)

    sensor_options = {
        'Temp_diff'              : 'Temp_diff',
        'Power'                  : 'Power',
        'Torque_Wear'            : 'Torque_Wear',
        'Tool_wear_min'          : 'Tool wear [min]',
        'Rotational speed [rpm]' : 'Rotational speed [rpm]',
        'Torque [Nm]'            : 'Torque [Nm]',
    }
    sel_sensor = st.selectbox("센서 선택", list(sensor_options.keys()),
                               format_func=lambda x: sensor_options[x], key='sensor_sel')

    rows = []
    for fc in failure_cols:
        avg = df[df[fc] == 1][sel_sensor].mean()
        rows.append({'유형': failure_ko[fc], '평균값': round(avg, 2)})
    rows.append({'유형': '정상', '평균값': round(df[df['Machine failure'] == 0][sel_sensor].mean(), 2)})
    compare_df = pd.DataFrame(rows)

    colors = COLOR_SEQ[:5] + [COLOR_NORMAL]
    fig3 = go.Figure(go.Bar(
        x=compare_df['유형'],
        y=compare_df['평균값'],
        marker_color=colors,
        text=compare_df['평균값'],
        textposition='outside',
        textfont=dict(color='#e0e0e0', size=11),
    ))
    fig3.update_layout(
        **PLOTLY_LAYOUT,
        title_text=f'고장 유형별 {sensor_options[sel_sensor]} 평균 비교',
        title_font_color='#ffffff',
        yaxis_title='평균값',
        showlegend=False
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ── ④ 제품 등급(L/M/H)별 분석 ────────────────────────────
    st.markdown('<div class="section-header">④ 제품 등급 (L / M / H) 별 고장 분석</div>', unsafe_allow_html=True)

    grade_left, grade_right = st.columns(2)

    with grade_left:
        grade_stats = df.groupby('Type').agg(
            전체=('Machine failure', 'count'),
            고장=('Machine failure', 'sum')
        ).reset_index()
        grade_stats['고장률'] = (grade_stats['고장'] / grade_stats['전체'] * 100).round(2)

        fig4 = go.Figure(go.Bar(
            x=grade_stats['Type'],
            y=grade_stats['고장률'],
            marker_color=[COLOR_SEQ[0], COLOR_SEQ[2], COLOR_SEQ[3]],
            text=grade_stats['고장률'].astype(str) + '%',
            textposition='outside',
            textfont=dict(color='#e0e0e0'),
        ))
        fig4.update_layout(
            **PLOTLY_LAYOUT,
            title_text='제품 등급별 고장률 (%)',
            title_font_color='#ffffff',
            yaxis_title='고장률 (%)',
            showlegend=False
        )
        st.plotly_chart(fig4, use_container_width=True)

    with grade_right:
        sel_grade_sensor = st.selectbox(
            "센서 선택", list(sensor_options.keys()),
            format_func=lambda x: sensor_options[x], key='grade_sensor'
        )
        fig5 = px.violin(
            df, x='Type', y=sel_grade_sensor, color='Type',
            box=True, color_discrete_sequence=COLOR_SEQ,
            title=f'등급별 {sensor_options[sel_grade_sensor]} 분포'
        )
        fig5.update_layout(
            **PLOTLY_LAYOUT,
            title_font_color='#ffffff',
            showlegend=False
        )
        st.plotly_chart(fig5, use_container_width=True)

    st.divider()

    # ── ⑤ 상관관계 히트맵 ─────────────────────────────────────
    st.markdown('<div class="section-header">⑤ 피처 간 상관관계</div>', unsafe_allow_html=True)

    corr_cols = ['Air temperature [K]', 'Process temperature [K]',
                 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool_wear_min',
                 'Temp_diff', 'Power', 'Torque_Wear', 'Machine failure']
    corr = df[corr_cols].corr().round(3)

    corr.columns = corr.index = ["공기", "공정", "RPM", "토크", "마모", "온도차", "동력", "토크×마모", "고장"]
    fig6 = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale='RdBu_r',
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate='%{text}',
        textfont=dict(size=10),
    ))
    fig6.update_layout(
        **PLOTLY_LAYOUT,
        title_text='피처 간 상관관계 히트맵',
        title_font_color='#ffffff',
        height=500
    )
    fig6.update_yaxes(automargin=True)
    fig6.update_xaxes(automargin=True)
    st.plotly_chart(fig6, use_container_width=True)


    rpm_series = features.RPM
    q1, q3 = rpm_series.quantile([.25, .75])
    outside = ~rpm_series.between(q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1))
    out_rate = df.loc[outside, "Machine failure"].mean()
    st.markdown(f"""<div class="info-box">
    공기·공정 온도 상관계수 0.88 · 회전속도와 토크 −0.88 · 마모 시간과 토크×마모 0.90<br>
    회전속도와 고장 여부의 선형 상관계수는 −0.044입니다.
    IQR 이상치 {outside.sum()}건 중 고장 {df.loc[outside, 'Machine failure'].sum()}건으로
    고장률은 {out_rate:.2%} (전체의 {out_rate/rate:.2f}배)였습니다. 이 관측치를 학습에 유지했습니다.
    상관관계만으로 인과관계를 판단할 수 없습니다.</div>""", unsafe_allow_html=True)

with tab2:
    st.header("🔮 고장 위험 예측")
    st.caption("입력 시점의 분류 점수입니다. 실제 고장 발생 확률이나 고장까지 남은 시간을 나타내지 않습니다.")

    # ── 입력 / 결과 레이아웃 ───────────────────────────────────
    inp, out = st.columns([1, 1])

    with inp:
        st.markdown('<div class="section-header">센서값 입력</div>', unsafe_allow_html=True)

        # 제품 등급
        grade = st.selectbox("제품 등급", ['L', 'M', 'H'],
                             help="L: 60.00% / M: 29.97% / H: 10.03% (합성 데이터 등급 비율)")

        # 슬라이더
        air_temp = st.slider(
            "Air Temperature [K]", 295.0, 305.0, 300.0, 0.1,
            help="공기 온도. 관측 범위 295.3~304.5 K"
        )
        proc_temp = st.slider(
            "Process Temperature [K]", 305.0, 315.0, 310.0, 0.1,
            help="공정 온도. Air temp보다 약 10K 높음"
        )
        rpm = st.slider(
            "Rotational Speed [rpm]", 1168, 2886, 1500,
            help="회전 속도. 온도차 8.6 K 미만과 1,380 rpm 미만을 함께 확인"
        )
        torque = st.slider(
            "Torque [Nm]", 3.8, 76.6, 40.0, 0.1,
            help="토크. rpm과 음의 상관관계"
        )
        tool_wear = st.slider(
            "Tool Wear [min]", 0, 253, 100,
            help="공구 누적 사용시간. 200분 이상은 점검 참고 신호"
        )

        try:
            sample = build_features(pd.DataFrame([dict(Type=grade, Air=air_temp, Process=proc_temp,
                                                        RPM=rpm, Torque=torque, Wear=tool_wear)]))
            scores, decisions = predict(model, sample, threshold)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"입력값을 확인하세요. {exc}")
            st.stop()
        score = float(scores[0])
        row = sample.iloc[0]
        flags = signals(row)
        unseen = [k for k in sample.columns[1:] if not features[k].min() <= row[k] <= features[k].max()]
        if unseen:
            st.warning("관측 범위를 벗어난 값이 있습니다. " + ", ".join(unseen))
        st.markdown('<div class="section-header">파생변수 자동 계산</div>', unsafe_allow_html=True)
        for col, key, unit, rule in zip(st.columns(3), DERIVED, ["K","W","Nm·min"], ["HDF","PWF","OSF"]):
            col.metric(key, f"{row[key]:,.2f} {unit}", rule if flags[rule] else None, delta_color="off")
    with out:
        status = "점검 권고" if decisions[0] else "위험 기준 미만"
        color = COLOR_FAILURE if decisions[0] else COLOR_NORMAL
        st.markdown('<div class="section-header">예측 결과</div>', unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"valueformat":".5f", "font":{"size":32}},
            title={"text":"모델 위험 점수"}, gauge=dict(axis=dict(range=[0,1]), bar=dict(color=color),
            threshold=dict(value=threshold, thickness=.85, line=dict(color="#f59e0b",width=4)))))
        gauge.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(gauge, use_container_width=True)
        st.metric(status, f"{score:.5f}", help="판정에는 반올림 전 점수와 임계값을 사용합니다.")
        st.caption(f"점수 {threshold:.5f} 이상이면 점검 권고 · 표시값만 반올림합니다.")
        st.markdown('<div class="section-header">합성 데이터 규칙 기반 참고 정보</div>', unsafe_allow_html=True)
        st.write(" · ".join(k for k, active in flags.items() if active) or "해당하는 참고 신호 없음")
        st.caption(f"HDF 온도차 < 8.6 K 및 RPM < 1,380 · PWF 동력 3,500~9,000 W 범위 밖 · OSF 토크×마모 > {LIMIT[grade]:,}. "
                   "마모 200분은 점검 참고 기준입니다. 규칙 표시와 모델 판정은 다를 수 있습니다.")
with tab3:
    st.header("🧠 SHAP 분석")
    st.caption("내부 Test 2,000건 기준 · SHAP은 모델의 점수 기여도를 설명합니다. 물리적 고장 원인을 확정하지 않습니다.")
    try:
        z, values, importance = summary_values(version, model, features)
        base_score, contributions = explain(explainer, model, sample, score)
    except Exception as exc:
        st.error(f"SHAP 입력과 모델 출력을 확인하세요. {exc}")
    else:
        order = importance.sort_values().index
        labels = [label(c) for c in order]
        colors = ["#10b981" if "파생" in name else "#8b5cf6" if "등급" in name else COLOR_NORMAL for name in labels]
        bar = go.Figure(go.Bar(x=importance.loc[order], y=labels, orientation="h",
                               marker_color=colors, texttemplate="%{x:.5f}", textposition="auto"))
        bar.update_layout(**PLOTLY_LAYOUT, title="① 평균 절대 SHAP", height=440)
        bar.update_yaxes(automargin=True)
        st.plotly_chart(bar, use_container_width=True)
        st.caption("회전속도와 온도차가 상위 두 변수입니다. 관련된 변수 사이에 기여도가 분산될 수 있습니다.")
        dots = go.Figure()
        rng = np.random.default_rng(2026)
        idx = rng.choice(len(z), size=500, replace=False)
        for i, c in enumerate(order):
            raw = z[c].iloc[idx].to_numpy()
            dots.add_scatter(x=values[c].iloc[idx], y=i+rng.uniform(-.26,.26,len(idx)),
                             mode="markers", name=labels[i], customdata=raw,
                             marker=dict(color=raw, colorscale="RdBu_r", size=5, opacity=.65),
                             hovertemplate="입력 %{customdata:.3f} · 기여 %{x:.5f}")
        dots.update_layout(**PLOTLY_LAYOUT, title="② Summary · 고정 표본 500건", height=490,
                           showlegend=False, xaxis_title="고장 클래스 점수 기여도")
        dots.update_yaxes(tickvals=list(range(len(labels))), ticktext=labels, automargin=True)
        st.plotly_chart(dots, use_container_width=True)
        st.caption("변수별 낮은 값은 파랑, 높은 값은 빨강입니다. 오른쪽은 점수 증가, 왼쪽은 감소입니다.")
        st.markdown('<div class="section-header">③ 현재 입력의 점수 구성</div>', unsafe_allow_html=True)
        st.caption(f"예측 탭과 동일한 입력 · {grade} 등급 · {rpm} rpm · 모델 점수 {score:.5f}")
        sv = contributions.sort_values(key=abs)
        waterfall = go.Figure(go.Waterfall(orientation="h",
            y=["기준점"] + [label(c) for c in sv.index] + ["모델 점수"],
            x=[base_score] + sv.tolist() + [0],
            measure=["absolute"] + ["relative"] * len(sv) + ["total"],
            increasing_marker_color=COLOR_FAILURE, decreasing_marker_color=COLOR_NORMAL,
            totals_marker_color="#10b981", hovertemplate="%{y} · %{x:.6f}<extra></extra>"))
        waterfall.update_layout(**PLOTLY_LAYOUT, height=500, showlegend=False)
        waterfall.update_yaxes(automargin=True)
        st.plotly_chart(waterfall, use_container_width=True)
        st.caption(f"기준점 {base_score:.5f} + 기여도 합 {sv.sum():+.5f} = {score:.5f} · 빨강은 증가, 파랑은 감소")

with tab4:
    st.header("💰 비용 시뮬레이션")
    st.caption("가상 월 비용을 비교합니다. 월 고장률은 가정이며 구축비와 운영비는 제외합니다. 실제 사전 탐지 시간과 예방 성공률은 검증되지 않았습니다.")

    st.divider()

    inp4, out4 = st.columns([1, 1])

    with inp4:
        st.markdown('<div class="section-header">파라미터 설정</div>', unsafe_allow_html=True)

        n_machines   = st.slider("공장 가동 기계 대수", 100, 2000, 500, 50)
        failure_rate = st.slider("월 고장 발생 비율 (%)", 0.0, 10.0, 3.4, 0.1) / 100
        repair_cost  = st.slider("고장 1건당 수리비 (만원)", 100, 2000, 500, 50)
        downtime     = st.slider("고장 1건당 생산중단 손실 (만원)", 100, 3000, 800, 100)
        inspect_cost = st.slider("예방 점검 1회당 비용 (만원)", 10, 200, 50, 10)


        success = st.slider("예방정비 성공률 가정 (%)", 0, 100, 75, 5) / 100
        recall, fpr = metrics["recall"], metrics["fpr"]
        st.caption(f"내부 Test 탐지율 {recall:.4%} · 정상 중 오탐률 {fpr:.4%}")
        if st.checkbox("가상 탐지율과 오탐률로 변경"):
            recall = st.number_input("가상 탐지율 (%)", 0., 100., recall * 100, .1, format="%.5f") / 100
            fpr = st.number_input("가상 오탐률 (%)", 0., 100., fpr * 100, .01, format="%.5f") / 100

    args = (n_machines, failure_rate, repair_cost, downtime, inspect_cost, recall, fpr)
    result = simulate(*args, success)
    cost_before, cost_after = result["before"], result["after"]
    saved_monthly, saved_yearly = result["saved"], result["annual"]
    change = "절감" if saved_monthly >= 0 else "증가"
    ratio = "비율 산출 불가" if not cost_before else f"{abs(result['ratio']):.1%} {change}"
    with out4:
        st.markdown('<div class="section-header">월간 비용 가정 · 만원</div>', unsafe_allow_html=True)
        cards([("도입 전", f"{cost_before:,.0f}", "만원", True),
               ("도입 후", f"{cost_after:,.1f}", "만원", False)])
        cards([(f"월 예상 {change}액", f"{abs(saved_monthly):,.1f}", ratio, saved_monthly < 0),
               (f"연 예상 {change}액", f"{abs(saved_yearly):,.1f}", "동일 조건 12개월", saved_monthly < 0)])
        st.write(f"월 고장 {result['failures']}건 · 탐지 {result['detected']}건 · 미탐 {result['missed']}건 · 오탐 {result['false']}건")
        st.caption("고장·탐지·오탐 건수는 정수로 반올림합니다. 예방에 실패하면 점검비와 고장 손실을 함께 반영합니다.")
        comparison = []
        for pct in (50, 75, 100):
            r = simulate(*args, pct / 100)
            comparison.append({"성공률": f"{pct}%", "월 비용(만원)": r["after"],
                               "월 절감액(만원)": r["saved"], "절감률": f"{r['ratio']:.1%}" if cost_before else "—"})
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.caption("절감액이 음수이면 비용 증가입니다. 실제 절감 실적이 아닙니다.")
    st.divider()

    # ── 비용 구성 비교 차트 ────────────────────────────────────
    st.markdown('<div class="section-header">도입 전/후 비용 구성 비교</div>', unsafe_allow_html=True)

    ch1, ch2 = st.columns(2)

    with ch1:
        # 도입 전/후 총비용 비교
        fig_bar = go.Figure(go.Bar(
            x=['도입 전', '도입 후'],
            y=[cost_before, cost_after],
            marker_color=[COLOR_FAILURE, COLOR_NORMAL],
            text=[f'{cost_before:,}만원', f'{cost_after:,.1f}만원'],
            textposition='outside',
            textfont=dict(color='#e0e0e0', size=12),
        ))
        fig_bar.update_layout(
            **PLOTLY_LAYOUT,
            title_text='월 비용 비교',
            title_font_color='#ffffff',
            yaxis_title='비용 (만원)',
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with ch2:
        # 도입 후 비용 구성 파이차트
        fig_pie = go.Figure(go.Pie(
            labels=list(result['parts']),
            values=list(result['parts'].values()),
            marker_colors=[COLOR_NORMAL, COLOR_FAILURE, '#f59e0b', '#8b5cf6'],
            textfont=dict(color='#ffffff', size=11),
            hole=0.4,
        ))
        fig_pie.update_layout(
            **PLOTLY_LAYOUT,
            title_text='도입 후 비용 구성',
            title_font_color='#ffffff',

        )
        if cost_after:
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("월 예상 비용이 0원이므로 비용 구성이 없습니다.")

    st.divider()

    # ── 월별 누적 비용 차이 시뮬레이션 ───────────────────────────
    st.markdown('<div class="section-header">연간 누적 비용 차이 시뮬레이션</div>', unsafe_allow_html=True)

    months       = list(range(1, 13))
    cumulative   = [saved_monthly * m for m in months]

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=months,
        y=cumulative,
        mode='lines+markers',
        line=dict(color=COLOR_NORMAL, width=2),
        marker=dict(size=7, color=COLOR_NORMAL),
        fill='tozeroy',
        fillcolor='rgba(59,130,246,0.15)',
        name='누적 비용 차이',
        hovertemplate='%{x}개월: %{y:,}만원<extra></extra>'
    ))
    fig_line.add_hline(
        y=saved_yearly, line_dash='dash',
        line_color='#10b981', line_width=1,
        annotation_text=f'연간 차이 {saved_yearly:,.1f}만원',
        annotation_font_color='#10b981'
    )
    fig_line.update_layout(
        **PLOTLY_LAYOUT,
        title_text='월별 누적 비용 차이',
        title_font_color='#ffffff',
        xaxis_title='경과 월',
        yaxis_title='누적 비용 차이 (만원)',

    )
    st.plotly_chart(fig_line, use_container_width=True)
    st.caption("도입 전 비용에서 도입 후 비용을 뺀 값입니다. 음수는 비용 증가입니다.")
    st.dataframe(pd.DataFrame({"도입 후 항목": list(result["parts"]),
                               "월 예상 비용(만원)": list(result["parts"].values())}),
                 hide_index=True, width="stretch")
