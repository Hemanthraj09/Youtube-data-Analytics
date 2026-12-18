import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_utils import (
    COUNTRY_ISO3,
    COUNTRY_NAMES,
    LANGUAGE_NAMES,
    clean_sample_df,
    deduplicated_total_views,
    fmt_num,
    fmt_pct,
    get_base_language_name,
    get_country_name,
    get_language_name,
    group_stats,
    load_csv_artifact,
    load_json_artifact,
    plural,
    safe_idxmax,
)

# --- PATHS ---
PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / 'artifacts'
SAMPLE_CSV = PROJECT_DIR / 'yt_trending_sample.csv'

# --- DESIGN TOKENS (dark theme; matches .streamlit/config.toml) ---
PAGE_BG = '#0d0d0d'
SURFACE = '#1a1a19'
INK = '#f0efec'          # primary text
INK_2 = '#c3c2b7'        # secondary text
MUTED = '#898781'        # axis labels, captions
GRID = '#2c2c2a'         # hairline gridlines
AXIS = '#383835'         # baselines
BORDER = 'rgba(255,255,255,0.10)'
ACCENT = '#3987e5'       # default single-series colour
CORAL = '#e66767'        # app accent, selection highlight and geography
GOOD = '#0ca30c'         # positive improvement status
TEAL = '#199e70'         # secondary positive/comparison accent
AMBER = '#d98a26'        # secondary comparison accent
PURPLE = '#9b72e6'       # boosting/regime highlight
LANG_COLORS = ['#3987e5', '#d95926', '#199e70']
UNKNOWN_GREY = '#8a8984'
OTHER_GREY = '#5f5e59'
DIMMED = '#4b4a46'
NO_DATA = '#242423'
FONT = '"Source Sans Pro", "Source Sans 3", system-ui, -apple-system, "Segoe UI", sans-serif'
SEQ_RAMP = ['#3b1614', '#5c201c', '#7f2b25', '#a3362f', '#c4453c', '#e66767',
            '#ee8a84', '#f5aca7', '#fbd0cc']

MIN_GROUP = 10
MIN_CHANNEL_VIDEOS = 2
SCATTER_MIN = 30
RANK_TIERS = {
    'All ranks (1–50)': None,
    'Top 10 trending': 10,
    'Top 25 trending': 25,
    '#1 hits only': 1,
}

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="YouTube Trends Analytics | BDA Project",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- STYLES (theme colours come from .streamlit/config.toml) ---
st.markdown(f"""
<style>
    .block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1400px; }}

    /* Header */
    .hero-title {{ font-size: 2.1rem; font-weight: 700; color: {INK}; margin: 0; line-height: 1.2; }}
    .hero-sub {{ color: {INK_2}; font-size: 1rem; margin: 6px 0 14px 0; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 4px; }}
    .chip {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 999px;
        color: {INK_2}; font-size: 0.8rem; padding: 3px 12px;
    }}
    .chip-accent {{
        background: rgba(230,103,103,0.14); border: 1px solid rgba(230,103,103,0.35);
        border-radius: 999px; color: #f5aca7; font-size: 0.8rem; padding: 3px 12px;
    }}
    .chip-spark {{
        background: rgba(25,158,112,0.14); border: 1px solid rgba(25,158,112,0.38);
        border-radius: 999px; color: #6ee7b7; font-size: 0.78rem; padding: 2px 10px;
        display: inline-block; margin-left: 8px; vertical-align: 1px;
    }}

    /* Section labels */
    .section-label {{
        color: {MUTED}; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em;
        text-transform: uppercase; margin: 18px 0 8px 0;
    }}
    .chart-title {{ color: {INK}; font-size: 1.02rem; font-weight: 600; margin: 4px 0 0 0; }}
    .chart-sub {{ color: {MUTED}; font-size: 0.85rem; margin: 2px 0 6px 0; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 6px 16px; color: {INK_2}; font-size: 0.85rem; margin: 2px 0 10px 0; }}
    .legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}

    /* Stat tiles (st.metric with border=True) */
    [data-testid="stMetric"] {{
        background: {SURFACE}; border: 1px solid {BORDER} !important; border-radius: 12px;
        padding: 14px 18px;
    }}
    [data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-size: 0.82rem !important; }}
    [data-testid="stMetricValue"] {{ color: {INK} !important; font-size: 1.62rem !important; font-weight: 600; }}

    /* Insight cards */
    .insight {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-left: 3px solid {CORAL};
        border-radius: 12px; padding: 14px 18px; min-height: 128px;
    }}
    .insight-label {{ color: {MUTED}; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }}
    .insight-value {{ color: {INK}; font-size: 1.25rem; font-weight: 600; margin: 4px 0 2px 0; }}
    .insight-note {{ color: {INK_2}; font-size: 0.88rem; line-height: 1.4; }}
    .insight-note b {{ color: {INK}; }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}
    .stTabs [data-baseweb="tab"] {{ padding: 8px 16px; color: {INK_2}; font-weight: 500; }}
    .stTabs [aria-selected="true"] {{ color: {INK} !important; }}

    /* Sidebar */
    [data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
    .side-title {{ color: {INK}; font-size: 1.05rem; font-weight: 700; margin-bottom: 4px; }}
    .side-text {{ color: {INK_2}; font-size: 0.88rem; line-height: 1.55; }}
    .side-label {{ color: {MUTED}; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin: 18px 0 6px 0; }}
    .tech-badge {{
        display: inline-block; background: rgba(230,103,103,0.14); color: #f5aca7;
        border-radius: 6px; font-size: 0.75rem; font-weight: 600;
        padding: 3px 9px; margin: 0 6px 6px 0;
    }}
    .side-card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 12px 14px; margin-top: 4px; }}
    .side-card .big {{ color: {INK}; font-size: 1.12rem; font-weight: 700; }}
    .side-card .small {{ color: {MUTED}; font-size: 0.8rem; }}
    .side-card .good {{ color: {GOOD}; font-size: 0.8rem; font-weight: 600; }}

    /* Footer */
    .footer {{ text-align: center; color: {MUTED}; font-size: 0.82rem; padding: 18px 0 6px 0; border-top: 1px solid {BORDER}; margin-top: 28px; }}
    .footer a {{ color: {INK_2}; }}
</style>
""", unsafe_allow_html=True)


# --- DATA LOADERS ---
@st.cache_data(ttl=3600, show_spinner="Loading dataset...")
def load_data():
    """Load the Spark-exported video-cluster-stratified sample (all rows, no 15K cap)."""
    raw = pd.read_csv(SAMPLE_CSV)
    return clean_sample_df(raw, min_views=5000)


@st.cache_data(ttl=3600, show_spinner=False)
def load_artifacts():
    """Load compact full-4.26M Spark aggregates and MLlib forecast outputs when present."""
    return {
        'pipeline_summary': load_json_artifact(ARTIFACTS_DIR / 'pipeline_summary.json'),
        'ingestion_quality': load_json_artifact(ARTIFACTS_DIR / 'ingestion_quality.json'),
        'agg_country': load_csv_artifact(ARTIFACTS_DIR / 'agg_country.csv'),
        'agg_language': load_csv_artifact(ARTIFACTS_DIR / 'agg_language.csv'),
        'agg_base_language': load_csv_artifact(ARTIFACTS_DIR / 'agg_base_language.csv'),
        'agg_rank_tier': load_csv_artifact(ARTIFACTS_DIR / 'agg_rank_tier.csv'),
        'agg_monthly': load_csv_artifact(ARTIFACTS_DIR / 'agg_monthly.csv'),
        'agg_top_videos': load_csv_artifact(ARTIFACTS_DIR / 'agg_top_videos.csv'),
        'agg_top_channels': load_csv_artifact(ARTIFACTS_DIR / 'agg_top_channels.csv'),
        'forecast_metrics': load_json_artifact(ARTIFACTS_DIR / 'forecast_metrics.json'),
        'forecast_importances': load_csv_artifact(ARTIFACTS_DIR / 'forecast_feature_importances.csv'),
        'forecast_errors': load_csv_artifact(ARTIFACTS_DIR / 'forecast_error_breakdown.csv'),
        'forecast_preds': load_csv_artifact(ARTIFACTS_DIR / 'forecast_predictions_sample.csv'),
        'forecast_coverage': load_csv_artifact(ARTIFACTS_DIR / 'forecast_horizon_coverage.csv'),
    }


def _prepare_full_country_frame(agg_country):
    """Map Spark's full-4.26M agg_country.csv into the standard dashboard geo schema."""
    g = agg_country.copy()
    g['country_name'] = g['country'].map(get_country_name)
    g['iso3'] = g['country'].map(lambda c: COUNTRY_ISO3.get(str(c)))
    g = g.rename(columns={
        'trending_entries': 'videos',
        'dedup_total_views': 'total_views',
        'median_engagement': 'engagement',
    })
    return g


def _prepare_full_language_frame(agg_lang, code_col, collapse_locales):
    """Map Spark's full-4.26M agg_language/agg_base_language CSV into dashboard language schema."""
    g = agg_lang.copy()
    mapper = get_base_language_name if collapse_locales else get_language_name
    g['language_name'] = g[code_col].map(mapper)
    # Collapse duplicate display names (e.g. 'und' & 'Unknown' -> 'Unknown', 'zh-CN' & 'zh-Hans')
    g = g.groupby('language_name', as_index=False).agg(
        videos=('trending_entries', 'sum'),
        unique_videos=('unique_videos', 'sum'),
        total_views=('dedup_total_views', 'sum'),
        median_views=('median_views', 'median'),
        engagement=('median_engagement', 'median'),
        median_rank=('median_rank', 'median'),
    )
    return g


# --- CHART HELPERS ---
def style_fig(fig, height):
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=height,
        margin=dict(l=4, r=12, t=8, b=4),
        font=dict(family=FONT, size=12, color=INK_2),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, size=13, color=INK)),
        showlegend=False,
        bargap=0.35,
        barcornerradius=4,
    )
    axis = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED),
                title_font=dict(color=MUTED, size=12), exponentformat='B')
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart(fig, key=None, selectable=False):
    if selectable:
        return st.plotly_chart(
            fig, width='stretch', theme=None, config={'displayModeBar': False},
            on_select='rerun', selection_mode='points', key=key,
        )
    st.plotly_chart(fig, width='stretch', theme=None, config={'displayModeBar': False}, key=key)
    return None


def chart_heading(title, subtitle=None, badge=None):
    b_html = f'<span class="chip-spark">{html.escape(badge)}</span>' if badge else ''
    st.markdown(f'<div class="chart-title">{html.escape(title)}{b_html}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="chart-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def hbar(data, label_col, value_col, highlights=None, value_title='', hover_extra=None, height=420,
         color=ACCENT, color_map=None, value_formatter=fmt_num):
    """Horizontal bar chart, largest at the top, supporting multi-label highlights."""
    data = data.dropna(subset=[value_col]).sort_values(value_col)
    hl_set = set(highlights) if highlights else set()
    base = [color_map.get(lbl, OTHER_GREY) if color_map else color for lbl in data[label_col]]
    if not hl_set:
        colors = base
    else:
        colors = [
            (CORAL if b in (OTHER_GREY, UNKNOWN_GREY) else b) if lbl in hl_set else DIMMED
            for lbl, b in zip(data[label_col], base)
        ]
    custom = np.stack(
        [data[value_col].map(value_formatter)] + [data[c] for c, _ in (hover_extra or [])],
        axis=-1,
    )
    extra = ''.join(f'<br>{name}: %{{customdata[{i + 1}]}}' for i, (_, name) in enumerate(hover_extra or []))
    fig = go.Figure(go.Bar(
        x=data[value_col], y=data[label_col].astype(str), orientation='h',
        marker=dict(color=colors, line=dict(width=0)), customdata=custom,
        hovertemplate=f'<b>%{{y}}</b><br>{value_title}: %{{customdata[0]}}{extra}<extra></extra>',
    ))
    style_fig(fig, height)
    fig.update_xaxes(title_text=value_title, showgrid=True)
    fig.update_yaxes(showgrid=False, ticksuffix='  ', tickfont=dict(color=INK_2))
    return fig


def language_colors(stats):
    """Identity colours for the top three named languages in this scope; the rest are grey."""
    named = stats[stats['language_name'] != 'Unknown'].nlargest(len(LANG_COLORS), 'total_views')
    cmap = dict(zip(named['language_name'], LANG_COLORS))
    cmap['Unknown'] = UNKNOWN_GREY
    return cmap


def legend(items):
    st.markdown('<div class="legend">' + ''.join(
        f'<span><i style="background:{color}"></i>{html.escape(str(name))}</span>' for name, color in items
    ) + '</div>', unsafe_allow_html=True)


def table_view(data, columns, label='View as table'):
    with st.expander(label):
        st.dataframe(data, hide_index=True, width='stretch', column_config=columns)


def insight_card(label, value, note_html):
    st.markdown(f"""
    <div class="insight">
        <div class="insight-label">{label}</div>
        <div class="insight-value">{html.escape(str(value))}</div>
        <div class="insight-note">{note_html}</div>
    </div>""", unsafe_allow_html=True)


def queue_filter_click(target_key, clicked_value, source_id):
    """Safely toggle a filter from a Plotly click event via a pending state rerun."""
    click_sig = f'{source_id}:{clicked_value}'
    if st.session_state.get('_last_click_sig') == click_sig:
        return
    st.session_state['_last_click_sig'] = click_sig
    st.session_state['_pending_filter'] = (target_key, clicked_value)
    st.rerun()


# --- LOAD DATA & ARTIFACTS ---
try:
    df = load_data()
except Exception as e:
    st.error(f"Data loading error: {e}")
    st.stop()
if df.empty:
    st.error("Failed to load data. Please check yt_trending_sample.csv.")
    st.stop()

artifacts = load_artifacts()
pipe_summary = artifacts['pipeline_summary']
quality_report = artifacts['ingestion_quality']
forecast_metrics = artifacts['forecast_metrics']


# --- SIDEBAR: PROJECT INFO (live from Spark artifacts) ---
with st.sidebar:
    st.markdown('<div class="side-title">YouTube Global Trends Analytics</div>', unsafe_allow_html=True)
    raw_rows_str = f"{pipe_summary['raw_rows']:,}" if pipe_summary else "~4.3M"
    n_ctry_str = str(pipe_summary['unique_countries']) if pipe_summary else str(df['country_name'].nunique())
    st.markdown(
        f"""<div class="side-text">A Big Data project analysing what trends on YouTube
        across <b>{n_ctry_str} countries</b>, from a 5.5 GB dataset of <b>{raw_rows_str}</b> trending records.</div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Technology</div>', unsafe_allow_html=True)
    st.markdown("""
    <span class="tech-badge">Apache Spark</span><span class="tech-badge">PySpark</span>
    <span class="tech-badge">Spark MLlib</span><span class="tech-badge">Parquet</span>
    <span class="tech-badge">Streamlit</span><span class="tech-badge">Plotly</span>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-label">View-count forecast (Spark MLlib)</div>', unsafe_allow_html=True)
    if forecast_metrics and forecast_metrics.get('horizons'):
        cards_html = []
        for h_key in sorted(forecast_metrics['horizons'].keys(), key=int):
            h_data = forecast_metrics['horizons'][h_key]
            best_k = h_data['best_model_key']
            best_m = h_data['models'][best_k]
            base_m = h_data['baselines']['no_change']
            drop_pct = (1.0 - best_m['median_ape_pct'] / max(base_m['median_ape_pct'], 1e-6)) * 100.0
            mt = ' style="margin-top:8px;"' if cards_html else ''
            cards_html.append(
                f'<div class="big"{mt}>{best_m["median_ape_pct"]:.2f}% median error</div>'
                f'<div class="small">{h_key} day{"s" if int(h_key) != 1 else ""} ahead · '
                f'{html.escape(best_m["display_name"])}</div>'
                f'<div class="good">▼ {drop_pct:.0f}% lower error than no-change ({base_m["median_ape_pct"]:.1f}%)</div>'
            )
            pc = h_data.get('persistence_classifier')
            if pc:
                cards_html.append(
                    f'<div class="small">Persistence classifier: <b>{pc["auc_roc"]:.3f} AUC-ROC</b> '
                    f'({pc["accuracy_pct"]:.1f}% acc)</div>'
                )
        st.markdown('<div class="side-card">' + ''.join(cards_html) + '</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="side-card">
            <div class="big">Run spark_forecast.py</div>
            <div class="small">Export live Spark MLlib metrics to populate forecast cards.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="side-label">About the data</div>', unsafe_allow_html=True)
    if pipe_summary:
        st.markdown(
            f"""<div class="side-text">
            <b>Unfiltered views</b> use exact full-dataset Spark aggregates over
            <b>{pipe_summary['filtered_rows']:,}</b> entries &amp; <b>{pipe_summary['unique_videos']:,}</b> unique videos
            ({pipe_summary['min_snapshot_date']} to {pipe_summary['max_snapshot_date']}).<br>
            <b>Cross-filtered views</b> use a <b>{len(df):,}</b>-row video-cluster-stratified sample
            ({df['video_key'].nunique():,} intact unique videos). View counts are global per video and deduplicated.</div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""<div class="side-text">
            Interactive explorer uses <b>{len(df):,}</b> trending entries.
            View counts are global per video and deduplicated.</div>""",
            unsafe_allow_html=True,
        )

    if quality_report:
        qc = quality_report.get('quality_checks', {})
        with st.expander("Spark data quality audit"):
            st.caption(f"Validated {quality_report['total_rows']:,} rows on {quality_report['generated_at_utc'][:10]}")
            st.write(f"- Corrupt CSV rows: **{quality_report.get('corrupt_rows', 0):,}**")
            st.write(f"- Duplicate `(video, day, country)` keys: **{qc.get('duplicate_video_day_country_keys', 0):,}**")
            st.write(f"- Negative views / likes / comments: **{qc.get('neg_views', 0)} / {qc.get('neg_likes', 0)} / {qc.get('neg_comments', 0)}**")
            st.write(f"- Zero-view rows filtered out: **{qc.get('zero_or_neg_views', 0):,}**")

    st.markdown('<div class="side-label">Contact</div>', unsafe_allow_html=True)
    st.markdown("""<div class="side-text"><b>Hemanth Raj</b><br>
        <a href="https://github.com/Hemanthraj09">GitHub</a> ·
        <a href="https://www.linkedin.com/in/hemanthrajmv">LinkedIn</a></div>""", unsafe_allow_html=True)


# --- HEADER ---
has_snapshot_dates = df['snapshot_date'].notna().any()
date_col = 'snapshot_date' if has_snapshot_dates else 'publish_date'
dates_clean = df[date_col].dropna()
date_label = 'Trending' if has_snapshot_dates else 'Published'

st.markdown('<div class="hero-title">YouTube Global Trends Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">What trends on YouTube across 113 countries — powered by Apache Spark, Spark MLlib &amp; Streamlit</div>',
            unsafe_allow_html=True)

hero_chips = []
if pipe_summary:
    hero_chips.append(
        f'<span class="chip-accent">Full Spark Parquet: {pipe_summary["raw_rows"]:,} records · '
        f'{pipe_summary["unique_videos"]:,} unique videos</span>'
    )
hero_chips.extend([
    f'<span class="chip">{len(df):,} video-cluster sample entries ({df["video_key"].nunique():,} unique videos)</span>',
    f'<span class="chip">{df["country_name"].nunique()} countries</span>',
])
if not dates_clean.empty:
    hero_chips.append(f'<span class="chip">{date_label} {dates_clean.min():%b %Y} – {dates_clean.max():%b %Y}</span>')
st.markdown('<div class="chips">' + ''.join(hero_chips) + '</div>', unsafe_allow_html=True)


# --- FILTER STATE INITIALIZATION (Locale Toggle + Query Params + Click-to-Filter) ---
def _on_locale_toggle():
    st.session_state['lang_filter'] = []
    st.session_state.pop('_last_click_sig', None)


if 'collapse_locales_toggle' not in st.session_state:
    st.session_state['collapse_locales_toggle'] = True

collapse_locales = st.session_state['collapse_locales_toggle']
active_lang_col = 'base_language_name' if collapse_locales else 'language_name'

all_countries_list = sorted(df['country_name'].unique().tolist())
all_langs_list = sorted(df[active_lang_col].unique().tolist())
all_months = sorted(
    df[date_col].dropna().dt.tz_localize(None).dt.to_period('M').astype(str).unique().tolist()
    if getattr(df[date_col].dt, 'tz', None) is not None
    else df[date_col].dropna().dt.to_period('M').astype(str).unique().tolist()
)

if '_filters_initialized' not in st.session_state:
    qp = st.query_params
    init_regions = [r for r in qp.get('regions', '').split(',') if r in all_countries_list]
    init_langs = [l for l in qp.get('langs', '').split(',') if l in all_langs_list]
    init_rank = qp.get('rank', 'All ranks (1–50)')
    if init_rank not in RANK_TIERS:
        init_rank = 'All ranks (1–50)'
    st.session_state['region_filter'] = init_regions
    st.session_state['lang_filter'] = init_langs
    st.session_state['rank_filter'] = init_rank
    st.session_state['_filters_initialized'] = True

# Apply any pending chart click safely before widget instantiation
pending = st.session_state.pop('_pending_filter', None)
if pending is not None:
    target_key, clicked_val = pending
    valid_pool = all_countries_list if target_key == 'region_filter' else all_langs_list
    if clicked_val in valid_pool:
        current = list(st.session_state.get(target_key, []))
        if clicked_val in current:
            current.remove(clicked_val)
        else:
            current.append(clicked_val)
        st.session_state[target_key] = current


def reset_filters():
    st.session_state['region_filter'] = []
    st.session_state['lang_filter'] = []
    st.session_state['rank_filter'] = 'All ranks (1–50)'
    if len(all_months) >= 2:
        st.session_state['month_filter'] = (all_months[0], all_months[-1])
    st.session_state.pop('_last_click_sig', None)


# --- FILTERS BAR ---
st.markdown('<div class="section-label">Filters · click any map country, bar, or scatter dot to cross-filter</div>',
            unsafe_allow_html=True)
f1, f2, f3, f4 = st.columns([3.2, 3.2, 2.0, 1.0], vertical_alignment='bottom')
with f1:
    selected_countries = st.multiselect(
        "Regions (leave empty for all)", all_countries_list, key='region_filter',
        placeholder="All 113 countries (select 2+ to compare)",
    )
with f2:
    selected_langs = st.multiselect(
        "Languages (leave empty for all)", all_langs_list, key='lang_filter',
        placeholder="All base languages" if collapse_locales else "All regional locales",
    )
with f3:
    selected_rank_label = st.selectbox("Daily rank tier", list(RANK_TIERS.keys()), key='rank_filter')
with f4:
    default_months = (all_months[0], all_months[-1]) if len(all_months) >= 2 else None
    is_default_months = (
        len(all_months) < 2
        or st.session_state.get('month_filter', default_months) == default_months
    )
    st.button(
        "Reset", on_click=reset_filters, width='stretch',
        disabled=(
            not selected_countries
            and not selected_langs
            and selected_rank_label == 'All ranks (1–50)'
            and is_default_months
        ),
    )

selected_months = None
if len(all_months) >= 2:
    d1, d2, d3 = st.columns([4.6, 2.4, 2.4], vertical_alignment='bottom')
    with d1:
        selected_months = st.select_slider(
            f"{date_label} month range",
            options=all_months,
            value=(all_months[0], all_months[-1]),
            key='month_filter',
        )
    with d2:
        st.toggle(
            "Group locales (en-US → English)",
            key='collapse_locales_toggle',
            on_change=_on_locale_toggle,
            help="Collapses BCP-47 tags like en-US, en-GB, en-IN into English so shares are not fragmented.",
        )
else:
    d3 = st.container()

# Sync filters to URL query params so views are shareable
qp_updates = {}
if selected_countries:
    qp_updates['regions'] = ','.join(selected_countries)
if selected_langs:
    qp_updates['langs'] = ','.join(selected_langs)
if selected_rank_label != 'All ranks (1–50)':
    qp_updates['rank'] = selected_rank_label
for k in ('regions', 'langs', 'rank'):
    if k in qp_updates:
        if st.query_params.get(k) != qp_updates[k]:
            st.query_params[k] = qp_updates[k]
    elif k in st.query_params:
        del st.query_params[k]

# Apply rank & date filters globally first
base_df = df
rank_cap = RANK_TIERS[selected_rank_label]
if rank_cap is not None and base_df['daily_rank'].notna().any():
    base_df = base_df[base_df['daily_rank'] <= rank_cap]

is_custom_month_range = False
if isinstance(selected_months, (tuple, list)) and len(selected_months) == 2:
    m_start, m_end = selected_months
    if (m_start, m_end) != (all_months[0], all_months[-1]):
        is_custom_month_range = True
        dt_series = base_df[date_col]
        if getattr(dt_series.dt, 'tz', None) is not None:
            dt_series = dt_series.dt.tz_localize(None)
        ym = dt_series.dt.to_period('M').astype(str)
        base_df = base_df[(ym >= m_start) & (ym <= m_end)]

is_base_unfiltered = (rank_cap is None) and (not is_custom_month_range)
is_completely_unfiltered = is_base_unfiltered and (not selected_countries) and (not selected_langs)

# Cross-filtering: geo charts show all regions filtered by languages; language charts show all languages filtered by regions
by_lang = base_df if not selected_langs else base_df[base_df[active_lang_col].isin(selected_langs)]
by_country = base_df if not selected_countries else base_df[base_df['country_name'].isin(selected_countries)]
fdf = by_lang if not selected_countries else by_lang[by_lang['country_name'].isin(selected_countries)]

if len(all_months) >= 2:
    with d3:
        st.download_button(
            f"Download filtered CSV ({len(fdf):,} rows)",
            data=fdf.drop(columns=['video_key', 'channel_key', 'iso3'], errors='ignore').to_csv(index=False).encode('utf-8'),
            file_name="yt_trending_filtered.csv",
            mime="text/csv",
            width='stretch',
            disabled=fdf.empty,
        )

if fdf.empty:
    st.warning("No videos match this combination of filters. Try broadening the region, language, rank, or date range.")
    st.stop()

scope_parts = []
if selected_countries:
    scope_parts.append(', '.join(selected_countries[:3]) + (f' +{len(selected_countries) - 3}' if len(selected_countries) > 3 else ''))
if selected_langs:
    scope_parts.append(', '.join(selected_langs[:3]) + (f' +{len(selected_langs) - 3}' if len(selected_langs) > 3 else ''))
if selected_rank_label != 'All ranks (1–50)':
    scope_parts.append(selected_rank_label)
scope = ' · '.join(scope_parts) or 'All regions and languages'


# --- PRE-COMPUTE FULL-SPARK VS FILTERED TABLES (Eliminates Split-Brain) ---
use_full_overview = is_completely_unfiltered and pipe_summary is not None
use_full_geo = is_base_unfiltered and (not selected_langs) and (artifacts['agg_country'] is not None)
full_lang_artifact = artifacts['agg_base_language'] if collapse_locales else artifacts['agg_language']
full_lang_code_col = 'base_language' if collapse_locales else 'language'
use_full_lang = is_base_unfiltered and (not selected_countries) and (full_lang_artifact is not None)

geo_full_df = _prepare_full_country_frame(artifacts['agg_country']) if artifacts['agg_country'] is not None else None
geo_df = geo_full_df.copy() if use_full_geo else group_stats(by_lang, ['country_name', 'iso3'])
langs_df = (
    _prepare_full_language_frame(full_lang_artifact, full_lang_code_col, collapse_locales)
    if use_full_lang
    else group_stats(by_country, active_lang_col).rename(columns={active_lang_col: 'language_name'})
)


# --- STAT TILES (Exact 4.26M Spark when unfiltered; deduplicated cluster sample when filtered) ---
overview_badge = "Exact Full 4.26M Spark Parquet" if use_full_overview else "Video-cluster sample (filtered)"
st.markdown(
    f'<div class="section-label">Overview · {html.escape(scope)}'
    f'<span class="chip-spark">{overview_badge}</span></div>',
    unsafe_allow_html=True,
)
m1, m2, m3, m4, m5 = st.columns(5)
if use_full_overview:
    m1.metric(
        "Trending entries", f"{pipe_summary['filtered_rows']:,}", border=True,
        help=f"{pipe_summary['unique_videos']:,} unique videos across {pipe_summary['filtered_rows']:,} entries (view_count > 5K)",
    )
    m2.metric(
        "Deduplicated views", fmt_num(pipe_summary['dedup_total_views']), border=True,
        help="Sum of max global views once per unique video across all 4.26M records",
    )
    m3.metric(
        "Median global views", fmt_num(pipe_summary['median_views']), border=True,
        help="Typical worldwide views of a trending video entry (half have more, half fewer)",
    )
    m4.metric(
        "Median engagement", f"{pipe_summary['median_engagement']:.2f}%", border=True,
        help="Median of (likes + comments) ÷ views across all 4.25M filtered entries",
    )
    m5.metric(
        "Unique channels", f"{pipe_summary['unique_channels']:,}", border=True,
        help=f"Median time to trend: {pipe_summary.get('median_time_to_trend_days', 5):.0f} days",
    )
else:
    unique_vid_count = int(fdf['video_key'].nunique())
    dedup_views = deduplicated_total_views(fdf)
    median_rank = fdf['daily_rank'].median()
    m1.metric(
        "Trending entries", f"{len(fdf):,}", border=True,
        help=f"{unique_vid_count:,} unique videos across {len(fdf):,} sampled country-day entries",
    )
    m2.metric(
        "Deduplicated views", fmt_num(dedup_views), border=True,
        help="Sum of max global views once per unique video in this filtered slice",
    )
    m3.metric(
        "Median global views", fmt_num(fdf['view_count'].median()), border=True,
        help="Typical worldwide views of trending videos in this selection",
    )
    m4.metric(
        "Median engagement", f"{fdf['engagement_rate'].median():.2f}%", border=True,
        help="Median of (likes + comments) ÷ views",
    )
    m5.metric(
        "Channels", f"{fdf['channel_key'].nunique():,}", border=True,
        help=(f"Median daily rank: #{median_rank:.0f}" if pd.notna(median_rank) else None),
    )


# --- KEY INSIGHTS (respond to filters, exclude 'Unknown' language, NaN-safe) ---
st.markdown('<div class="section-label">Key insights</div>', unsafe_allow_html=True)
i1, i2, i3 = st.columns(3)

with i1:
    if len(selected_countries) != 1:
        cs_src = geo_df if not selected_countries else geo_df[geo_df['country_name'].isin(selected_countries)]
        cs = cs_src[cs_src['videos'] >= MIN_GROUP] if (cs_src['videos'] >= MIN_GROUP).any() else cs_src
        # Prefer spread-normalized views when available so small import-heavy markets don't mislead
        if 'median_views_per_country' in cs.columns and cs['median_views_per_country'].notna().any():
            top = safe_idxmax(cs, 'median_views_per_country')
            if top is not None:
                insight_card(
                    "Highest views per country reached", top['country_name'],
                    f"<b>{fmt_num(top['median_views_per_country'])}</b> median views/country "
                    f"(<b>{fmt_num(top['median_views'])}</b> global median · "
                    f"{top['global_hit_share']:.0f}% global hits)",
                )
        else:
            top = safe_idxmax(cs, 'median_views')
            if top is not None:
                insight_card(
                    "Highest median global views", top['country_name'],
                    f"Trending videos here have a <b>{fmt_num(top['median_views'])}</b> worldwide median "
                    f"across {plural(int(top['unique_videos']), 'unique video', 'unique videos')}",
                )
    else:
        ch = group_stats(fdf, 'channel_name')
        top = safe_idxmax(ch, 'total_views')
        if top is not None:
            insight_card(
                f"Top channel in {selected_countries[0]}", top['channel_name'],
                f"<b>{fmt_num(top['total_views'])}</b> deduplicated global views across "
                f"{plural(int(top['unique_videos']), 'unique video', 'unique videos')}",
            )

with i2:
    # Exclude 'Unknown' from Dominant Language (note Unknown share transparently)
    ls_scope = langs_df if not selected_countries else group_stats(fdf, active_lang_col).rename(columns={active_lang_col: 'language_name'})
    total_lang_views = max(ls_scope['total_views'].sum(), 1)
    unk_rows = ls_scope[ls_scope['language_name'] == 'Unknown']
    unk_share = float(unk_rows['total_views'].sum()) / total_lang_views * 100.0 if not unk_rows.empty else 0.0
    named_ls = ls_scope[ls_scope['language_name'] != 'Unknown']
    if named_ls.empty:
        named_ls = ls_scope

    if len(selected_langs) != 1:
        top = safe_idxmax(named_ls, 'total_views')
        if top is not None:
            named_denom = max(named_ls['total_views'].sum(), 1)
            share_named = top['total_views'] / named_denom * 100.0
            unk_note = f" ({unk_share:.0f}% untagged/Unknown excluded)" if unk_share >= 1.0 else ""
            insight_card(
                "Dominant named language", top['language_name'],
                f"<b>{share_named:.0f}%</b> of language-tagged deduplicated views"
                f"{unk_note}",
            )
    else:
        denom = deduplicated_total_views(by_country)
        share = (deduplicated_total_views(fdf) / denom * 100.0) if denom > 0 else 0.0
        where = html.escape(', '.join(selected_countries[:2])) if selected_countries else 'all regions'
        insight_card(
            "Share of deduplicated views", fmt_pct(share),
            f"of views in {where} come from <b>{html.escape(selected_langs[0])}</b> videos",
        )

with i3:
    overall_eng = pipe_summary['median_engagement'] if use_full_overview else fdf['engagement_rate'].median()
    if len(selected_langs) != 1:
        min_lang_entries = 1000 if use_full_lang else MIN_GROUP
        min_lang_unique = 100 if use_full_lang else 5
        ls_eng = named_ls[(named_ls['videos'] >= min_lang_entries) & (named_ls['unique_videos'] >= min_lang_unique)]
        if ls_eng.empty:
            ls_eng = named_ls[named_ls['videos'] >= MIN_GROUP] if (named_ls['videos'] >= MIN_GROUP).any() else named_ls
        top = safe_idxmax(ls_eng, 'engagement')
        if top is not None:
            insight_card(
                "Most engaging named language", top['language_name'],
                f"Median engagement <b>{top['engagement']:.2f}%</b> "
                f"vs {overall_eng:.2f}% overall ({int(top['unique_videos']):,} unique videos)",
            )
    else:
        ch = group_stats(fdf, 'channel_name', MIN_CHANNEL_VIDEOS)
        if ch.empty:
            ch = group_stats(fdf, 'channel_name')
        top = safe_idxmax(ch, 'engagement')
        if top is not None:
            insight_card(
                "Most engaging channel", top['channel_name'],
                f"Median engagement <b>{top['engagement']:.2f}%</b> "
                f"vs {overall_eng:.2f}% overall",
            )

st.write("")


# --- TABS (4 sections) ---
tab_geo, tab_content, tab_top, tab_forecast = st.tabs([
    "🌍 Geographic Insights",
    "📊 Content Analysis",
    "🏆 Top Performers & Trends",
    "🔮 Forecast & Persistence (Spark MLlib)",
])

COMMON_COLUMNS = {
    'videos': st.column_config.NumberColumn('Trending entries', format='%d'),
    'unique_videos': st.column_config.NumberColumn('Unique videos', format='%d'),
    'total_views': st.column_config.NumberColumn('Deduplicated global views', format='compact'),
    'median_views': st.column_config.NumberColumn('Median global views', format='compact'),
    'engagement': st.column_config.NumberColumn('Median engagement', format='%.2f%%'),
    'median_rank': st.column_config.NumberColumn('Median rank', format='#%.0f'),
}


# ==============================================================================
# TAB 1: GEOGRAPHIC INSIGHTS
# ==============================================================================
with tab_geo:
    GEO_METRICS = {
        'Median global views': ('median_views', fmt_num, True, 'Median global views'),
    }
    if 'median_views_per_country' in geo_df.columns:
        GEO_METRICS['Views per country reached'] = (
            'median_views_per_country', fmt_num, True, 'Median views ÷ countries reached',
        )
    if 'local_median_views' in geo_df.columns:
        GEO_METRICS['Local-only median views'] = (
            'local_median_views', fmt_num, True, 'Local-only video median views',
        )
    GEO_METRICS.update({
        'Deduplicated global views': ('total_views', fmt_num, True, 'Deduplicated global views'),
        'Engagement (%)': ('engagement', lambda v: f'{v:.2f}%', False, 'Median engagement (%)'),
        'Trending entries': ('videos', lambda v: f'{int(v):,}', False, 'Trending entries'),
    })

    geo_metric_label = st.segmented_control(
        "Map & ranking metric",
        options=list(GEO_METRICS.keys()),
        default='Median global views',
        key='geo_metric_ctrl',
    ) or 'Median global views'
    geo_col, geo_fmt, geo_use_log, geo_axis_title = GEO_METRICS[geo_metric_label]

    ranked = geo_df[geo_df['videos'] >= MIN_GROUP] if (geo_df['videos'] >= MIN_GROUP).any() else geo_df
    geo_badge = "Full 4.26M Spark Parquet" if use_full_geo else "Video-cluster sample"
    note = f" · {', '.join(selected_langs[:2])} videos" if selected_langs else ""
    domain_note = (
        "view_count is worldwide cumulative views per video — import-heavy markets trend global mega-hits, "
        "so switch to 'Views per country reached' or 'Local-only median views' to inspect domestic scale."
        if geo_col in ('median_views', 'total_views') else
        f"Click any country on the map to filter{note}."
    )

    chart_heading(f"{geo_axis_title}, by country", domain_note, badge=geo_badge)
    mapped = geo_df.dropna(subset=['iso3', geo_col]).copy()
    if geo_use_log:
        z_vals = np.log10(np.maximum(mapped[geo_col].astype(float), 1.0))
        cb_cfg = dict(
            title=dict(text=geo_axis_title, font=dict(color=MUTED, size=12)),
            tickvals=[4, 5, 6, 7, 8, 9, 10, 11],
            ticktext=['10K', '100K', '1M', '10M', '100M', '1B', '10B', '100B'],
            tickfont=dict(color=MUTED), outlinewidth=0, thickness=10, len=0.7, x=1.0,
        )
    else:
        z_vals = mapped[geo_col].astype(float)
        cb_cfg = dict(
            title=dict(text=geo_axis_title, font=dict(color=MUTED, size=12)),
            tickfont=dict(color=MUTED), outlinewidth=0, thickness=10, len=0.7, x=1.0,
        )

    fig_map = go.Figure(go.Choropleth(
        locations=mapped['iso3'],
        z=z_vals,
        colorscale=[[i / (len(SEQ_RAMP) - 1), c] for i, c in enumerate(SEQ_RAMP)],
        marker=dict(line=dict(color=PAGE_BG, width=0.5)),
        customdata=np.stack([
            mapped['country_name'].astype(str),
            mapped[geo_col].map(geo_fmt),
            mapped['videos'].astype(int),
            mapped['unique_videos'].astype(int),
            mapped['total_views'].map(fmt_num),
        ], axis=-1),
        hovertemplate=(
            f'<b>%{{customdata[0]}}</b><br>{geo_axis_title}: %{{customdata[1]}}'
            '<br>Trending entries: %{customdata[2]:,} (%{customdata[3]:,} unique)'
            '<br>Deduplicated global views: %{customdata[4]}<extra></extra>'
        ),
        colorbar=cb_cfg,
    ))
    if selected_countries:
        sel_rows = mapped[mapped['country_name'].isin(selected_countries)]
        if not sel_rows.empty:
            fig_map.add_trace(go.Choropleth(
                locations=sel_rows['iso3'], z=[0] * len(sel_rows), showscale=False, hoverinfo='skip',
                colorscale=[[0, 'rgba(0,0,0,0)'], [1, 'rgba(0,0,0,0)']],
                marker=dict(line=dict(color=INK, width=2.2)),
            ))
    style_fig(fig_map, 460)
    fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0), geo=dict(
        bgcolor='rgba(0,0,0,0)', showframe=False, showcoastlines=False, showocean=False,
        showland=True, landcolor=NO_DATA, showcountries=True, countrycolor=PAGE_BG,
        projection_type='natural earth', lataxis_range=[-58, 85],
    ))
    map_ev = show_chart(fig_map, key='geo_map_chart', selectable=True)
    if map_ev and map_ev.selection and map_ev.selection.get('points'):
        cd = map_ev.selection['points'][0].get('customdata')
        if cd and len(cd) > 0:
            queue_filter_click('region_filter', str(cd[0]), 'geo_map')

    # Side-by-side comparison panel when 2+ countries are selected
    if len(selected_countries) >= 2:
        comp = geo_df[geo_df['country_name'].isin(selected_countries)].sort_values(geo_col, ascending=False)
        if not comp.empty:
            chart_heading("Selected regions — side-by-side comparison",
                          "Compare global median views, spread-normalized views, engagement, and rank")
            comp_cols = {'country_name': st.column_config.TextColumn('Country'), **COMMON_COLUMNS}
            if 'median_views_per_country' in comp.columns:
                comp_cols['median_views_per_country'] = st.column_config.NumberColumn('Views / country', format='compact')
            if 'local_median_views' in comp.columns:
                comp_cols['local_median_views'] = st.column_config.NumberColumn('Local-only median', format='compact')
            if 'global_hit_share' in comp.columns:
                comp_cols['global_hit_share'] = st.column_config.NumberColumn('Global-hit share', format='%.1f%%')
            st.dataframe(
                comp.drop(columns=['iso3', 'country'], errors='ignore'),
                hide_index=True, width='stretch', column_config=comp_cols,
            )

    top_c = ranked.dropna(subset=[geo_col]).nlargest(15, geo_col)
    if selected_countries:
        missing_sel = [c for c in selected_countries if c not in top_c['country_name'].values]
        if missing_sel:
            top_c = pd.concat([top_c, geo_df[geo_df['country_name'].isin(missing_sel)]])
    chart_heading(
        f"Top 15 countries by {geo_axis_title.lower()}",
        f"Countries with at least {MIN_GROUP} trending entries; click any bar to filter",
        badge=geo_badge,
    )
    bar_ev = show_chart(
        hbar(
            top_c, 'country_name', geo_col, highlights=selected_countries, color=CORAL,
            value_title=geo_axis_title, value_formatter=geo_fmt,
            hover_extra=[('videos', 'Trending entries'), ('unique_videos', 'Unique videos')],
            height=440,
        ),
        key='geo_top_bar', selectable=True,
    )
    if bar_ev and bar_ev.selection and bar_ev.selection.get('points'):
        clicked_ctry = bar_ev.selection['points'][0].get('y')
        if clicked_ctry:
            queue_filter_click('region_filter', str(clicked_ctry), 'geo_bar')

    # Domain explanation scatter: WHY import-heavy markets have higher median global views!
    if geo_full_df is not None and 'global_hit_share' in geo_full_df.columns:
        st.write("")
        sc_g = geo_full_df.dropna(subset=['global_hit_share', 'median_views']).copy()
        callout = {'Norway', 'Malta', 'Malaysia', 'Pakistan', 'Japan', 'Germany',
                   'Brazil', 'India', 'United States', 'South Korea', 'Bangladesh', 'Nigeria'}
        callout.update(selected_countries)
        chart_heading(
            "Why smaller markets show higher median views: Global-hit share vs. Median global views",
            "Markets importing international mega-hits (5+ countries) cluster upper-right; "
            "large domestic markets (Japan, Germany, Brazil) trend local creators with lower global view counts",
            badge="Full 4.26M Spark Parquet",
        )
        fig_gs = go.Figure(go.Scatter(
            x=sc_g['global_hit_share'],
            y=sc_g['median_views'],
            mode='markers+text',
            text=[c if c in callout else '' for c in sc_g['country_name']],
            textposition='top center',
            textfont=dict(color=INK_2, size=11),
            marker=dict(
                size=[13 if c in selected_countries else (10 if c in callout else 7) for c in sc_g['country_name']],
                color=[CORAL if c in selected_countries else (ACCENT if c in callout else OTHER_GREY)
                       for c in sc_g['country_name']],
                line=dict(color=PAGE_BG, width=1.5),
            ),
            customdata=np.stack([
                sc_g['country_name'].astype(str),
                sc_g['median_views'].map(fmt_num),
                sc_g['local_median_views'].map(fmt_num) if 'local_median_views' in sc_g.columns else sc_g['median_views'].map(fmt_num),
                sc_g['local_only_share'].map(lambda v: f'{v:.1f}%'),
            ], axis=-1),
            hovertemplate=(
                '<b>%{customdata[0]}</b><br>Global-hit share (5+ countries): %{x:.1f}%'
                '<br>Median global views: %{customdata[1]}'
                '<br>Local-only median views: %{customdata[2]}'
                '<br>Local-only share: %{customdata[3]}<extra></extra>'
            ),
        ))
        style_fig(fig_gs, 380)
        fig_gs.update_xaxes(title_text='Global-hit share (% of trending entries also trending in 5+ countries)', ticksuffix='%')
        fig_gs.update_yaxes(type='log', title_text='Median global views (log scale)',
                            tickvals=[1e5, 3e5, 1e6, 3e6, 1e7, 3e7],
                            ticktext=['100K', '300K', '1M', '3M', '10M', '30M'])
        gs_ev = show_chart(fig_gs, key='geo_global_vs_views', selectable=True)
        if gs_ev and gs_ev.selection and gs_ev.selection.get('points'):
            cd = gs_ev.selection['points'][0].get('customdata')
            if cd and len(cd) > 0:
                queue_filter_click('region_filter', str(cd[0]), 'geo_scatter')

        st.write("")
        c_left, c_right = st.columns(2, gap='large')
        with c_left:
            most_global = geo_full_df.nlargest(10, 'global_hit_share')
            chart_heading("Most internationally synced markets",
                          "Share of trending entries also trending in 5+ countries globally",
                          badge="Full 4.26M Spark Parquet")
            show_chart(hbar(
                most_global, 'country_name', 'global_hit_share',
                highlights=selected_countries, color=ACCENT,
                value_title='Global-hit share (%)', value_formatter=lambda v: f'{v:.1f}%',
                hover_extra=[('unique_videos', 'Unique videos'), ('videos', 'Entries')],
                height=340,
            ), key='cb_global_bar')
        with c_right:
            most_local = geo_full_df.nlargest(10, 'local_only_share')
            chart_heading("Most locally driven markets",
                          "Share of trending entries trending exclusively in that single country",
                          badge="Full 4.26M Spark Parquet")
            show_chart(hbar(
                most_local, 'country_name', 'local_only_share',
                highlights=selected_countries, color=TEAL,
                value_title='Local-only share (%)', value_formatter=lambda v: f'{v:.1f}%',
                hover_extra=[('unique_videos', 'Unique videos'), ('videos', 'Entries')],
                height=340,
            ), key='cb_local_bar')

    geo_tbl_cols = {'country_name': st.column_config.TextColumn('Country'), **COMMON_COLUMNS}
    if 'median_views_per_country' in geo_df.columns:
        geo_tbl_cols['median_views_per_country'] = st.column_config.NumberColumn('Views / country', format='compact')
    if 'local_median_views' in geo_df.columns:
        geo_tbl_cols['local_median_views'] = st.column_config.NumberColumn('Local-only median', format='compact')
    table_view(geo_df.drop(columns=['iso3', 'country'], errors='ignore').sort_values(geo_col, ascending=False), geo_tbl_cols)


# ==============================================================================
# TAB 2: CONTENT ANALYSIS
# ==============================================================================
with tab_content:
    LANG_METRICS = {
        'Deduplicated views': ('total_views', fmt_num, 'Deduplicated global views'),
        'Median global views': ('median_views', fmt_num, 'Median global views'),
        'Engagement (%)': ('engagement', lambda v: f'{v:.2f}%', 'Median engagement (%)'),
        'Trending entries': ('videos', lambda v: f'{int(v):,}', 'Trending entries'),
    }
    lang_metric_label = st.segmented_control(
        "Language ranking metric",
        options=list(LANG_METRICS.keys()),
        default='Deduplicated views',
        key='lang_metric_ctrl',
    ) or 'Deduplicated views'
    lang_col, lang_fmt, lang_axis_title = LANG_METRICS[lang_metric_label]

    lang_badge = "Full 4.26M Spark Parquet" if use_full_lang else "Video-cluster sample"
    locale_mode_str = "base languages (BCP-47 grouped)" if collapse_locales else "regional locales"
    lang_cmap = language_colors(langs_df)
    where = f" in {', '.join(selected_countries[:2])}" if selected_countries else ""
    if not selected_langs:
        legend([(name, color) for name, color in lang_cmap.items() if name in set(langs_df['language_name'])]
               + [('Other languages', OTHER_GREY)])
    else:
        legend([(l, lang_cmap.get(l, CORAL)) for l in selected_langs[:4]] + [('Other languages', DIMMED)])

    col1, col2 = st.columns(2, gap='large')
    with col1:
        top_l = langs_df.nlargest(12, lang_col)
        if selected_langs:
            missing_l = [l for l in selected_langs if l not in top_l['language_name'].values]
            if missing_l:
                top_l = pd.concat([top_l, langs_df[langs_df['language_name'].isin(missing_l)]])
        total_v_sum = max(langs_df['total_views'].sum(), 1)
        top_l = top_l.assign(share=lambda d: (d['total_views'] / total_v_sum * 100).round(1).astype(str) + '%')
        chart_heading(
            f"Top languages by {lang_axis_title.lower()}",
            f"Showing {locale_mode_str}{where}; click any bar to cross-filter",
            badge=lang_badge,
        )
        lang_bar_ev = show_chart(
            hbar(
                top_l, 'language_name', lang_col, highlights=selected_langs, color_map=lang_cmap,
                value_title=lang_axis_title, value_formatter=lang_fmt,
                hover_extra=[('share', 'Share of dedup views'), ('unique_videos', 'Unique videos')],
                height=440,
            ),
            key='lang_top_bar', selectable=True,
        )
        if lang_bar_ev and lang_bar_ev.selection and lang_bar_ev.selection.get('points'):
            clicked_lang = lang_bar_ev.selection['points'][0].get('y')
            if clicked_lang:
                queue_filter_click('lang_filter', str(clicked_lang), 'lang_bar')

    with col2:
        sc = langs_df[langs_df['videos'] >= SCATTER_MIN]
        chart_heading(
            "Engagement vs typical global views, by language",
            f"Languages with at least {SCATTER_MIN} trending entries{where}; click any dot to filter",
            badge=lang_badge,
        )
        if sc.empty:
            st.info("Not enough trending entries per language for this selection.")
        else:
            labelled = set(sc.nlargest(5, 'videos')['language_name']) | (set(lang_cmap) & set(sc['language_name']))
            labelled.update(selected_langs)
            pts = (sc[sc['language_name'].isin(labelled)]
                   .assign(lx=lambda d: np.log10(np.maximum(d['median_views'], 1.0))).sort_values('lx'))
            names, xs = list(pts['language_name']), list(pts['lx'])
            x_max = np.log10(np.maximum(sc['median_views'], 1.0)).max()
            positions = {}
            for i, name in enumerate(names):
                left_gap = xs[i] - xs[i - 1] if i > 0 else np.inf
                right_gap = xs[i + 1] - xs[i] if i < len(names) - 1 else np.inf
                if xs[i] >= x_max - 0.25:
                    positions[name] = 'top left'
                elif min(left_gap, right_gap) > 0.35:
                    positions[name] = 'top center'
                else:
                    positions[name] = 'top left' if right_gap < left_gap else 'top right'
            if not selected_langs:
                colors = [lang_cmap.get(l, OTHER_GREY) for l in sc['language_name']]
            else:
                colors = [lang_cmap.get(l, CORAL) if l in selected_langs else DIMMED for l in sc['language_name']]
            sizes = [13 if (l in lang_cmap or l in selected_langs) else 9 for l in sc['language_name']]
            fig_sc = go.Figure(go.Scatter(
                x=sc['median_views'], y=sc['engagement'], mode='markers+text',
                text=[l if l in labelled else '' for l in sc['language_name']],
                textposition=[positions.get(l, 'top center') for l in sc['language_name']],
                textfont=dict(color=INK_2, size=11),
                marker=dict(size=sizes, color=colors, line=dict(color=PAGE_BG, width=2)),
                customdata=np.stack([
                    sc['language_name'].astype(str),
                    sc['median_views'].map(fmt_num),
                    sc['videos'].astype(int),
                    sc['unique_videos'].astype(int),
                ], axis=-1),
                hovertemplate=(
                    '<b>%{customdata[0]}</b><br>Median global views: %{customdata[1]}'
                    '<br>Median engagement: %{y:.2f}%'
                    '<br>Trending entries: %{customdata[2]:,} (%{customdata[3]:,} unique)<extra></extra>'
                ),
            ))
            style_fig(fig_sc, 440)
            fig_sc.update_xaxes(type='log', title_text='Median global views per video (log scale)',
                                tickvals=[1e4, 1e5, 1e6, 1e7, 1e8], ticktext=['10K', '100K', '1M', '10M', '100M'])
            fig_sc.update_yaxes(title_text='Median engagement (%)', ticksuffix='%')
            sc_ev = show_chart(fig_sc, key='lang_scatter', selectable=True)
            if sc_ev and sc_ev.selection and sc_ev.selection.get('points'):
                cd = sc_ev.selection['points'][0].get('customdata')
                if cd and len(cd) > 0:
                    queue_filter_click('lang_filter', str(cd[0]), 'lang_scatter')

    # Daily rank tier breakdown (uses exact 4.26M agg_rank_tier.csv when unfiltered!)
    use_full_rank = is_completely_unfiltered and artifacts['agg_rank_tier'] is not None
    rk_agg = None
    if use_full_rank:
        rk_agg = artifacts['agg_rank_tier'].copy()
    elif fdf['daily_rank'].notna().any():
        rk = fdf.dropna(subset=['daily_rank']).copy()
        rk['rank_band'] = pd.cut(
            rk['daily_rank'],
            bins=[0, 1, 5, 10, 25, 50],
            labels=['#1', '#2–5', '#6–10', '#11–25', '#26–50'],
        )
        rk_agg = rk.groupby('rank_band', observed=True).agg(
            entries=('view_count', 'size'),
            median_views=('view_count', 'median'),
            engagement=('engagement_rate', 'median'),
            median_ttt=('time_to_trend_days', 'median'),
        ).reset_index()

    if rk_agg is not None and not rk_agg.empty:
        st.write("")
        rk_badge = "Full 4.26M Spark Parquet" if use_full_rank else "Video-cluster sample"
        r1, r2 = st.columns(2, gap='large')
        with r1:
            chart_heading("Median global views by daily trending rank tier",
                          "How #1 trending hits compare with lower trending slots",
                          badge=rk_badge)
            fig_rk = go.Figure(go.Bar(
                x=rk_agg['rank_band'].astype(str),
                y=rk_agg['median_views'],
                marker=dict(color=[CORAL if b == '#1' else ACCENT for b in rk_agg['rank_band'].astype(str)]),
                customdata=np.stack([rk_agg['median_views'].map(fmt_num), rk_agg['entries'].astype(int)], axis=-1),
                hovertemplate='<b>Rank %{x}</b><br>Median global views: %{customdata[0]}<br>Entries: %{customdata[1]:,}<extra></extra>',
            ))
            style_fig(fig_rk, 300)
            fig_rk.update_xaxes(title_text='Daily trending rank band', showgrid=False)
            fig_rk.update_yaxes(title_text='Median global views')
            show_chart(fig_rk, key='rank_views_chart')

        with r2:
            has_ttt = 'median_ttt' in rk_agg.columns and rk_agg['median_ttt'].notna().any()
            chart_heading(
                "Engagement & time-to-trend by daily rank tier",
                "Bars: median engagement (%)" + (" · Line: median days from upload to trending" if has_ttt else ""),
                badge=rk_badge,
            )
            fig_re = go.Figure()
            fig_re.add_trace(go.Bar(
                x=rk_agg['rank_band'].astype(str), y=rk_agg['engagement'],
                name='Median engagement (%)', marker=dict(color=TEAL),
                hovertemplate='<b>Rank %{x}</b><br>Median engagement: %{y:.2f}%<extra></extra>',
            ))
            if has_ttt:
                fig_re.add_trace(go.Scatter(
                    x=rk_agg['rank_band'].astype(str), y=rk_agg['median_ttt'],
                    name='Median days to trend', yaxis='y2', mode='lines+markers',
                    line=dict(color=CORAL, width=2.5), marker=dict(size=7, color=CORAL),
                    hovertemplate='<b>Rank %{x}</b><br>Median time to trend: %{y:.1f} days<extra></extra>',
                ))
            style_fig(fig_re, 300)
            fig_re.update_xaxes(title_text='Daily trending rank band', showgrid=False)
            fig_re.update_yaxes(title_text='Median engagement (%)', ticksuffix='%')
            if has_ttt:
                fig_re.update_layout(
                    yaxis2=dict(
                        title=dict(text='Days to trend', font=dict(color=CORAL, size=12)),
                        overlaying='y', side='right', showgrid=False,
                        tickfont=dict(color=CORAL), rangemode='tozero',
                    )
                )
            show_chart(fig_re, key='rank_eng_chart')

    table_view(
        langs_df.sort_values(lang_col, ascending=False),
        {'language_name': st.column_config.TextColumn('Language'), **COMMON_COLUMNS},
    )


# ==============================================================================
# TAB 3: TOP PERFORMERS & TRENDS
# ==============================================================================
with tab_top:
    has_full_top = (
        is_completely_unfiltered
        and artifacts['agg_top_videos'] is not None
        and artifacts['agg_top_channels'] is not None
    )
    t_ctrl1, t_ctrl2 = st.columns([3.5, 4.5], vertical_alignment='bottom')
    with t_ctrl1:
        top_scope = 'Interactive filtered sample'
        if has_full_top:
            top_scope = st.segmented_control(
                "Leaderboard source",
                options=['Full 4.26M Spark global', 'Interactive filtered sample'],
                default='Full 4.26M Spark global',
                key='top_scope_ctrl',
            ) or 'Full 4.26M Spark global'
    with t_ctrl2:
        search_q = st.text_input(
            "Search videos or channels",
            placeholder="Filter by title or channel name (e.g. MrBeast, Trailer, FIFA)...",
            key='top_search',
        ).strip().lower()

    col1, col2 = st.columns([4, 7], gap='large')
    with col1:
        if top_scope == 'Full 4.26M Spark global' and artifacts['agg_top_channels'] is not None:
            ch_full = artifacts['agg_top_channels'].copy()
            if search_q:
                ch_full = ch_full[ch_full['channel_name'].astype(str).str.lower().str.contains(search_q, regex=False)]
            ch_top = ch_full.nlargest(15, 'dedup_total_views')
            chart_heading(
                "Top 15 channels by deduplicated global views",
                "Grouped by channel_id (latest display name); unique-video views summed once",
                badge="Full 4.26M Spark Parquet",
            )
            if ch_top.empty:
                st.info("No channels match this search.")
            else:
                show_chart(hbar(
                    ch_top, 'channel_name', 'dedup_total_views', value_title='Deduplicated global views',
                    hover_extra=[('unique_videos', 'Unique videos'), ('countries_reached', 'Countries reached')],
                    height=500,
                ), key='top_channels_full')
        else:
            ch_src = fdf
            if search_q:
                ch_src = ch_src[ch_src['channel_name'].astype(str).str.lower().str.contains(search_q, regex=False)]
            ch = group_stats(ch_src, 'channel_key', MIN_CHANNEL_VIDEOS)
            if not ch.empty:
                name_lookup = ch_src.groupby('channel_key', observed=True)['channel_name'].last()
                ch['channel_name'] = ch['channel_key'].map(name_lookup).astype(str)
                ch = ch.nlargest(15, 'total_views')
            chart_heading(
                "Top 15 channels by deduplicated global views",
                f"Grouped by channel_id · channels with at least {MIN_CHANNEL_VIDEOS} trending entries",
                badge="Video-cluster sample",
            )
            if ch.empty:
                st.info("No channel matches this filter/search.")
            else:
                show_chart(hbar(
                    ch, 'channel_name', 'total_views', value_title='Deduplicated global views',
                    hover_extra=[('unique_videos', 'Unique videos'), ('videos', 'Trending entries')],
                    height=500,
                ), key='top_channels_sample')

    with col2:
        if top_scope == 'Full 4.26M Spark global' and artifacts['agg_top_videos'] is not None:
            vids_full = artifacts['agg_top_videos'].copy()
            if search_q:
                mask = (
                    vids_full['title'].astype(str).str.lower().str.contains(search_q, regex=False)
                    | vids_full['channel_name'].astype(str).str.lower().str.contains(search_q, regex=False)
                )
                vids_full = vids_full[mask]
            vids_full = vids_full.nlargest(30, 'max_views').copy()
            vids_full['watch_url'] = 'https://www.youtube.com/watch?v=' + vids_full['video_id'].astype(str)
            chart_heading(
                "Most-viewed trending videos",
                "Deduplicated globally with true country reach, trending days, and direct YouTube links",
                badge="Full 4.26M Spark Parquet",
            )
            st.dataframe(
                vids_full[['title', 'channel_name', 'max_views', 'median_engagement',
                           'global_countries', 'video_days_trending', 'best_rank', 'watch_url']],
                hide_index=True, width='stretch', height=500,
                column_config={
                    'title': st.column_config.TextColumn('Video', width='medium'),
                    'channel_name': st.column_config.TextColumn('Channel', width='small'),
                    'max_views': st.column_config.NumberColumn('Global views', format='compact'),
                    'median_engagement': st.column_config.NumberColumn('Engagement', format='%.2f%%'),
                    'global_countries': st.column_config.NumberColumn('Global countries', format='%d'),
                    'video_days_trending': st.column_config.NumberColumn('Days trending', format='%d'),
                    'best_rank': st.column_config.NumberColumn('Best rank', format='#%d'),
                    'watch_url': st.column_config.LinkColumn('Watch', display_text='YouTube ↗', width='small'),
                },
            )
        else:
            v_src = fdf
            if search_q:
                mask = (
                    v_src['title'].astype(str).str.lower().str.contains(search_q, regex=False)
                    | v_src['channel_name'].astype(str).str.lower().str.contains(search_q, regex=False)
                )
                v_src = v_src[mask]
            has_global_reach = 'global_countries' in v_src.columns and v_src['global_countries'].notna().any()
            agg_spec = dict(
                title=('title', 'first'),
                channel_name=('channel_name', 'first'),
                video_id=('video_id', 'first'),
                views=('view_count', 'max'),
                engagement=('engagement_rate', 'median'),
                best_rank=('daily_rank', 'min'),
                countries=('global_countries', 'max') if has_global_reach else ('country', 'nunique'),
            )
            vids = v_src.groupby('video_key', observed=True).agg(**agg_spec).reset_index().nlargest(30, 'views')
            if (vids['video_id'] != '').any():
                vids['watch_url'] = np.where(
                    vids['video_id'] != '',
                    'https://www.youtube.com/watch?v=' + vids['video_id'].astype(str),
                    None,
                )
            chart_heading("Most-viewed trending videos",
                          "Each video once, with true global country reach across all 113 countries",
                          badge="Video-cluster sample")
            disp_cols = ['title', 'channel_name', 'views', 'engagement', 'countries', 'best_rank']
            col_cfg = {
                'title': st.column_config.TextColumn('Video', width='medium'),
                'channel_name': st.column_config.TextColumn('Channel', width='small'),
                'views': st.column_config.NumberColumn('Global views', format='compact'),
                'engagement': st.column_config.NumberColumn('Engagement', format='%.2f%%'),
                'countries': st.column_config.NumberColumn('Global countries', format='%d'),
                'best_rank': st.column_config.NumberColumn('Best rank', format='#%.0f'),
            }
            if 'watch_url' in vids.columns:
                disp_cols.append('watch_url')
                col_cfg['watch_url'] = st.column_config.LinkColumn('Watch', display_text='YouTube ↗', width='small')
            st.dataframe(vids[disp_cols], hide_index=True, width='stretch', height=500, column_config=col_cfg)

    # Trending activity over time
    st.write("")
    use_full_monthly = (
        artifacts['agg_monthly'] is not None
        and top_scope == 'Full 4.26M Spark global'
    )
    if use_full_monthly:
        monthly = artifacts['agg_monthly'].copy()
        monthly['month'] = pd.to_datetime(monthly['snapshot_month'] + '-01')
        monthly = monthly.rename(columns={'trending_entries': 'videos'})
        month_kind = 'trending month'
        ts_badge = 'Full 4.26M Spark Parquet'
    else:
        t = fdf.dropna(subset=[date_col]).copy()
        dt_s = t[date_col]
        if getattr(dt_s.dt, 'tz', None) is not None:
            dt_s = dt_s.dt.tz_localize(None)
        t['month'] = dt_s.dt.to_period('M').dt.to_timestamp()
        monthly = t.groupby('month').agg(
            videos=('view_count', 'size'),
            median_views=('view_count', 'median'),
        ).reset_index()
        month_kind = 'trending month' if has_snapshot_dates else 'publish month'
        ts_badge = 'Video-cluster sample'

    if len(monthly) > 3:
        thin = monthly['videos'] < 0.75 * monthly['videos'].median()
        edge = monthly.index.isin([monthly.index[0], monthly.index[-1]])
        monthly = monthly[~(edge & thin)]

    if len(monthly) < 2:
        st.info("Not enough dated videos in this selection to show trending activity over time.")
    else:
        col1, col2 = st.columns(2, gap='large')
        for col, field, title, sub, fmt, fill in (
            (col1, 'videos', "Trending activity over time",
             f"Trending entries by {month_kind} (partial edge months omitted)", '%{y:,}', 'tozeroy'),
            (col2, 'median_views', f"Median global views by {month_kind}",
             "Typical worldwide views of trending videos each month", '%{customdata}', None),
        ):
            with col:
                chart_heading(title, sub, badge=ts_badge)
                fig_ts = go.Figure(go.Scatter(
                    x=monthly['month'], y=monthly[field], mode='lines',
                    line=dict(color=ACCENT, width=2), fill=fill, fillcolor='rgba(57,135,229,0.10)',
                    customdata=monthly[field].map(fmt_num),
                    hovertemplate=f'%{{x|%b %Y}}<br><b>{fmt}</b><extra></extra>',
                ))
                style_fig(fig_ts, 320)
                fig_ts.update_layout(hovermode='x')
                fig_ts.update_xaxes(showgrid=False, showspikes=True, spikecolor=AXIS, spikethickness=1,
                                    spikedash='solid', spikemode='across')
                fig_ts.update_yaxes(rangemode='tozero')
                show_chart(fig_ts, key=f'ts_{field}')
        table_view(
            monthly[['month', 'videos', 'median_views']].assign(month=monthly['month'].dt.strftime('%Y-%m')),
            {'month': st.column_config.TextColumn('Month'),
             'videos': COMMON_COLUMNS['videos'], 'median_views': COMMON_COLUMNS['median_views']},
        )


# ==============================================================================
# TAB 4: VIEW-COUNT FORECAST & TRENDING PERSISTENCE (SPARK MLLIB)
# ==============================================================================
with tab_forecast:
    if not forecast_metrics or not forecast_metrics.get('horizons'):
        st.info(
            "Spark MLlib forecast artifacts have not been exported yet. "
            "Run `python spark_forecast.py --horizons 1,3` locally to populate this tab."
        )
    else:
        avail_horizons = sorted(forecast_metrics['horizons'].keys(), key=int)
        h_labels = {f"{h} day{'s' if int(h) != 1 else ''} ahead": h for h in avail_horizons}
        sel_h_label = st.segmented_control(
            "Forecast horizon",
            options=list(h_labels.keys()),
            default=list(h_labels.keys())[0],
            key='forecast_h_ctrl',
        ) or list(h_labels.keys())[0]
        h_key = h_labels[sel_h_label]
        h_int = int(h_key)
        hd = forecast_metrics['horizons'][h_key]
        best_k = hd['best_model_key']
        best_m = hd['models'][best_k]
        base_nc = hd['baselines']['no_change']
        base_mom = hd['baselines'].get('momentum')
        persist = hd.get('persistence_classifier')
        ipcw = hd.get('ipcw_evaluation')
        conf = hd.get('conformal_intervals')

        cal_str = f" · {hd['cal_rows']:,} conformal cal" if hd.get('cal_rows') else ""
        st.markdown(
            f'<div class="section-label">Temporal Holdout Evaluation (Test dates ≥ {hd["cutoff_date"]} · '
            f'{hd["train_rows"]:,} train{cal_str} · {hd["test_rows"]:,} test · '
            f'{forecast_metrics.get("feature_count", "–")} causal features)</div>',
            unsafe_allow_html=True,
        )

        # Headline KPI tiles
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Median % error (MdAPE)", f"{best_m['median_ape_pct']:.2f}%",
            delta=f"-{base_nc['median_ape_pct'] - best_m['median_ape_pct']:.1f}pp vs no-change",
            help=f"Winning model: {best_m['display_name']}",
            border=True,
        )
        k2.metric(
            "R² (log growth)", f"{best_m['r2_growth']:.3f}",
            delta=(f"IPCW R² {ipcw['ipcw_r2_growth']:.3f}" if ipcw else None),
            delta_color="off",
            help="Unweighted R² on future log growth (plus IPCW survivorship-adjusted R²)",
            border=True,
        )
        k3.metric(
            "Tail error (P90 APE)", f"{best_m['p90_ape_pct']:.1f}%",
            help=f"R² log views: {best_m['r2_log_views']:.4f} · P75 APE: {best_m['p75_ape_pct']:.1f}% · RMSLE: {best_m['rmsle']:.4f}",
            border=True,
        )
        if conf:
            k4.metric(
                "90% Conformal coverage", f"{conf['test_coverage_overall_pct']:.1f}%",
                delta=f"Day 2+ ±{conf['day2plus_rel_band_pct']:.0f}% · Day 1 ±{conf['day1_rel_band_pct']:.0f}%",
                delta_color="off",
                help=(
                    f"Split-conformal 90% intervals calibrated on pre-cutoff slice "
                    f"(Day 1 test cov: {conf['test_coverage_day1_pct']:.1f}%, "
                    f"Day 2+ test cov: {conf['test_coverage_day2plus_pct']:.1f}%)"
                ),
                border=True,
            )
        else:
            k4.metric("R² (log views)", f"{best_m['r2_log_views']:.4f}", border=True)

        if persist:
            k5.metric(
                "Persistence AUC-ROC", f"{persist['auc_roc']:.3f}",
                delta=f"{persist['accuracy_pct']:.1f}% acc (base {persist['base_persistence_rate_pct']:.1f}%)",
                help="Spark MLlib RandomForestClassifier predicting whether a video stays trending at t + H",
                border=True,
            )
        else:
            k5.metric("Best model", best_m['display_name'], border=True)

        # Coupled Persistence + IPCW & Split Conformal Summary strip
        if ipcw or conf:
            st.write("")
            c_ipcw, c_conf = st.columns(2, gap='large')
            with c_ipcw:
                if ipcw:
                    insight_card(
                        "Survivorship-adjusted evaluation (IPCW)",
                        f"IPCW R² growth {ipcw['ipcw_r2_growth']:.3f} · IPCW MdAPE {ipcw['ipcw_median_ape_pct']:.2f}%",
                        f"Couples the persistence classifier (1 / p̂<sub>persist</sub>, clipped at {ipcw['ipcw_min_prob_clip']:.2f}) "
                        f"to upweight videos that were likely to drop off trending — verifying accuracy holds under censoring.",
                    )
            with c_conf:
                if conf:
                    insight_card(
                        "Regime-conditional 90% conformal uncertainty",
                        f"Day 2+ band ±{conf['day2plus_rel_band_pct']:.0f}% · Day 1 band ±{conf['day1_rel_band_pct']:.0f}%",
                        f"Calibrated strictly on pre-cutoff data ({hd.get('cal_cutoff_date', '')}–{hd['cutoff_date']}). "
                        f"Achieved <b>{conf['test_coverage_day2plus_pct']:.1f}%</b> coverage on Day 2+ and "
                        f"<b>{conf['test_coverage_day1_pct']:.1f}%</b> on Day 1 unseen future snapshots.",
                    )

        st.write("")

        # Row 1: Model & Baseline Comparison + Horizon Survival Curve
        fc1, fc2 = st.columns([6, 5], gap='large')
        with fc1:
            bench_rows = [
                {'Model': 'No-change baseline', 'MdAPE (%)': base_nc['median_ape_pct'],
                 'P90 APE (%)': base_nc['p90_ape_pct'], 'R² growth': base_nc['r2_growth'],
                 'R² log views': base_nc['r2_log_views'], 'Color': OTHER_GREY},
            ]
            if base_mom:
                bench_rows.append({
                    'Model': 'Constant-momentum baseline', 'MdAPE (%)': base_mom['median_ape_pct'],
                    'P90 APE (%)': base_mom['p90_ape_pct'], 'R² growth': base_mom['r2_growth'],
                    'R² log views': base_mom['r2_log_views'], 'Color': AMBER,
                })
            model_palette = {'rf': ACCENT, 'rf_deep': TEAL, 'gbt': PURPLE, 'regime_gbt': CORAL}
            for mk, mv in hd['models'].items():
                bench_rows.append({
                    'Model': mv['display_name'], 'MdAPE (%)': mv['median_ape_pct'],
                    'P90 APE (%)': mv['p90_ape_pct'], 'R² growth': mv['r2_growth'],
                    'R² log views': mv['r2_log_views'],
                    'Color': CORAL if mk == best_k else model_palette.get(mk, ACCENT),
                })
            bdf = pd.DataFrame(bench_rows)
            chart_heading(
                f"Model & baseline benchmark ({sel_h_label})",
                "Lower median % error is better — compares baselines, RF, GBTRegressor, and Two-Regime GBT",
            )
            fig_bm = go.Figure(go.Bar(
                x=bdf['MdAPE (%)'], y=bdf['Model'], orientation='h',
                marker=dict(color=bdf['Color']),
                customdata=np.stack([bdf['R² growth'], bdf['R² log views'], bdf['P90 APE (%)']], axis=-1),
                hovertemplate=(
                    '<b>%{y}</b><br>Median % error: %{x:.2f}%<br>P90 % error: %{customdata[2]:.1f}%'
                    '<br>R² growth: %{customdata[0]:.3f}<br>R² log views: %{customdata[1]:.4f}<extra></extra>'
                ),
            ))
            style_fig(fig_bm, 320)
            fig_bm.update_xaxes(title_text='Median absolute percentage error (%)', ticksuffix='%')
            fig_bm.update_yaxes(showgrid=False, autorange='reversed', ticksuffix='  ', tickfont=dict(color=INK_2))
            show_chart(fig_bm, key='fc_bench_chart')

            table_view(
                bdf.drop(columns=['Color']),
                {
                    'Model': st.column_config.TextColumn('Model'),
                    'MdAPE (%)': st.column_config.NumberColumn('MdAPE', format='%.2f%%'),
                    'P90 APE (%)': st.column_config.NumberColumn('P90 APE', format='%.1f%%'),
                    'R² growth': st.column_config.NumberColumn('R² growth', format='%.4f'),
                    'R² log views': st.column_config.NumberColumn('R² log views', format='%.4f'),
                },
                label='View full benchmark table',
            )

        with fc2:
            cov_df = artifacts['forecast_coverage']
            if cov_df is not None and not cov_df.empty:
                chart_heading(
                    "Trending survival curve across horizons",
                    "Share of trending video-days still on the list H days later — motivates the persistence classifier",
                    badge="Full 4.26M Spark Parquet",
                )
                fig_cov = go.Figure(go.Scatter(
                    x=cov_df['horizon_days'], y=cov_df['coverage_pct'],
                    mode='lines+markers+text',
                    text=[f'{v:.1f}%' for v in cov_df['coverage_pct']],
                    textposition='top center',
                    textfont=dict(color=INK, size=11),
                    line=dict(color=TEAL, width=2.5),
                    marker=dict(size=9, color=[CORAL if d == h_int else TEAL for d in cov_df['horizon_days']]),
                    fill='tozeroy', fillcolor='rgba(25,158,112,0.12)',
                    hovertemplate='<b>+%{x} day(s)</b><br>Still trending: %{y:.1f}%<extra></extra>',
                ))
                style_fig(fig_cov, 320)
                fig_cov.update_xaxes(title_text='Days ahead (H)', dtick=1, showgrid=False)
                fig_cov.update_yaxes(title_text='Still trending (%)', ticksuffix='%', range=[0, 100])
                show_chart(fig_cov, key='fc_survival_chart')

        # Row 2: Feature Importances + Segmented Error Audit
        fi_df = artifacts['forecast_importances']
        eb_df = artifacts['forecast_errors']
        st.write("")
        r2_c1, r2_c2 = st.columns(2, gap='large')
        with r2_c1:
            if fi_df is not None and not fi_df.empty:
                fi_h = fi_df[fi_df['horizon'] == h_int]
                tasks = fi_h['task'].unique().tolist()
                task_labels = {
                    'growth_forecast': 'Growth forecast (overall)',
                    'growth_cold_start': 'Day-1 Cold-Start specialist',
                    'trending_persistence': 'Persistence classifier',
                }
                if len(tasks) > 1:
                    sel_t_lbl = st.segmented_control(
                        "Model feature importances",
                        options=[task_labels.get(t, t) for t in tasks],
                        default=task_labels.get(tasks[0], tasks[0]),
                        key='fi_task_ctrl',
                    ) or task_labels.get(tasks[0], tasks[0])
                    sel_task = next(t for t in tasks if task_labels.get(t, t) == sel_t_lbl)
                else:
                    sel_task = tasks[0]
                top_fi = fi_h[fi_h['task'] == sel_task].nlargest(12, 'importance').copy()
                top_fi['imp_pct'] = top_fi['importance'] * 100.0
                fi_color = {'growth_forecast': CORAL, 'growth_cold_start': PURPLE, 'trending_persistence': TEAL}.get(sel_task, ACCENT)
                chart_heading(
                    f"Top 12 causal features ({task_labels.get(sel_task, sel_task)})",
                    "Share of Spark MLlib tree split importance (strictly ≤ day t, zero sentinel collision)",
                )
                show_chart(hbar(
                    top_fi, 'feature', 'imp_pct', color=fi_color,
                    value_title='Importance (%)', value_formatter=lambda v: f'{v:.1f}%',
                    height=380,
                ), key='fc_fi_chart')

        with r2_c2:
            if eb_df is not None and not eb_df.empty:
                eb_h = eb_df[eb_df['horizon'] == h_int]
                seg_types = eb_h['segment_type'].unique().tolist()
                sel_seg = st.segmented_control(
                    "Error breakdown slice",
                    options=seg_types,
                    default=seg_types[0],
                    key='eb_seg_ctrl',
                ) or seg_types[0]
                eb_sub = eb_h[eb_h['segment_type'] == sel_seg].copy()
                seg_order = {
                    'Current view tier': ['<100K views', '100K - 1M views', '1M - 10M views', '10M+ views'],
                    'Video age': ['0 - 1 days old', '2 - 4 days old', '5 - 10 days old', '11+ days old'],
                    'Trending history': ['Day 1 (first appearance)', 'Day 2+ (has prior lag)'],
                }.get(sel_seg)
                if seg_order:
                    order_map = {s: idx for idx, s in enumerate(seg_order)}
                    eb_sub = eb_sub.assign(_o=eb_sub['segment'].map(order_map).fillna(99)).sort_values('_o')
                chart_heading(
                    f"Forecast error by {sel_seg.lower()}",
                    "Compares median vs. P90 tail error across regimes and video tiers",
                )
                fig_eb = go.Figure()
                fig_eb.add_trace(go.Bar(
                    x=eb_sub['segment'], y=eb_sub['median_ape_pct'],
                    name='Median % error', marker=dict(color=ACCENT),
                    hovertemplate='<b>%{x}</b><br>Median % error: %{y:.2f}%<extra></extra>',
                ))
                fig_eb.add_trace(go.Bar(
                    x=eb_sub['segment'], y=eb_sub['p90_ape_pct'],
                    name='P90 % error', marker=dict(color=CORAL),
                    hovertemplate='<b>%{x}</b><br>P90 % error: %{y:.1f}%<extra></extra>',
                ))
                style_fig(fig_eb, 380)
                fig_eb.update_layout(barmode='group', showlegend=True, legend=dict(
                    orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1, font=dict(color=INK_2),
                ))
                fig_eb.update_xaxes(showgrid=False)
                fig_eb.update_yaxes(title_text='Absolute % error', ticksuffix='%')
                show_chart(fig_eb, key='fc_eb_chart')

        # Rolling temporal CV stability check
        rcv = hd.get('rolling_cv')
        if rcv:
            with st.expander("Expanding-window temporal cross-validation (multi-month stability)"):
                rcv_df = pd.DataFrame(rcv)
                st.dataframe(
                    rcv_df[['fold', 'test_start', 'test_end', 'r2_log_views', 'r2_growth', 'median_ape_pct', 'p90_ape_pct']],
                    hide_index=True, width='stretch',
                    column_config={
                        'fold': st.column_config.NumberColumn('Fold', format='%d'),
                        'test_start': st.column_config.TextColumn('Test window start'),
                        'test_end': st.column_config.TextColumn('Test window end'),
                        'r2_log_views': st.column_config.NumberColumn('R² log views', format='%.4f'),
                        'r2_growth': st.column_config.NumberColumn('R² growth', format='%.4f'),
                        'median_ape_pct': st.column_config.NumberColumn('Median % error', format='%.2f%%'),
                        'p90_ape_pct': st.column_config.NumberColumn('P90 % error', format='%.1f%%'),
                    },
                )

        # Row 3: Interactive Test-Set Forecast Explorer (with 90% Conformal Bands)
        preds_df = artifacts['forecast_preds']
        if preds_df is not None and not preds_df.empty:
            st.write("")
            ph = preds_df[preds_df['horizon'] == h_int].copy()
            if not ph.empty:
                chart_heading(
                    f"Held-out test-set Forecast Explorer ({sel_h_label})",
                    f"Actual vs. predicted views on unseen dates (≥ {hd['cutoff_date']}), with calibrated 90% bands & persistence probability",
                )
                ex1, ex2 = st.columns([5, 6], gap='large')
                with ex1:
                    valid_sc = ph[(ph['views_future'] > 0) & (ph['pred_views'] > 0)]
                    lo = max(1e3, min(valid_sc['views_future'].min(), valid_sc['pred_views'].min()))
                    hi = max(valid_sc['views_future'].max(), valid_sc['pred_views'].max())
                    fig_avp = go.Figure()
                    fig_avp.add_trace(go.Scatter(
                        x=[lo, hi], y=[lo, hi], mode='lines',
                        line=dict(color=MUTED, width=1.2, dash='dash'),
                        hoverinfo='skip', name='Perfect forecast',
                    ))
                    has_bands = 'pred_views_lo' in valid_sc.columns and valid_sc['pred_views_lo'].notna().any()
                    band_str = (
                        valid_sc['pred_views_lo'].map(fmt_num) + ' – ' + valid_sc['pred_views_hi'].map(fmt_num)
                        if has_bands else pd.Series(['–'] * len(valid_sc), index=valid_sc.index)
                    )
                    fig_avp.add_trace(go.Scatter(
                        x=valid_sc['views_future'], y=valid_sc['pred_views'],
                        mode='markers',
                        marker=dict(
                            size=6, opacity=0.65,
                            color=np.minimum(valid_sc['ape_pct'].fillna(0), 30),
                            colorscale=[[0, TEAL], [0.5, ACCENT], [1, CORAL]],
                            line=dict(width=0),
                        ),
                        customdata=np.stack([
                            valid_sc['title'].fillna('').astype(str).str.slice(0, 55),
                            valid_sc['views'].map(fmt_num),
                            valid_sc['views_future'].map(fmt_num),
                            valid_sc['pred_views'].map(fmt_num),
                            valid_sc['ape_pct'].map(lambda v: f'{v:.1f}%'),
                            band_str,
                        ], axis=-1),
                        hovertemplate=(
                            '<b>%{customdata[0]}</b><br>Day t views: %{customdata[1]}'
                            '<br>Actual future: %{customdata[2]}<br>Predicted: %{customdata[3]}'
                            '<br>90% Conformal band: %{customdata[5]}'
                            '<br>Error: %{customdata[4]}<extra></extra>'
                        ),
                    ))
                    style_fig(fig_avp, 420)
                    fig_avp.update_xaxes(type='log', title_text=f'Actual views on day t + {h_int} (log scale)')
                    fig_avp.update_yaxes(type='log', title_text=f'Predicted views on day t + {h_int} (log scale)')
                    show_chart(fig_avp, key='fc_avp_scatter')

                with ex2:
                    fc_q = st.text_input(
                        "Search test-set predictions",
                        placeholder="Search by video title or channel...",
                        key='fc_pred_search',
                    ).strip().lower()
                    tbl = ph.copy()
                    if fc_q:
                        tbl = tbl[
                            tbl['title'].astype(str).str.lower().str.contains(fc_q, regex=False)
                            | tbl['channel_name'].astype(str).str.lower().str.contains(fc_q, regex=False)
                        ]
                    tbl['watch_url'] = 'https://www.youtube.com/watch?v=' + tbl['video_id'].astype(str)
                    if 'persist_prob' in tbl.columns:
                        tbl['persist_pct'] = tbl['persist_prob'] * 100.0
                    if 'pred_views_lo' in tbl.columns and tbl['pred_views_lo'].notna().any():
                        tbl['band_90'] = tbl['pred_views_lo'].map(fmt_num) + ' – ' + tbl['pred_views_hi'].map(fmt_num)
                    show_cols = ['title', 'snapshot_date', 'views', 'views_future', 'pred_views']
                    cfg = {
                        'title': st.column_config.TextColumn('Video', width='medium'),
                        'snapshot_date': st.column_config.TextColumn('Date', width='small'),
                        'views': st.column_config.NumberColumn('Day t views', format='compact'),
                        'views_future': st.column_config.NumberColumn(f'Actual +{h_int}d', format='compact'),
                        'pred_views': st.column_config.NumberColumn(f'Pred +{h_int}d', format='compact'),
                    }
                    if 'band_90' in tbl.columns:
                        show_cols.append('band_90')
                        cfg['band_90'] = st.column_config.TextColumn('90% Band', width='small')
                    show_cols.append('ape_pct')
                    cfg['ape_pct'] = st.column_config.NumberColumn('Error', format='%.1f%%')
                    if 'persist_pct' in tbl.columns and tbl['persist_pct'].notna().any():
                        show_cols.append('persist_pct')
                        cfg['persist_pct'] = st.column_config.NumberColumn('Stay prob.', format='%.0f%%')
                    show_cols.append('watch_url')
                    cfg['watch_url'] = st.column_config.LinkColumn('Watch', display_text='YouTube ↗', width='small')
                    st.dataframe(
                        tbl.sort_values('views_future', ascending=False).head(50)[show_cols],
                        hide_index=True, width='stretch', height=360, column_config=cfg,
                    )

# --- FOOTER ---
st.markdown("""
<div class="footer">
    <b>Big Data Analytics Project</b> · Apache Spark, Spark MLlib, Parquet &amp; Streamlit ·
    Developed by <b>Hemanth Raj</b> ·
    <a href="https://github.com/Hemanthraj09" target="_blank">GitHub</a> ·
    <a href="https://www.linkedin.com/in/hemanthrajmv" target="_blank">LinkedIn</a>
</div>""", unsafe_allow_html=True)
