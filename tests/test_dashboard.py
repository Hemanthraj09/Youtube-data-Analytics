"""Unit and smoke tests for the Streamlit dashboard helpers and app rendering."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard_utils import (
    COUNTRY_ISO3,
    COUNTRY_NAMES,
    clean_sample_df,
    deduplicated_total_views,
    fmt_num,
    fmt_pct,
    get_base_language_code,
    get_base_language_name,
    group_stats,
    plural,
    safe_idxmax,
)


def test_bcp47_base_language_collapsing():
    for code in ('en', 'en-US', 'en-GB', 'en-IN', 'en-AU'):
        assert get_base_language_code(code) == 'en'
        assert get_base_language_name(code) == 'English'
    assert get_base_language_name('es-419') == 'Spanish'
    assert get_base_language_name('pt-BR') == 'Portuguese'
    assert get_base_language_name('zh-Hans') == 'Chinese'
    assert get_base_language_name('fil') == 'Filipino'
    assert get_base_language_name('iw') == 'Hebrew'
    assert get_base_language_name('und') == 'Unknown'
    assert get_base_language_name(np.nan) == 'Unknown'


def test_every_named_country_has_iso3_code():
    missing = set(COUNTRY_NAMES.keys()) - set(COUNTRY_ISO3.keys())
    assert not missing, f"Countries in COUNTRY_NAMES missing from COUNTRY_ISO3: {sorted(missing)}"
    for code, iso3 in COUNTRY_ISO3.items():
        assert len(iso3) == 3 and iso3.isupper(), f"Invalid ISO-3 code for {code}: {iso3}"


def test_formatters_and_safe_idxmax():
    assert fmt_num(950) == '950'
    assert fmt_num(1_500) == '1.5K'
    assert fmt_num(2_340_000) == '2.3M'
    assert fmt_num(5_600_000_000) == '5.6B'
    assert fmt_num(np.nan) == '–'

    assert fmt_pct(0.04) == '<0.1%'
    assert fmt_pct(0.0) == '0.0%'
    assert fmt_pct(12.34) == '12.3%'
    assert fmt_pct(np.nan) == '–'

    assert plural(1, 'entry', 'entries') == '1 entry'
    assert plural(3, 'entry', 'entries') == '3 entries'

    empty_df = pd.DataFrame({'a': [np.nan, np.nan]})
    assert safe_idxmax(empty_df, 'a') is None
    assert safe_idxmax(pd.DataFrame(), 'a') is None


def test_clean_sample_supports_legacy_and_enriched_schemas():
    legacy = pd.DataFrame({
        'title': ['Vid A', 'Noise Vid'],
        'channel_name': ['Ch1', 'Ch2'],
        'daily_rank': [1, 45],
        'country': ['US', 'CU'],
        'view_count': [100_000, 1_000],
        'like_count': [np.nan, 10],
        'comment_count': [500, 0],
        'publish_date': ['2025-10-01 00:00:00+00:00', '2025-10-01 00:00:00+00:00'],
        'langauge': ['en', 'es'],
    })
    cleaned = clean_sample_df(legacy, min_views=5000)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]['language_name'] == 'English'
    assert cleaned.iloc[0]['iso3'] == 'USA'
    assert np.isfinite(cleaned.iloc[0]['engagement_rate'])
    assert cleaned.iloc[0]['engagement_rate'] == pytest.approx(0.5)

    enriched = pd.DataFrame({
        'video_id': ['vid123'],
        'title': ['Vid Enriched'],
        'channel_name': ['Ch1'],
        'daily_rank': [3],
        'daily_movement': [5],
        'weekly_movement': [10],
        'snapshot_date': ['2025-10-05'],
        'country': ['MM'],
        'view_count': [200_000],
        'like_count': [10_000],
        'comment_count': [2_000],
        'publish_date': ['2025-10-01 00:00:00+00:00'],
        'language': ['my'],
        'global_countries': [12],
        'video_days_trending': [6],
    })
    cleaned_e = clean_sample_df(enriched, min_views=5000)
    assert cleaned_e.iloc[0]['iso3'] == 'MMR'
    assert cleaned_e.iloc[0]['video_key'] == 'vid123'
    assert cleaned_e.iloc[0]['time_to_trend_days'] == 4
    assert cleaned_e.iloc[0]['engagement_rate'] == pytest.approx(6.0)


def test_deduplicated_views_prevents_cross_country_double_counting():
    raw = pd.DataFrame({
        'video_id': ['v1', 'v1', 'v1', 'v2'],
        'title': ['Global Hit', 'Global Hit', 'Global Hit', 'Local Hit'],
        'channel_name': ['Creator A', 'Creator A', 'Creator A', 'Creator B'],
        'daily_rank': [1, 2, 1, 10],
        'country': ['US', 'GB', 'US', 'US'],
        'view_count': [1_000_000, 1_000_000, 1_200_000, 300_000],
        'like_count': [50_000, 50_000, 60_000, 10_000],
        'comment_count': [5_000, 5_000, 6_000, 1_000],
        'publish_date': ['2025-10-01'] * 4,
        'language': ['en'] * 4,
    })
    df = clean_sample_df(raw, min_views=5000)

    # Global deduplicated views: max(v1)=1.2M + max(v2)=0.3M = 1.5M (NOT 3.5M!)
    assert deduplicated_total_views(df) == pytest.approx(1_500_000)

    lang_stats = group_stats(df, 'language_name')
    assert int(lang_stats.iloc[0]['videos']) == 4
    assert int(lang_stats.iloc[0]['unique_videos']) == 2
    assert lang_stats.iloc[0]['total_views'] == pytest.approx(1_500_000)


def test_streamlit_app_renders_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / 'app.py'
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.tabs) == 4

    # Exercise multi-region comparison + rank tier filter + date range slider without errors
    at.multiselect(key='region_filter').select('India').select('United States').run()
    assert not at.exception, f"Multi-region filter raised exception: {at.exception}"

    at.selectbox(key='rank_filter').select('Top 10 trending').run()
    assert not at.exception, f"Rank filter raised exception: {at.exception}"

    at.text_input(key='top_search').set_value('MrBeast').run()
    assert not at.exception, f"Search filter raised exception: {at.exception}"

    # Exercise BCP-47 locale collapse toggle
    at.toggle(key='collapse_locales_toggle').set_value(False).run()
    assert not at.exception, f"Locale toggle raised exception: {at.exception}"
