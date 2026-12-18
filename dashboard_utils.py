"""
Pure data-cleaning, formatting, mapping, and deduplicated aggregation helpers
shared by the Streamlit dashboard (`app.py`) and automated tests.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --- LANGUAGE CODE MAPPING ---
LANGUAGE_NAMES = {
    'en': 'English',
    'en-US': 'English (US)',
    'en-GB': 'English (UK)',
    'en-IN': 'English (India)',
    'es': 'Spanish',
    'es-ES': 'Spanish (Spain)',
    'es-MX': 'Spanish (Mexico)',
    'pt': 'Portuguese',
    'pt-BR': 'Portuguese (Brazil)',
    'fr': 'French',
    'de': 'German',
    'it': 'Italian',
    'ru': 'Russian',
    'ja': 'Japanese',
    'ko': 'Korean',
    'zh': 'Chinese',
    'zh-CN': 'Chinese (Simplified)',
    'zh-TW': 'Chinese (Traditional)',
    'ar': 'Arabic',
    'hi': 'Hindi',
    'th': 'Thai',
    'vi': 'Vietnamese',
    'id': 'Indonesian',
    'ms': 'Malay',
    'tl': 'Filipino',
    'tr': 'Turkish',
    'pl': 'Polish',
    'nl': 'Dutch',
    'sv': 'Swedish',
    'da': 'Danish',
    'no': 'Norwegian',
    'fi': 'Finnish',
    'el': 'Greek',
    'he': 'Hebrew',
    'uk': 'Ukrainian',
    'cs': 'Czech',
    'ro': 'Romanian',
    'hu': 'Hungarian',
    'bg': 'Bulgarian',
    'hr': 'Croatian',
    'sk': 'Slovak',
    'sl': 'Slovenian',
    'sr': 'Serbian',
    'bn': 'Bengali',
    'ta': 'Tamil',
    'te': 'Telugu',
    'ml': 'Malayalam',
    'mr': 'Marathi',
    'gu': 'Gujarati',
    'kn': 'Kannada',
    'pa': 'Punjabi',
    'ne': 'Nepali',
    'si': 'Sinhala',
    'km': 'Khmer',
    'lo': 'Lao',
    'my': 'Burmese',
    'aa': 'Afar', 'ab': 'Abkhazian', 'ase': 'American Sign Language', 'az': 'Azerbaijani',
    'bgc': 'Haryanvi', 'bh': 'Bihari', 'bm': 'Bambara', 'bn-IN': 'Bengali (India)', 'bs': 'Bosnian',
    'de-AT': 'German (Austria)', 'de-CH': 'German (Switzerland)', 'de-DE': 'German (Germany)',
    'en-AU': 'English (Australia)', 'en-CA': 'English (Canada)', 'es-419': 'Spanish (Latin America)',
    'es-US': 'Spanish (US)', 'et': 'Estonian', 'fa': 'Persian', 'ff': 'Fula', 'fil': 'Filipino',
    'fr-BE': 'French (Belgium)', 'fr-CA': 'French (Canada)', 'fr-FR': 'French (France)', 'ga': 'Irish',
    'hi-Latn': 'Hindi (Latin script)', 'ht': 'Haitian Creole', 'hy': 'Armenian', 'iw': 'Hebrew',
    'jv': 'Javanese', 'ka': 'Georgian', 'kk': 'Kazakh', 'ku': 'Kurdish', 'lg': 'Ganda',
    'lt': 'Lithuanian', 'lv': 'Latvian', 'mk': 'Macedonian', 'mn': 'Mongolian',
    'mn-Mong': 'Mongolian (Mongolian script)', 'mo': 'Moldovan', 'nl-NL': 'Dutch (Netherlands)',
    'or': 'Odia', 'pt-PT': 'Portuguese (Portugal)', 'sh': 'Serbo-Croatian', 'sn': 'Shona',
    'sq': 'Albanian', 'sr-Cyrl': 'Serbian (Cyrillic)', 'sr-Latn': 'Serbian (Latin)', 'sw': 'Swahili',
    'tg': 'Tajik', 'ur': 'Urdu', 'uz': 'Uzbek', 'vro': 'Võro', 'wo': 'Wolof', 'yo': 'Yoruba',
    'yue': 'Cantonese', 'yue-HK': 'Cantonese (Hong Kong)', 'zh-HK': 'Chinese (Hong Kong)',
    'zh-Hans': 'Chinese (Simplified)', 'zh-Hant': 'Chinese (Traditional)', 'zu': 'Zulu',
    'zxx': 'No Speech',
    'und': 'Unknown',
    'Unknown': 'Unknown',
}

# --- COUNTRY CODE MAPPING ---
COUNTRY_NAMES = {
    'US': 'United States', 'GB': 'United Kingdom', 'IN': 'India', 'CA': 'Canada',
    'AU': 'Australia', 'DE': 'Germany', 'FR': 'France', 'BR': 'Brazil',
    'MX': 'Mexico', 'ES': 'Spain', 'IT': 'Italy', 'JP': 'Japan',
    'KR': 'South Korea', 'RU': 'Russia', 'ID': 'Indonesia', 'TH': 'Thailand',
    'VN': 'Vietnam', 'PH': 'Philippines', 'MY': 'Malaysia', 'SG': 'Singapore',
    'TW': 'Taiwan', 'HK': 'Hong Kong', 'NL': 'Netherlands', 'BE': 'Belgium',
    'SE': 'Sweden', 'NO': 'Norway', 'DK': 'Denmark', 'FI': 'Finland',
    'PL': 'Poland', 'TR': 'Turkey', 'SA': 'Saudi Arabia', 'AE': 'UAE',
    'EG': 'Egypt', 'ZA': 'South Africa', 'NG': 'Nigeria', 'KE': 'Kenya',
    'AR': 'Argentina', 'CL': 'Chile', 'CO': 'Colombia', 'PE': 'Peru',
    'PT': 'Portugal', 'AT': 'Austria', 'CH': 'Switzerland', 'IE': 'Ireland',
    'NZ': 'New Zealand', 'IL': 'Israel', 'GR': 'Greece', 'CZ': 'Czech Republic',
    'RO': 'Romania', 'HU': 'Hungary', 'UA': 'Ukraine', 'PK': 'Pakistan',
    'BD': 'Bangladesh', 'LK': 'Sri Lanka', 'NP': 'Nepal', 'MM': 'Myanmar',
    'KH': 'Cambodia', 'LA': 'Laos', 'SV': 'El Salvador', 'GT': 'Guatemala',
    'HN': 'Honduras', 'NI': 'Nicaragua', 'CR': 'Costa Rica', 'PA': 'Panama',
    'DO': 'Dominican Rep.', 'PR': 'Puerto Rico', 'JM': 'Jamaica', 'CU': 'Cuba',
    'VE': 'Venezuela', 'EC': 'Ecuador', 'BO': 'Bolivia', 'PY': 'Paraguay',
    'UY': 'Uruguay', 'HR': 'Croatia', 'RS': 'Serbia', 'BG': 'Bulgaria',
    'SK': 'Slovakia', 'SI': 'Slovenia', 'LT': 'Lithuania', 'LV': 'Latvia',
    'EE': 'Estonia', 'BY': 'Belarus', 'MD': 'Moldova', 'GE': 'Georgia',
    'AM': 'Armenia', 'AZ': 'Azerbaijan', 'KZ': 'Kazakhstan', 'UZ': 'Uzbekistan',
    'CY': 'Cyprus', 'MT': 'Malta', 'LU': 'Luxembourg', 'IS': 'Iceland',
    'MA': 'Morocco', 'TN': 'Tunisia', 'DZ': 'Algeria', 'JO': 'Jordan',
    'LB': 'Lebanon', 'IQ': 'Iraq', 'KW': 'Kuwait', 'QA': 'Qatar',
    'BH': 'Bahrain', 'OM': 'Oman', 'YE': 'Yemen', 'UG': 'Uganda',
    'AL': 'Albania', 'BA': 'Bosnia & Herzegovina', 'GH': 'Ghana', 'LI': 'Liechtenstein',
    'LY': 'Libya', 'ME': 'Montenegro', 'MK': 'North Macedonia', 'MN': 'Mongolia',
    'PG': 'Papua New Guinea', 'SN': 'Senegal', 'TZ': 'Tanzania', 'ZW': 'Zimbabwe',
}

# ISO-3166 alpha-3 codes, needed by the Plotly world choropleth map
COUNTRY_ISO3 = {
    'AE': 'ARE', 'AL': 'ALB', 'AM': 'ARM', 'AR': 'ARG', 'AT': 'AUT', 'AU': 'AUS', 'AZ': 'AZE',
    'BA': 'BIH', 'BD': 'BGD', 'BE': 'BEL', 'BG': 'BGR', 'BH': 'BHR', 'BO': 'BOL', 'BR': 'BRA',
    'BY': 'BLR', 'CA': 'CAN', 'CH': 'CHE', 'CL': 'CHL', 'CO': 'COL', 'CR': 'CRI', 'CU': 'CUB',
    'CY': 'CYP', 'CZ': 'CZE', 'DE': 'DEU', 'DK': 'DNK', 'DO': 'DOM', 'DZ': 'DZA', 'EC': 'ECU',
    'EE': 'EST', 'EG': 'EGY', 'ES': 'ESP', 'FI': 'FIN', 'FR': 'FRA', 'GB': 'GBR', 'GE': 'GEO',
    'GH': 'GHA', 'GR': 'GRC', 'GT': 'GTM', 'HK': 'HKG', 'HN': 'HND', 'HR': 'HRV', 'HU': 'HUN',
    'ID': 'IDN', 'IE': 'IRL', 'IL': 'ISR', 'IN': 'IND', 'IQ': 'IRQ', 'IS': 'ISL', 'IT': 'ITA',
    'JM': 'JAM', 'JO': 'JOR', 'JP': 'JPN', 'KE': 'KEN', 'KH': 'KHM', 'KR': 'KOR', 'KW': 'KWT',
    'KZ': 'KAZ', 'LA': 'LAO', 'LB': 'LBN', 'LI': 'LIE', 'LK': 'LKA', 'LT': 'LTU', 'LU': 'LUX',
    'LV': 'LVA', 'LY': 'LBY', 'MA': 'MAR', 'MD': 'MDA', 'ME': 'MNE', 'MK': 'MKD', 'MM': 'MMR',
    'MN': 'MNG', 'MT': 'MLT', 'MX': 'MEX', 'MY': 'MYS', 'NG': 'NGA', 'NI': 'NIC', 'NL': 'NLD',
    'NO': 'NOR', 'NP': 'NPL', 'NZ': 'NZL', 'OM': 'OMN', 'PA': 'PAN', 'PE': 'PER', 'PG': 'PNG',
    'PH': 'PHL', 'PK': 'PAK', 'PL': 'POL', 'PR': 'PRI', 'PT': 'PRT', 'PY': 'PRY', 'QA': 'QAT',
    'RO': 'ROU', 'RS': 'SRB', 'RU': 'RUS', 'SA': 'SAU', 'SE': 'SWE', 'SG': 'SGP', 'SI': 'SVN',
    'SK': 'SVK', 'SN': 'SEN', 'SV': 'SLV', 'TH': 'THA', 'TN': 'TUN', 'TR': 'TUR', 'TW': 'TWN',
    'TZ': 'TZA', 'UA': 'UKR', 'UG': 'UGA', 'US': 'USA', 'UY': 'URY', 'UZ': 'UZB', 'VE': 'VEN', 'VN': 'VNM',
    'YE': 'YEM', 'ZA': 'ZAF', 'ZW': 'ZWE',
}


def get_language_name(code):
    """Convert language code (preserving regional tag if present) to readable name."""
    if pd.isna(code):
        return 'Unknown'
    return LANGUAGE_NAMES.get(str(code), str(code))


def get_base_language_code(code):
    """Collapse BCP-47 regional tags (en-US, es-MX, pt-BR, zh-Hans) to base ISO code."""
    if pd.isna(code):
        return 'Unknown'
    s = str(code).strip()
    if not s or s.lower() in ('unknown', 'und'):
        return 'Unknown'
    base = s.split('-')[0].lower()
    if base == 'fil':
        return 'tl'
    if base == 'iw':
        return 'he'
    return base


def get_base_language_name(code):
    """Convert raw or regional language code to its collapsed base language name."""
    base = get_base_language_code(code)
    return LANGUAGE_NAMES.get(base, base)


def get_country_name(code):
    """Convert country code to readable name."""
    if pd.isna(code):
        return 'Unknown'
    return COUNTRY_NAMES.get(str(code), str(code))


def fmt_pct(p):
    """Percentage that never rounds a non-zero share down to 0."""
    if pd.isna(p):
        return '–'
    return '<0.1%' if 0 < p < 0.1 else f'{p:.1f}%'


def plural(n, singular, plural_form):
    return f"{n:,} {singular if n == 1 else plural_form}"


def fmt_num(n):
    """Compact human-readable number: 1.2K, 3.4M, 5.6B."""
    if pd.isna(n):
        return '–'
    n = float(n)
    for div, suffix in ((1e9, 'B'), (1e6, 'M'), (1e3, 'K')):
        if abs(n) >= div:
            return f'{n / div:.1f}{suffix}'
    return f'{n:,.0f}'


def safe_idxmax(df, col):
    """Return the row with the maximum non-null value in `col`, or None."""
    if df is None or df.empty or col not in df.columns:
        return None
    valid = df[col].dropna()
    if valid.empty:
        return None
    return df.loc[valid.idxmax()]


def clean_sample_df(df, min_views=5000):
    """
    Normalize the dashboard sample DataFrame.

    Backward-compatible with both the legacy 9-column CSV (`langauge`) and the
    enriched Spark-exported CSV (`language`, `video_id`, `snapshot_date`,
    `daily_movement`, `weekly_movement`, `global_countries`, `video_days_trending`).
    """
    df = df.copy()

    # Support both normalized 'language' and legacy 'langauge' column name
    if 'language' not in df.columns and 'langauge' in df.columns:
        df['language'] = df['langauge']
    elif 'language' not in df.columns:
        df['language'] = 'Unknown'

    df['country'] = df['country'].fillna('Unknown').astype(str)
    df['language'] = df['language'].fillna('Unknown').astype(str)
    df['channel_name'] = df['channel_name'].fillna('Unknown').astype(str)
    df['title'] = df['title'].fillna('').astype(str)

    # Numeric hygiene: coalesce nulls to 0 so engagement_rate never produces NaN
    for c in ('view_count', 'like_count', 'comment_count'):
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    if 'daily_rank' in df.columns:
        df['daily_rank'] = pd.to_numeric(df['daily_rank'], errors='coerce')
    else:
        df['daily_rank'] = np.nan

    for opt_num in ('daily_movement', 'weekly_movement', 'global_countries', 'video_days_trending'):
        if opt_num in df.columns:
            df[opt_num] = pd.to_numeric(df[opt_num], errors='coerce')

    # Stable video deduplication key (prefers video_id when available)
    if 'video_id' in df.columns and df['video_id'].notna().any():
        df['video_id'] = df['video_id'].fillna('').astype(str)
        df['video_key'] = np.where(
            df['video_id'] != '',
            df['video_id'],
            df['title'] + '||' + df['channel_name'],
        )
    else:
        df['video_id'] = ''
        df['video_key'] = df['title'] + '||' + df['channel_name']

    # Readable names for grouping and filtering
    df['country_name'] = df['country'].map(get_country_name).astype('category')
    df['language_name'] = df['language'].map(get_language_name).astype('category')
    df['base_language'] = df['language'].map(get_base_language_code).astype('category')
    df['base_language_name'] = df['base_language'].map(get_base_language_name).astype('category')
    df['iso3'] = df['country'].map(lambda c: COUNTRY_ISO3.get(str(c)))
    df['country'] = df['country'].astype('category')
    df['language'] = df['language'].astype('category')
    df['channel_name'] = df['channel_name'].astype('category')
    if 'channel_id' in df.columns and df['channel_id'].notna().any():
        df['channel_key'] = df['channel_id'].fillna(df['channel_name'].astype(str)).astype(str)
    else:
        df['channel_key'] = df['channel_name'].astype(str)

    # Dates
    df['publish_date'] = pd.to_datetime(df['publish_date'], utc=True, errors='coerce')
    if 'snapshot_date' in df.columns:
        df['snapshot_date'] = pd.to_datetime(df['snapshot_date'], errors='coerce')
        pub_naive = df['publish_date'].dt.tz_localize(None).dt.normalize()
        df['time_to_trend_days'] = (df['snapshot_date'] - pub_naive).dt.days.clip(lower=0)
    else:
        df['snapshot_date'] = pd.NaT
        df['time_to_trend_days'] = np.nan

    # Engagement rate (likes + comments as % of views, clipped to [0, 100])
    df['engagement_rate'] = np.where(
        df['view_count'] > 0,
        ((df['like_count'] + df['comment_count']) / df['view_count'] * 100.0).clip(0, 100),
        0.0,
    )

    # Noise filter
    if min_views is not None:
        df = df[df['view_count'] > min_views].copy()

    return df


def deduplicated_total_views(data):
    """Sum each unique video's max view_count once (avoids cross-country double counting)."""
    if data.empty:
        return 0.0
    return float(data.groupby('video_key', observed=True)['view_count'].max().sum())


def group_stats(data, key, min_videos=1):
    """
    Per-group trending entries, unique videos, deduplicated total views,
    median views, median engagement, and median daily rank.
    """
    if data.empty:
        key_cols = [key] if isinstance(key, str) else list(key)
        empty = {c: pd.Series(dtype='object') for c in key_cols}
        empty.update({
            'videos': pd.Series(dtype='int64'),
            'unique_videos': pd.Series(dtype='int64'),
            'total_views': pd.Series(dtype='float64'),
            'median_views': pd.Series(dtype='float64'),
            'engagement': pd.Series(dtype='float64'),
            'median_rank': pd.Series(dtype='float64'),
        })
        return pd.DataFrame(empty)

    key_cols = [key] if isinstance(key, str) else list(key)
    g = data.groupby(key_cols, observed=True).agg(
        videos=('view_count', 'size'),
        median_views=('view_count', 'median'),
        engagement=('engagement_rate', 'median'),
        median_rank=('daily_rank', 'median'),
    ).reset_index()

    # Deduplicate global view_count per unique video within each group
    dedup = (
        data.groupby(key_cols + ['video_key'], observed=True)['view_count']
        .max()
        .groupby(level=list(range(len(key_cols))), observed=True)
        .agg(unique_videos='size', total_views='sum')
        .reset_index()
    )

    out = g.merge(dedup, on=key_cols, how='left')
    return out[out['videos'] >= min_videos]


def load_json_artifact(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def load_csv_artifact(path):
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)
