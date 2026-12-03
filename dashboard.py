"""
dashboard.py  -  דשבורד לימודי לחיזוי לידה מוקדמת ומשקל לידה נמוך
הרצה:  streamlit run dashboard.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import features_config as cfg
import model_zoo as mz
import natality_schema as sch
from natality_schema import FIELDS, TARGETS

st.set_page_config(page_title="דשבורד לידות 2025", page_icon="👶", layout="wide")

# ---------------------------------------------------------------------------
# עיצוב: כיוון מימין לשמאל + צבעים
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GRAY = "#9c9c9c"

st.markdown("""
<style>
.stApp, .stSidebar, .stMarkdown, .stAlert, .stTabs, label, h1, h2, h3, h4, p, li,
[data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stCaptionContainer"] {
    direction: rtl; text-align: right;
}
.js-plotly-plot, .stSlider, [data-testid="stDataFrame"], code, pre { direction: ltr; }
[data-testid="stMetricValue"] { direction: ltr; text-align: right; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { font-size: 1.05rem; padding: 8px 14px; }
.box { background: rgba(37,125,224,.07); border-right: 4px solid #257de0; padding: 10px 14px;
       border-radius: 6px; margin: 6px 0 12px 0; }
.warn { background: rgba(242,166,0,.10); border-right: 4px solid #f2a600; padding: 10px 14px;
        border-radius: 6px; margin: 6px 0 12px 0; }
</style>
""", unsafe_allow_html=True)


def box(text: str, kind: str = "box"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def style_fig(fig, height=380):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Arial", size=13), title_x=0.5, hoverlabel=dict(font_size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,.07)")
    return fig


def value_label(col: str, v) -> str:
    if pd.isna(v):
        return "חסר"
    labels = FIELDS.get(col, {}).get("labels")
    kind = FIELDS.get(col, {}).get("kind")
    if kind == "bin":
        return "כן" if v == 1 else "לא"
    if labels:
        return labels.get(str(int(v)), str(v))
    return str(int(v)) if float(v).is_integer() else str(v)


# ---------------------------------------------------------------------------
# טעינת נתונים
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
DEFAULT_CANDIDATES = ["nataly2025.parquet", "natality2025.parquet", "nataly2025_sample.parquet", "sample_300k.parquet",
                      "demo_sample.parquet"]


@st.cache_data(show_spinner="טוען נתונים...")
def load_raw(path: str, max_rows: int) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
    return df


@st.cache_data(show_spinner="מנקה נתונים...")
def get_clean(path: str, max_rows: int, singletons: bool) -> pd.DataFrame:
    return sch.clean(load_raw(path, max_rows), singletons_only=singletons)


with st.sidebar:
    st.header("⚙️ הגדרות")
    found = [c for c in DEFAULT_CANDIDATES if (HERE / c).exists()]
    path = st.selectbox("קובץ נתונים (Parquet)", found + ["נתיב אחר..."], index=0 if found else 0)
    if path == "נתיב אחר...":
        path = st.text_input("נתיב מלא לקובץ Parquet", "")
    else:
        path = str(HERE / path)
    max_rows = st.select_slider("כמה שורות לטעון", [50_000, 100_000, 300_000] if mz.IS_CLOUD else
                                [50_000, 100_000, 300_000, 1_000_000, 4_000_000], 300_000,
                                help="הקובץ המלא כבד. מדגם אקראי של כמה מאות אלפים מספיק כמעט לכל ניתוח.")
    target = st.radio("משתנה מטרה", list(TARGETS), format_func=lambda t: TARGETS[t]["he"])
    singletons = st.checkbox("רק לידות של עובר יחיד", value=False,
                             help="תאומים כמעט תמיד נולדים מוקדם. הרבה מחקרים מסננים אותם כדי לראות את שאר הגורמים.")

if not path or not Path(path).exists():
    st.error("לא נמצא קובץ נתונים. הריצו קודם את prepare_data.py (ראו README) או בחרו נתיב אחר.")
    st.stop()

raw = load_raw(path, max_rows)
df = get_clean(path, max_rows, singletons)
df = df[df[target].notna()]
IS_DEMO = Path(path).name.startswith("demo")
available = [c for c in FIELDS if c in df.columns and FIELDS[c]["kind"] != "target"]

with st.sidebar:
    st.divider()
    st.subheader("🧩 המשתנים בפרויקט")
    allow_late = getattr(cfg, "ALLOW_LATE_IN_DEFAULT", False)
    default_feats = [f for f in dict.fromkeys(cfg.ACTIVE_FEATURES)
                     if f in available and (allow_late or FIELDS[f]["timing"] == "early")]
    dropped = [f for f in cfg.ACTIVE_FEATURES if f in available and f not in default_feats]
    if st.button("↺ חזרה לרשימת ברירת המחדל", width="stretch"):
        st.session_state["feats"] = default_feats
    if "feats" not in st.session_state:
        st.session_state["feats"] = default_feats
    feats = st.multiselect("משתנים מסבירים (אפשר להוסיף ולהסיר)", available, key="feats",
                           format_func=lambda c: ("⚠️ " if FIELDS[c]["timing"] == "late" else "") + sch.label(c))
    if dropped:
        st.info("הוצאו מברירת המחדל כי הם ידועים רק בהמשך ההיריון: " + ", ".join(FIELDS[f]["he"] for f in dropped)
                + ". אפשר להוסיף אותם ידנית כדי לראות דליפת מידע.")
    st.caption("ברירת המחדל מגיעה מ-features_config.py. כדי להוסיף משתנה שלא ברשימה, ראו README.")
    late = [f for f in feats if FIELDS[f]["timing"] == "late"]
    if late:
        st.warning("⚠️ בחרת משתנים שלא ידועים בטרימסטר הראשון: " + ", ".join(FIELDS[f]["he"] for f in late)
                   + ". זו דליפת מידע (Data Leakage). המודל ייראה טוב יותר ממה שהוא באמת.")

if not feats:
    st.warning("בחרו לפחות משתנה אחד בסרגל הצד.")
    st.stop()

st.title("👶 דשבורד לימודי: חיזוי לידה מוקדמת ומשקל לידה נמוך")
if IS_DEMO:
    st.error("🧪 **אתם צופים בנתוני דמו סינתטיים**, שנוצרו בפורמט של קובץ ה-CDC כדי לבנות ולבדוק את הדשבורד. "
             "המספרים כאן לא אמיתיים ואין לצטט אותם. כשתריצו את prepare_data.py על הקובץ האמיתי, הדשבורד יעבור אליו לבד.")

tabs = st.tabs(["1️⃣ הכרת הדאטה", "2️⃣ מה משפיע?", "3️⃣ מעבדת מודלים", "4️⃣ השוואה והבנת המודל",
                "📑 דו\"ח אוטומטי", "📖 מילון מושגים"])

# ===========================================================================
# טאב 1: הכרת הדאטה
# ===========================================================================
with tabs[0]:
    rate = df[target].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("לידות בניתוח", f"{len(df):,}")
    c2.metric("שיעור לידה מוקדמת", f"{df['PRETERM'].mean():.1%}")
    c3.metric("שיעור משקל לידה נמוך", f"{df['LBW'].mean():.1%}")
    c4.metric("משתנים מסבירים שנבחרו", len(feats))

    box(f"""<b>שאלת המחקר:</b> באיזו מידה אפשר לחזות {TARGETS[target]['he']} בעזרת נתונים שזמינים כבר בשליש הראשון?
    <br>כל שורה = לידה אחת. המשתנה שאנחנו מנסים לחזות הוא <b>{target}</b> ({TARGETS[target]['rule']}), שנבנה מ-{TARGETS[target]['source']}.
    שימו לב שרק כ-{rate:.0%} מהלידות הן 'חיוביות'. זה <b>חוסר איזון</b>, ונחזור אליו הרבה.""")

    st.subheader("המשתנים שלנו")
    rep = sch.missing_report(raw).set_index("משתנה")
    rows = []
    for f in available:
        rows.append({
            "משתנה": f, "שם": FIELDS[f]["he"],
            "בשימוש": "✅" if f in feats else "",
            "מקור": "מסמך האפיון" if f in cfg.FROM_SPEC else "הצעה נוספת",
            "סוג": {"num": "מספרי", "ord": "סדור", "cat": "קטגוריאלי", "bin": "כן/לא"}[FIELDS[f]["kind"]],
            "מתי ידוע": "טרימסטר 1 ✔" if FIELDS[f]["timing"] == "early" else "מאוחר ⚠️ דליפה",
            "% חסר": rep.loc[f, '% חסר בסה"כ'] if f in rep.index else None,
            "הסבר": FIELDS[f]["desc"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420,
                 column_config={"% חסר": st.column_config.ProgressColumn("% חסר", format="%.1f%%", min_value=0, max_value=100)})
    st.caption("לא בקובץ הציבורי: מיקום גיאוגרפי (מדינה/מחוז) ואלכוהול, שמופיעים באפיון. "
               "במקום גיאוגרפיה הוספנו את 'מקום לידת האם' (MBSTATE_REC).")

    st.subheader("🧹 ניקוי נתונים: לפני ואחרי")
    box("""בקובץ של ה-CDC ערך חסר לא מופיע כריק. הוא מקודד כמספר: <b>99</b> לגיל אב לא ידוע, <b>99.9</b> ל-BMI, <b>U</b> לשאלות כן/לא.
    אם לא נחליף אותם ב-NaN, המודל יחשוב שיש אבות בני 99! בחרו משתנה וראו מה הניקוי עושה.""")
    col = st.selectbox("משתנה לבדיקה", feats, format_func=sch.label, key="clean_col")
    a, b = st.columns(2)
    with a:
        st.markdown("**לפני: הערכים הגולמיים בקובץ**")
        vc = raw[col].astype("string").fillna("<ריק>").value_counts().head(15).rename_axis("קוד").reset_index(name="כמות")
        unk = set(FIELDS[col]["unknown"])
        vc["סימון"] = vc["קוד"].map(lambda v: "⚠️ קוד חסר" if v in unk or v.replace(".0", "") in unk else "")
        st.dataframe(vc, hide_index=True, width="stretch")
    with b:
        st.markdown("**אחרי: ההתפלגות הנקייה**")
        s = df[col]
        if FIELDS[col]["kind"] == "num" and s.nunique() > 15:
            fig = px.histogram(s.dropna(), nbins=40, color_discrete_sequence=[BLUE])
            fig.update_traces(marker_line_width=1, marker_line_color="white")
            fig.update_layout(showlegend=False, xaxis_title=FIELDS[col]["he"], yaxis_title="מספר לידות")
        else:
            counts = s.map(lambda v: value_label(col, v)).value_counts().reset_index()
            counts.columns = ["ערך", "מספר לידות"]
            fig = px.bar(counts, x="ערך", y="מספר לידות", color_discrete_sequence=[BLUE])
        st.plotly_chart(style_fig(fig, 320), width="stretch")
        st.caption(f"חסרים אחרי ניקוי: {s.isna().mean():.1%}. במודלים נשלים אותם בחציון ונוסיף עמודה 'היה חסר'.")

    st.subheader("🎯 משתני המטרה")
    a, b = st.columns(2)
    g = df["OEGest_Comb"].dropna()
    fig = px.histogram(g, nbins=int(g.max() - g.min() + 1), color_discrete_sequence=[BLUE],
                       title="שבוע הלידה")
    fig.add_vline(x=36.5, line_dash="dash", line_color=RED, annotation_text="סף 37 שבועות")
    fig.update_layout(showlegend=False, xaxis_title="שבוע", yaxis_title="מספר לידות")
    a.plotly_chart(style_fig(fig, 320), width="stretch")
    w = df["DBWT"].dropna()
    fig = px.histogram(w, nbins=60, color_discrete_sequence=[AQUA], title="משקל לידה (גרם)")
    fig.add_vline(x=2500, line_dash="dash", line_color=RED, annotation_text="2,500 גרם")
    fig.update_layout(showlegend=False, xaxis_title="גרם", yaxis_title="מספר לידות")
    b.plotly_chart(style_fig(fig, 320), width="stretch")
    st.caption("שני המדדים קשורים חזק: תינוק שנולד מוקדם כמעט תמיד שוקל פחות. לכן הרבה מגורמי הסיכון משותפים לשניהם.")

# ===========================================================================
# טאב 2: מה משפיע?
# ===========================================================================
def rate_by(col: str, data: pd.DataFrame) -> pd.DataFrame:
    s = data[col]
    if FIELDS[col]["kind"] == "num" and s.nunique() > 12:
        q = pd.qcut(s, 8, duplicates="drop")
        is_int = bool((s.dropna() % 1 == 0).all())
        fmt = (lambda iv: f"{int(np.floor(iv.left)) + 1}–{int(iv.right)}") if is_int else (lambda iv: f"{iv.left:.1f}–{iv.right:.1f}")
        names = {iv: fmt(iv) for iv in q.cat.categories}
        key = q.map(names).astype("string").fillna("חסר")
        order = list(names.values()) + ["חסר"]
    else:
        key = s.map(lambda v: value_label(col, v))
        order = None
    out = data.groupby(key, observed=True)[target].agg(["mean", "size"]).reset_index()
    out.columns = ["קבוצה", "שיעור", "לידות"]
    if order:
        out["קבוצה"] = pd.Categorical(out["קבוצה"], [o for o in order if o in set(out["קבוצה"])], ordered=True)
        out = out.sort_values("קבוצה")
    return out


@st.cache_data(show_spinner="מחשב דירוג משתנים...")
def rank_features(path, max_rows, singletons, target, cols, n=60_000):
    d = get_clean(path, max_rows, singletons)
    d = d[d[target].notna()]
    d = d.sample(n=min(n, len(d)), random_state=1)
    y = d[target].astype(int).values
    cols = list(cols)
    rows = []
    X = d[cols].copy()
    X = X.fillna(X.median())
    mi = mutual_info_classif(X.values, y, discrete_features=[FIELDS[c]["kind"] != "num" for c in cols], random_state=0)
    for c, m in zip(cols, mi):
        x = d[c]
        ok = x.notna()
        auc = roc_auc_score(y[ok.values], x[ok].values) if ok.sum() > 100 and x[ok].nunique() > 1 else 0.5
        rows.append({"משתנה": c, "שם": FIELDS[c]["he"], "Mutual Information": m,
                     "AUC חד-משתני": max(auc, 1 - auc), "כיוון": "↑ מעלה סיכון" if auc >= .5 else "↓ מוריד סיכון",
                     "מתי ידוע": FIELDS[c]["timing"]})
    return pd.DataFrame(rows)


with tabs[1]:
    st.subheader(f"איך כל משתנה קשור ל{TARGETS[target]['he']}?")
    box("""הצעד הראשון לפני כל מודל: להסתכל על כל משתנה <b>לבד</b>. בגרף רואים את שיעור הלידות המוקדמות בכל קבוצה,
    והקו האפור הוא הממוצע הכללי. עמודה שבולטת מעל הקו = קבוצה בסיכון. תמיד בדקו גם <b>כמה לידות</b> יש בקבוצה (ריחוף מעל העמודה):
    שיעור גבוה בקבוצה של 30 נשים הוא כנראה רעש.""")
    col = st.selectbox("בחרו משתנה", feats, format_func=sch.label, key="rate_col")
    rb = rate_by(col, df)
    overall = df[target].mean()
    fig = px.bar(rb, x="קבוצה", y="שיעור", hover_data={"לידות": ":,", "שיעור": ":.1%"},
                 color_discrete_sequence=[BLUE], title=f"שיעור {TARGETS[target]['he']} לפי {FIELDS[col]['he']}")
    fig.add_hline(y=overall, line_dash="dot", line_color=GRAY, annotation_text=f"ממוצע {overall:.1%}")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=FIELDS[col]["he"], yaxis_title="שיעור")
    st.plotly_chart(style_fig(fig), width="stretch")
    st.caption(FIELDS[col]["desc"])

    st.subheader("🏆 דירוג המשתנים החזקים ביותר")
    show_late = st.checkbox("הוסף לדירוג גם משתנים 'מאוחרים' (כדי לראות דליפת מידע)", value=False)
    cols_rank = feats + ([c for c in available if FIELDS[c]["timing"] == "late" and c not in feats] if show_late else [])
    rk = rank_features(path, max_rows, singletons, target, tuple(cols_rank))
    metric = st.radio("מדד הדירוג", ["AUC חד-משתני", "Mutual Information"], horizontal=True)
    rk = rk.sort_values(metric)
    rk["תווית"] = rk["שם"] + rk["מתי ידוע"].map({"late": " ⚠️", "early": ""})
    fig = px.bar(rk, x=metric, y="תווית", orientation="h", color="מתי ידוע",
                 color_discrete_map={"early": BLUE, "late": ORANGE}, hover_data=["כיוון", "משתנה"])
    if metric == "AUC חד-משתני":
        fig.update_xaxes(range=[0.5, max(0.75, rk[metric].max() + .02)])
    fig.update_layout(yaxis_title="", legend_title="", height=max(380, 26 * len(rk)))
    fig.for_each_trace(lambda t: t.update(name={"early": "ידוע בטרימסטר 1", "late": "ידוע רק מאוחר"}[t.name]))
    st.plotly_chart(style_fig(fig, max(380, 26 * len(rk))), width="stretch")
    with st.expander("ℹ️ מה המדדים האלה אומרים?"):
        st.markdown("""
* **AUC חד-משתני:** אם ניקח אישה אחת שילדה מוקדם ואחת שלא, באיזו הסתברות המשתנה הזה **לבדו** מדרג את הראשונה גבוה יותר?
  0.5 = לא עוזר בכלל (הטלת מטבע), 1.0 = מפריד מושלם. בנתונים רפואיים, 0.55-0.65 למשתנה בודד זה כבר משמעותי.
* **Mutual Information:** כמה 'אי-ודאות' לגבי התוצאה נעלמת כשיודעים את המשתנה. תופס גם קשרים לא ליניאריים (כמו צורת U בגיל).
* **זהירות:** שני המדדים בודקים כל משתנה **לבד**. משתנה יכול להיות חזק לבד, אבל 'מיותר' כשיש משתנה אחר שמספר את אותו סיפור
  (למשל WIC ו-Medicaid). את התרומה **בתוך מודל** נראה בטאב 4.
""")

    st.subheader("🔗 מתאמים בין המשתנים")
    num_feats = [f for f in feats if FIELDS[f]["kind"] != "cat"]
    if len(num_feats) >= 2:
        corr = df[num_feats + [target]].sample(min(len(df), 80_000), random_state=0).corr(method="spearman")
        corr.index = corr.columns = [FIELDS.get(c, {}).get("he", TARGETS.get(c, {}).get("he", c)) for c in corr.columns]
        fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale=[[0, BLUE], [0.5, "#f2f2f2"], [1, RED]],
                        text_auto=".2f", aspect="auto")
        fig.update_traces(textfont_size=10)
        st.plotly_chart(style_fig(fig, 620), width="stretch")
        st.caption("מתאם ספירמן (על הדירוג, עמיד לערכים קיצוניים). אדום = עולים יחד, כחול = הפוכים. "
                   "מתאם גבוה בין שני משתנים מסבירים (כמו גובה/משקל ו-BMI) = מידע כפול, שעלול לבלבל רגרסיה לוגיסטית.")

# ===========================================================================
# טאב 3: מעבדת מודלים
# ===========================================================================
if "runs" not in st.session_state:
    st.session_state.runs = {}


def param_widgets(model_name: str, key: str) -> dict:
    p = {}
    for pname, (he, kind, vals, default, helptxt) in mz.MODELS[model_name]["params"].items():
        if kind == "slider":
            p[pname] = st.slider(he, vals[0], vals[1], default, help=helptxt, key=f"{key}_{pname}")
        else:
            p[pname] = st.select_slider(he, vals, default, help=helptxt, key=f"{key}_{pname}",
                                        format_func=str)
    return p


@st.cache_data(show_spinner=False)
def split_data(path, max_rows, singletons, target, feats, n_train, test_size, seed=42):
    d = get_clean(path, max_rows, singletons)
    d = d[d[target].notna()]
    n_total = min(len(d), int(n_train / (1 - test_size)))
    d = d.sample(n=n_total, random_state=seed)
    X, y = d[list(feats)], d[target].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def train_one(model_name, params, balance, n_train, test_size):
    Xtr, Xte, ytr, yte = split_data(path, max_rows, singletons, target, tuple(feats), n_train, test_size)
    lim = mz.MODELS[model_name].get("max_train")
    if lim and len(Xtr) > lim:
        Xtr, ytr = Xtr.iloc[:lim], ytr.iloc[:lim]
    pipe = mz.build_pipeline(model_name, params, list(feats), balance)
    t0 = time.time()
    pipe.fit(Xtr, ytr)
    fit_s = time.time() - t0
    p_te = pipe.predict_proba(Xte)[:, 1]
    p_tr = pipe.predict_proba(Xtr.iloc[:20_000])[:, 1]
    run_name = f"{model_name}" + (" ⚖️" if balance else "") + (" (" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")" if params else "")
    while len(st.session_state.runs) >= (10 if mz.IS_CLOUD else 30):  # שומרים רק את האימונים האחרונים (חוסך זיכרון)
        st.session_state.runs.pop(next(iter(st.session_state.runs)))
    st.session_state.runs[run_name] = dict(
        model=model_name, params=params, balance=balance, pipe=pipe, proba=p_te, y=yte.values,
        auc_train=roc_auc_score(ytr.iloc[:20_000], p_tr), fit_s=fit_s, target=target, feats=tuple(feats),
        Xte=Xte.iloc[:6000], n_train=len(Xtr))
    return run_name


with tabs[2]:
    st.subheader("🧪 מעבדת מודלים: מאמנים, משנים, משווים")
    box("""בחרו מודל, שחקו עם ההיפר-פרמטרים ולחצו 'אמן'. כל אימון נשמר, ובטאב 4 אפשר להשוות בין כולם.
    החלוקה ל-Train/Test קבועה (אותן נשים בכל אימון), כך שההשוואה הוגנת.""")
    left, right = st.columns([1, 2])
    with left:
        model_name = st.selectbox("מודל", list(mz.MODELS))
        params = param_widgets(model_name, "lab")
        balance = st.checkbox("איזון מחלקות (class_weight='balanced')", value=False,
                              help="נותן משקל גבוה יותר לכל לידה מוקדמת באימון, כדי שהמודל לא 'יוותר' עליהן.",
                              disabled=model_name in ("Dummy (מודל 'טיפש')", "Naive Bayes", "K שכנים קרובים (KNN)", "רשת נוירונים (MLP)"))
        n_train = st.select_slider("גודל סט האימון", [10_000, 30_000, 60_000] if mz.IS_CLOUD else
                                   [10_000, 30_000, 60_000, 100_000, 200_000], 30_000 if mz.IS_CLOUD else 60_000)
        test_size = st.select_slider("אחוז לבדיקה (Test)", [0.2, 0.25, 0.3], 0.25, format_func=lambda v: f"{v:.0%}")
        if st.button("🚀 אמן מודל", type="primary", width="stretch"):
            with st.spinner("מאמן..."):
                st.session_state.last_run = train_one(model_name, params, balance, n_train, test_size)
    with right:
        m = mz.MODELS[model_name]
        st.markdown(f"### {model_name}  \n*{m['family']}*")
        st.markdown(m["how"])
        a, b = st.columns(2)
        a.success("**יתרונות:** " + m["pros"])
        b.warning("**חסרונות:** " + m["cons"])

    run_name = st.session_state.get("last_run")
    if run_name and run_name in st.session_state.runs:
        r = st.session_state.runs[run_name]
        st.divider()
        st.markdown(f"### תוצאות: {run_name}")
        thr = st.slider("סף החלטה: מעל איזו הסתברות נגדיר 'בסיכון'?", 0.01, 0.99,
                        float(np.round(r["y"].mean(), 2)), 0.01,
                        help="ברירת המחדל של sklearn היא 0.5, אבל כשהשיעור הוא 10%, כמעט אף אישה לא תעבור 0.5. נסו להזיז!")
        mt = mz.metrics_at(r["y"], r["proba"], thr)
        k = st.columns(5)
        k[0].metric("ROC-AUC", f"{mt['ROC-AUC']:.3f}", f"{mt['ROC-AUC'] - r['auc_train']:+.3f} מול Train",
                    delta_color="off", help="הפרש גדול בין Train ל-Test = Overfitting")
        k[1].metric("PR-AUC", f"{mt['PR-AUC']:.3f}", f"בסיס: {r['y'].mean():.3f}", delta_color="off")
        k[2].metric("Recall", f"{mt['Recall (רגישות)']:.1%}", help="מכל הלידות המוקדמות, כמה המודל תפס")
        k[3].metric("Precision", f"{mt['Precision (דיוק חיובי)']:.1%}", help="מכל מי שסומנה 'בסיכון', כמה באמת ילדו מוקדם")
        k[4].metric("Accuracy", f"{mt['Accuracy']:.1%}", help="מטעה בנתונים לא מאוזנים!")
        c1, c2, c3 = st.columns(3)
        cm = mt["_cm"]
        fig = go.Figure(go.Heatmap(z=cm, x=["חזוי: רגיל", "חזוי: בסיכון"], y=["בפועל: רגיל", "בפועל: מוקדם"],
                                   text=[[f"TN<br>{cm[0,0]:,}", f"FP<br>{cm[0,1]:,}"], [f"FN<br>{cm[1,0]:,}", f"TP<br>{cm[1,1]:,}"]],
                                   texttemplate="%{text}", colorscale=[[0, "#f2f7fd"], [1, BLUE]], showscale=False))
        fig.update_layout(title="מטריצת בלבול", yaxis_autorange="reversed")
        c1.plotly_chart(style_fig(fig, 340), width="stretch")
        fpr, tpr, _ = roc_curve(r["y"], r["proba"])
        fig = go.Figure([go.Scatter(x=fpr, y=tpr, line=dict(color=BLUE, width=2), name="המודל"),
                         go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=GRAY, dash="dot"), name="ניחוש")])
        fig.update_layout(title="עקומת ROC", xaxis_title="False Positive Rate", yaxis_title="Recall (TPR)", showlegend=False)
        c2.plotly_chart(style_fig(fig, 340), width="stretch")
        pr, rc, _ = precision_recall_curve(r["y"], r["proba"])
        fig = go.Figure([go.Scatter(x=rc, y=pr, line=dict(color=ORANGE, width=2), name="המודל")])
        fig.add_hline(y=r["y"].mean(), line_dash="dot", line_color=GRAY, annotation_text="בסיס")
        fig.update_layout(title="עקומת Precision-Recall", xaxis_title="Recall", yaxis_title="Precision", showlegend=False)
        c3.plotly_chart(style_fig(fig, 340), width="stretch")

        hist = pd.DataFrame({"הסתברות חזויה": r["proba"], "בפועל": np.where(r["y"] == 1, "לידה מוקדמת/נמוך", "רגיל")})
        fig = px.histogram(hist, x="הסתברות חזויה", color="בפועל", nbins=50, barmode="overlay", histnorm="probability",
                           color_discrete_map={"רגיל": BLUE, "לידה מוקדמת/נמוך": ORANGE}, opacity=.6,
                           title="איך המודל מפזר את ההסתברויות לכל קבוצה")
        fig.add_vline(x=thr, line_dash="dash", line_color=RED, annotation_text="הסף")
        st.plotly_chart(style_fig(fig, 340), width="stretch")
        st.caption("ככל ששתי ה'גבעות' רחוקות יותר זו מזו, המודל מפריד טוב יותר. הסף האדום קובע מי מסומנת 'בסיכון'.")

        ct = mz.coef_table(r["pipe"])
        if ct is not None:
            st.markdown("#### מקדמי הרגרסיה (Odds Ratios)")
            top = ct.head(15).iloc[::-1]
            fig = px.bar(top, x="Odds Ratio", y="משתנה", orientation="h", color=np.where(top["מקדם"] > 0, "מעלה סיכון", "מוריד סיכון"),
                         color_discrete_map={"מעלה סיכון": ORANGE, "מוריד סיכון": BLUE}, log_x=True)
            fig.add_vline(x=1, line_color=GRAY)
            fig.update_layout(legend_title="", yaxis_title="")
            st.plotly_chart(style_fig(fig, 480), width="stretch")
            st.caption("Odds Ratio של 2 = הסיכויים מוכפלים פי 2 כשהמשתנה עולה בסטיית תקן אחת (או כשהתכונה קיימת, למשתני 0/1 אחרי נרמול).")
        if r["model"] == "עץ החלטה":
            from sklearn.tree import export_text
            st.markdown("#### כך העץ 'חושב' (3 הרמות הראשונות)")
            names = [mz.pretty_feature(n) for n in mz.feature_names_out(r["pipe"])]
            st.code(export_text(r["pipe"].named_steps["model"], feature_names=names, max_depth=3, show_weights=False,
                                decimals=2), language=None)
            st.caption("הערכים מנורמלים (0 = ממוצע). class: 1 = העלה מנבא לידה מוקדמת.")

# ===========================================================================
# טאב 4: השוואה והבנת המודל
# ===========================================================================
def perm_imp(run_name: str, n: int = 6000):
    r = st.session_state.runs[run_name]
    if "perm" in r:
        return r["perm"]
    X, y = r["Xte"].iloc[:n], r["y"][:n]
    res = permutation_importance(r["pipe"], X, y, scoring="roc_auc", n_repeats=4, random_state=0, n_jobs=mz.N_JOBS)
    out = pd.DataFrame({"משתנה": [("⚠️ " if FIELDS[c]["timing"] == "late" else "") + FIELDS[c]["he"] for c in X.columns],
                        "ירידה ב-AUC": res.importances_mean, "סטיית תקן": res.importances_std,
                        "מתי ידוע": ["ידוע רק מאוחר (דליפה)" if FIELDS[c]["timing"] == "late" else "ידוע בטרימסטר 1"
                                     for c in X.columns]})
    r["perm"] = out.sort_values("ירידה ב-AUC")
    return r["perm"]


with tabs[3]:
    st.subheader("⚖️ השוואת כל המודלים שאימנתם")
    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("🏁 אמן את כל המודלים בהגדרות ברירת מחדל", width="stretch"):
            prog = st.progress(0.0)
            for i, name in enumerate(mz.MODELS):
                defaults = {p: v[3] for p, v in mz.MODELS[name]["params"].items()}
                prog.progress(i / len(mz.MODELS), text=f"מאמן {name}...")
                train_one(name, defaults, False, 30_000 if mz.IS_CLOUD else 60_000, 0.25)
            prog.progress(1.0, text="סיימנו!")
        if st.button("🗑️ נקה את כל האימונים", width="stretch"):
            st.session_state.runs = {}
            st.session_state.pop("last_run", None)
    runs = {k: v for k, v in st.session_state.runs.items() if v["target"] == target and v["feats"] == tuple(feats)}
    with c2:
        box("""<b>איך לקרוא את הטבלה:</b> המדד המרכזי הוא <b>ROC-AUC</b> (יכולת דירוג כללית) ו-<b>PR-AUC</b> (מתאים במיוחד לנתונים לא מאוזנים).
        Recall/Precision מחושבים בסף = שיעור הבסיס. השוו תמיד ל-Dummy: הוא קו האפס. מודל עם AUC Train גבוה בהרבה מ-Test עושה Overfitting.""")
    if not runs:
        st.info("עוד לא אומנו מודלים עם המשתנים והמטרה הנוכחיים. לחצו על הכפתור משמאל או עברו לטאב 3.")
    else:
        table = []
        for name, r in runs.items():
            mt = mz.metrics_at(r["y"], r["proba"], r["y"].mean())
            table.append({"מודל": name, "ROC-AUC (Test)": mt["ROC-AUC"], "AUC (Train)": r["auc_train"],
                          "PR-AUC": mt["PR-AUC"], "Recall": mt["Recall (רגישות)"], "Precision": mt["Precision (דיוק חיובי)"],
                          "F1": mt["F1"], "Accuracy": mt["Accuracy"], "זמן אימון (שנ')": r["fit_s"]})
        tbl = pd.DataFrame(table).sort_values("ROC-AUC (Test)", ascending=False)
        late_now = [f for f in feats if FIELDS[f]["timing"] == "late"]
        if late_now:
            st.error("⚠️ כל המודלים כאן כוללים משתנים 'מאוחרים' (" + ", ".join(FIELDS[f]["he"] for f in late_now)
                     + "). זו דליפת מידע, ולכן הציונים גבוהים מהמציאות. הסירו אותם בסרגל הצד כדי לקבל תמונה אמיתית.")
        st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns if c not in ("מודל",)})
                     .background_gradient(subset=["ROC-AUC (Test)", "PR-AUC"], cmap="Blues"),
                     hide_index=True, width="stretch")

        fig = go.Figure()
        for i, (name, r) in enumerate(sorted(runs.items(), key=lambda kv: -roc_auc_score(kv[1]["y"], kv[1]["proba"]))[:8]):
            fpr, tpr, _ = roc_curve(r["y"], r["proba"])
            idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 400)).astype(int)
            fig.add_trace(go.Scatter(x=fpr[idx], y=tpr[idx], name=name[:40], line=dict(width=2, color=SERIES[i % 8])))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=GRAY, dash="dot"), showlegend=False))
        fig.update_layout(title="עקומות ROC של כל המודלים", xaxis_title="False Positive Rate", yaxis_title="Recall")
        st.plotly_chart(style_fig(fig, 460), width="stretch")

        st.divider()
        st.subheader("🔍 להבין מודל אחד לעומק")
        pick = st.selectbox("בחרו אימון", list(runs), index=list(runs).index(tbl.iloc[0]["מודל"]))
        r = runs[pick]
        late_in_run = [f for f in r["feats"] if FIELDS[f]["timing"] == "late"]
        if late_in_run:
            st.error("⚠️ **דליפת מידע במודל הזה!** הוא משתמש ב: " + ", ".join(FIELDS[f]["he"] for f in late_in_run)
                     + ". המשתנים האלה נקבעים רק בהמשך ההיריון (מספר ביקורים נספר עד הלידה, סוכרת ויתר לחץ דם היריוניים "
                       "מאובחנים אחרי שבוע 20), ולכן המודל 'מציץ' בתשובה. ה-AUC שלו גבוה באופן לא אמיתי. "
                       "בחיזוי בטרימסטר הראשון ציפייה ריאלית היא AUC של בערך 0.62-0.70.")
        else:
            box("✅ המודל משתמש רק במשתנים שידועים בטרימסטר הראשון. אם משתנה 'מאוחר' (מסומן ⚠️) היה מופיע כאן בראש הרשימה, "
                "זה היה סימן לדליפת מידע: המודל לומד ממשהו שעוד לא קיים ברגע החיזוי.")
        a, b = st.columns(2)
        with a:
            with st.spinner("מחשב חשיבות משתנים (Permutation)..."):
                pi = perm_imp(pick)
            fig = px.bar(pi, x="ירידה ב-AUC", y="משתנה", orientation="h", error_x="סטיית תקן", color="מתי ידוע",
                         color_discrete_map={"ידוע בטרימסטר 1": BLUE, "ידוע רק מאוחר (דליפה)": ORANGE},
                         title="חשיבות משתנים (Permutation Importance)")
            fig.update_layout(yaxis_title="", legend_title="", legend=dict(orientation="h", y=-0.08))
            st.plotly_chart(style_fig(fig, max(400, 24 * len(pi))), width="stretch")
            st.caption("ערבבנו כל משתנה באקראי ובדקנו כמה ה-AUC ירד. ירידה גדולה = המודל באמת נשען עליו. "
                       "עובד לכל סוג מודל, ובודק תרומה **בתוך** המודל (בשונה מהדירוג בטאב 2).")
        with b:
            prob_true = pd.DataFrame({"p": r["proba"], "y": r["y"]})
            prob_true["bin"] = pd.qcut(prob_true["p"], 10, duplicates="drop")
            cal = prob_true.groupby("bin", observed=True).agg(חזוי=("p", "mean"), בפועל=("y", "mean")).reset_index()
            fig = go.Figure([go.Scatter(x=cal["חזוי"], y=cal["בפועל"], mode="lines+markers", line=dict(color=ORANGE, width=2),
                                        marker=dict(size=9), name="המודל"),
                             go.Scatter(x=[0, cal["חזוי"].max()], y=[0, cal["חזוי"].max()], line=dict(color=GRAY, dash="dot"), name="כיול מושלם")])
            fig.update_layout(title="כיול: האם 20% סיכון באמת אומר 20%?", xaxis_title="סיכון חזוי (ממוצע לעשירון)",
                              yaxis_title="שיעור בפועל", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(style_fig(fig, 400), width="stretch")
            st.caption("כל נקודה = עשירון של נשים לפי הסיכון החזוי. על הקו האפור = ההסתברויות אמינות. "
                       "איזון מחלקות מנפח את ההסתברויות (הנקודות מתחת לקו), וזה בסדר לדירוג אבל לא לתקשורת עם מטופלת.")

        st.markdown("#### 🧑‍⚕️ סימולטור: מה המודל אומר על אישה ספציפית?")
        box("שנו את הנתונים של אישה דמיונית וראו איך הסיכון החזוי משתנה. זו הדרך הכי טובה 'להרגיש' מה המודל למד.")
        prof = {}
        cols = st.columns(4)
        Xref = r["Xte"]
        for i, f in enumerate(r["feats"]):
            with cols[i % 4]:
                s = Xref[f].dropna()
                if FIELDS[f]["kind"] in ("bin",):
                    prof[f] = 1.0 if st.toggle(FIELDS[f]["he"], value=False, key=f"sim_{f}") else 0.0
                elif FIELDS[f]["kind"] == "cat" or s.nunique() <= 10:
                    opts = sorted(s.unique())
                    med = s.mode().iloc[0]
                    prof[f] = st.selectbox(FIELDS[f]["he"], opts, index=opts.index(med), key=f"sim_{f}",
                                           format_func=lambda v, f=f: value_label(f, v))
                else:
                    lo, hi = float(s.quantile(.01)), float(s.quantile(.99))
                    prof[f] = st.slider(FIELDS[f]["he"], lo, hi, float(s.median()), key=f"sim_{f}")
        p = r["pipe"].predict_proba(pd.DataFrame([prof])[list(r["feats"])])[0, 1]
        base = r["y"].mean()
        k1, k2 = st.columns(2)
        k1.metric("סיכון חזוי", f"{p:.1%}", f"פי {p / base:.1f} מהממוצע" if base else None, delta_color="off")
        k2.metric("ממוצע באוכלוסייה", f"{base:.1%}")
        if r["balance"]:
            st.caption("המודל אומן עם איזון מחלקות, ולכן ההסתברות המוחלטת מנופחת. השוו בעיקר 'פי כמה מהממוצע' בין פרופילים.")

# ===========================================================================
# טאב 5: דו"ח אוטומטי
# ===========================================================================
with tabs[4]:
    import subprocess
    import sys

    import streamlit.components.v1 as components

    st.subheader("📑 דו\"ח ניתוח אוטומטי: 5 השלבים, לבד")
    box("""הסקריפט <b>auto_analysis.py</b> עושה לבד את כל 'עבודת הנמלים': בחירת משתנים (הסרה ובנייה הדרגתית), הנדסת משתנים,
    כוונון של 4 מודלים באימות צולב, בחירת סף, ובדיקה סופית על סט שלא נגעו בו. התוצאה היא דו"ח מסכם בעברית.
    הוא משתמש רק במשתנים שידועים בטרימסטר הראשון, ולא מושפע מהבחירות בסרגל הצד.""")
    rep = HERE / "auto_report.html"
    c1, c2 = st.columns([1, 2])
    with c1:
        fast = st.toggle("גרסה מהירה (כ-4 דקות)", value=True, help="הגרסה המלאה לוקחת כ-15-25 דקות, ועדיף להריץ אותה מהטרמינל.")
        if mz.IS_CLOUD:
            st.info("באתר האינטרנט אין מספיק זיכרון להרצת הניתוח המלא. מריצים אותו במחשב ומעלים את auto_report.html ל-GitHub.")
        if st.button("▶️ הרץ ניתוח עכשיו", type="primary", width="stretch", disabled=mz.IS_CLOUD):
            cmd = [sys.executable, str(HERE / "auto_analysis.py"), "--data", path] + (["--fast"] if fast else [])
            with st.spinner("מריץ... אפשר לעקוב אחרי ההתקדמות בטרמינל"):
                proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            if proc.returncode != 0:
                st.error("הריצה נכשלה:")
                st.code(proc.stderr[-3000:], language=None)
    with c2:
        st.markdown("להרצה המלאה מהטרמינל:")
        st.code("python auto_analysis.py", language="bash")
    if rep.exists():
        html = rep.read_text(encoding="utf-8")
        st.caption(f"עודכן לאחרונה: {time.strftime('%d/%m/%Y %H:%M', time.localtime(rep.stat().st_mtime))}")
        st.download_button("⬇️ הורדת הדו\"ח (HTML)", html, file_name="auto_report.html", mime="text/html")
        components.html(html, height=1400, scrolling=True)
    else:
        st.info("עוד אין דו\"ח. לחצו על 'הרץ ניתוח עכשיו' או הריצו את הפקודה מהטרמינל.")

# ===========================================================================
# טאב 6: מילון מושגים
# ===========================================================================
with tabs[5]:
    st.subheader("📖 מילון מושגים למדען נתונים מתחיל")
    terms = {
        "Train / Test split": "מחלקים את הנתונים: על חלק אחד המודל לומד (Train), ועל חלק שהוא לא ראה בודקים אותו (Test). בלי זה אין לנו מושג אם המודל באמת יעבוד על נשים חדשות.",
        "Overfitting (התאמת יתר)": "המודל 'שינן' את נתוני האימון במקום ללמוד חוקיות. סימן מובהק: ציון גבוה מאוד ב-Train ונמוך יותר ב-Test.",
        "Data Leakage (דליפת מידע)": "שימוש במשתנה שלא היה זמין ברגע החיזוי. דוגמה: מספר ביקורי מעקב (PREVIS) נספר עד הלידה, אז היריון קצר = פחות ביקורים. המודל 'ירמה' ויקבל ציון מעולה שלא יתקיים במציאות.",
        "חוסר איזון (Class Imbalance)": "רק כ-10% מהלידות מוקדמות. מודל שאומר 'אף אחת לא בסיכון' מקבל 90% Accuracy ולא שווה כלום. פתרונות: מדדים מתאימים (Recall, PR-AUC), class_weight, שינוי סף.",
        "Accuracy": "אחוז התחזיות הנכונות. מטעה מאוד בנתונים לא מאוזנים.",
        "Recall (רגישות)": "מכל הנשים שבאמת ילדו מוקדם, כמה המודל זיהה. בבעיה רפואית של סינון זה בדרך כלל המדד החשוב ביותר: לא רוצים לפספס.",
        "Precision": "מכל הנשים שהמודל סימן 'בסיכון', כמה באמת ילדו מוקדם. נמוך = הרבה אזעקות שווא (ומשאבי מעקב מבוזבזים).",
        "F1": "ממוצע הרמוני של Recall ו-Precision. גבוה רק כששניהם סבירים.",
        "ROC-AUC": "ההסתברות שהמודל ידרג אישה שילדה מוקדם גבוה יותר מאישה שלא. 0.5 = ניחוש, 1 = מושלם. לא תלוי בסף.",
        "PR-AUC (Average Precision)": "שטח מתחת לעקומת Precision-Recall. רגיש יותר לחוסר איזון מ-ROC-AUC. קו הבסיס שלו = שיעור הלידות המוקדמות (כ-0.10), לא 0.5.",
        "סף החלטה (Threshold)": "המודל נותן הסתברות. אנחנו מחליטים מעל איזה ערך לסמן 'בסיכון'. סף נמוך = Recall גבוה ו-Precision נמוך, ולהפך.",
        "מטריצת בלבול": "טבלת 2x2: TP (זיהינו נכון), FN (פספסנו, המסוכן ביותר כאן), FP (אזעקת שווא), TN (נכון שאין סיכון).",
        "Odds Ratio": "פי כמה גדלים הסיכויים (odds) לתוצאה כשהמשתנה עולה ביחידה. 1 = אין השפעה.",
        "Permutation Importance": "מערבבים משתנה אחד ובודקים כמה הביצועים נפגעו. מראה על מה המודל באמת נשען.",
        "Imputation (השלמת חסרים)": "מילוי ערכים חסרים (למשל בחציון). כאן אנחנו גם מוסיפים עמודה 'היה חסר', כי עצם החוסר יכול להיות מידע (למשל: אב לא רשום).",
        "One-Hot Encoding": "הפיכת משתנה קטגוריאלי (כמו מוצא) לכמה עמודות 0/1, כדי שהמודל לא יחשוב ש'היספנית=7' גדול מ'לבנה=1'.",
        "נרמול (Scaling)": "הבאת כל המשתנים לסקאלה דומה (ממוצע 0, סטיית תקן 1). קריטי ל-KNN, לרגרסיה ולרשתות.",
        "Bagging / Boosting": "שתי דרכים לשלב הרבה מודלים חלשים: Bagging (Random Forest) מאמן במקביל וממצע; Boosting (Gradient Boosting) מאמן ברצף, כל אחד מתקן את הקודם.",
        "כיול (Calibration)": "האם ההסתברויות של המודל 'אמיתיות'. מודל יכול לדרג מצוין (AUC גבוה) ועדיין להגזים בהסתברויות.",
        "היפר-פרמטר": "הגדרה שאנחנו קובעים לפני האימון (עומק עץ, מספר עצים), בשונה מפרמטרים שהמודל לומד לבד (המקדמים).",
    }
    for t, d in terms.items():
        with st.expander(t):
            st.markdown(d)
