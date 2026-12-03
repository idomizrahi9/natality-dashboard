"""
natality_schema.py
==================
"מילון הנתונים" של הפרויקט: לכל משתנה שאנחנו מחלצים מקובץ הלידות של ה-CDC (Natality 2025)
שמור כאן מיקום העמודות בקובץ, שם בעברית, הסבר, סוג המשתנה, ואילו קודים מסמנים "לא ידוע".

גם prepare_data.py וגם dashboard.py משתמשים בקובץ הזה, כך שיש מקור אמת אחד.
המיקומים לקוחים מהמדריך "User Guide to the 2025 Natality Public Use File" (מספור מ-1, כולל הקצוות).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# סוגי משתנים:
#   num   - מספרי רציף (גיל, BMI, מספר סיגריות...)
#   ord   - סדר (קטגוריות עם סדר טבעי, כמו השכלה)
#   cat   - קטגוריאלי בלי סדר (מוצא, אמצעי תשלום)
#   bin   - כן/לא (Y/N)
#   target- משתנה מטרה (שבוע לידה, משקל לידה)
#
# timing:
#   "early" - ידוע כבר בטרימסטר הראשון (או לפני ההיריון) => מותר לשימוש בחיזוי מוקדם
#   "late"  - נקבע רק בהמשך ההיריון => שימוש בו בחיזוי מוקדם הוא "דליפת מידע" (data leakage)
#   "outcome" - תוצאת הלידה עצמה
# ---------------------------------------------------------------------------

FIELDS: dict[str, dict] = {
    # ---------------- דמוגרפיה של האם ----------------
    "MAGER": dict(pos=(75, 76), kind="num", timing="early", he="אמא: גיל",
                  desc="גיל האם בשנים. 12 = גיל 12 ומטה, 50 = גיל 50 ומעלה.", unknown=[]),
    "MRACEHISP": dict(pos=(117, 117), kind="cat", timing="early", he="אמא: מוצא/גזע",
                      desc="שילוב של גזע ומוצא היספני.", unknown=["8"],
                      labels={"1": "לבנה לא-היספנית", "2": "שחורה לא-היספנית", "3": "ילידית אמריקאית",
                              "4": "אסייתית", "5": "איי האוקיינוס השקט", "6": "יותר מגזע אחד",
                              "7": "היספנית", "8": "לא ידוע"}),
    "DMAR": dict(pos=(120, 120), kind="cat", timing="early", he="מצב משפחתי",
                 desc="1 = נשואה, 2 = לא נשואה.", unknown=["9"],
                 labels={"1": "נשואה", "2": "לא נשואה", "9": "לא ידוע"}),
    "FRACEHISP": dict(pos=(162, 162), kind="cat", timing="early", he="אבא: מוצא/גזע",
                      desc="שילוב של גזע ומוצא היספני של האב. 8/9 = לא ידוע (נפוץ כשהאב לא רשום).",
                      unknown=["8", "9"],
                      labels={"1": "לבן לא-היספני", "2": "שחור לא-היספני", "3": "יליד אמריקאי",
                              "4": "אסייתי", "5": "איי האוקיינוס השקט", "6": "יותר מגזע אחד",
                              "7": "היספני", "8": "לא ידוע", "9": "לא ידוע"}),
    "FEDUC": dict(pos=(163, 163), kind="ord", timing="early", he="אבא: השכלה",
                  desc="אותו קידוד כמו השכלת האם (1-8). 9 = לא ידוע.", unknown=["9"]),
    "MBSTATE_REC": dict(pos=(84, 84), kind="cat", timing="early", he="אמא: מקום לידה",
                        desc="1 = נולדה בארה\"ב, 2 = נולדה מחוץ לארה\"ב. תחליף חלקי למיקום גיאוגרפי, שאינו בקובץ הציבורי.",
                        unknown=["3"], labels={"1": "ילידת ארה\"ב", "2": "נולדה בחו\"ל", "3": "לא ידוע"}),
    "MEDUC": dict(pos=(124, 124), kind="ord", timing="early", he="אמא: השכלה",
                  desc="1 = עד 8 שנות לימוד ... 8 = דוקטורט/מקצוע חופשי.", unknown=["9"],
                  labels={"1": "עד כיתה ח'", "2": "תיכון ללא תעודה", "3": "תיכון/בגרות", "4": "לימודים ללא תואר",
                          "5": "תואר הנדסאי", "6": "תואר ראשון", "7": "תואר שני", "8": "דוקטורט/מקצועי",
                          "9": "לא ידוע"}),
    "FAGECOMB": dict(pos=(147, 148), kind="num", timing="early", he="אבא: גיל",
                     desc="גיל האב בשנים. 99 = לא ידוע (נפוץ כשהאב לא רשום).", unknown=["99"]),
    "PAY": dict(pos=(435, 435), kind="cat", timing="early", he="מקור תשלום ללידה",
                desc="משמש לרוב כאינדיקציה למצב סוציו-אקונומי (Medicaid = ביטוח ממשלתי למעוטי הכנסה).",
                unknown=["9"],
                labels={"1": "Medicaid", "2": "ביטוח פרטי", "3": "תשלום עצמי", "4": "שירותי בריאות לילידים",
                        "5": "ביטוח צבאי", "6": "ממשלתי אחר", "8": "אחר", "9": "לא ידוע"}),
    "WIC": dict(pos=(251, 251), kind="bin", timing="early", he="תוכנית תזונה WIC",
                desc="האם קיבלה סיוע מזון ממשלתי (WIC) בהיריון. אינדיקציה להכנסה נמוכה.", unknown=["U"]),

    # ---------------- היסטוריה מיילדותית ----------------
    "PRIORLIVE": dict(pos=(171, 172), kind="num", timing="early", he="ילדים חיים מלידות קודמות",
                      desc="מספר הילדים מלידות קודמות שעדיין בחיים.", unknown=["99"]),
    "PRIORTERM": dict(pos=(175, 176), kind="num", timing="early", he="הפלות/הפסקות היריון קודמות",
                      desc="מספר היריונות קודמים שלא הסתיימו בלידה חיה.", unknown=["99"]),
    "LBO_REC": dict(pos=(179, 179), kind="ord", timing="early", he="מספר הלידה (סדר)",
                    desc="זו הלידה החיה ה-כמה של האם (1 = לידה ראשונה, 8 = שמינית ומעלה).", unknown=["9"]),
    "ILP_R": dict(pos=(214, 216), kind="ord", timing="early", he="מרווח מההיריון הקודם (קבוצות)",
                  desc="בקובץ המרווח נמדד עד תאריך הלידה הנוכחית, ולכן לידה מוקדמת מקצרת אותו (דליפה). "
                       "כדי לנטרל את זה הוא מחולק לקבוצות רחבות: היריון ראשון, פחות משנתיים, 2-5 שנים, יותר מ-5 שנים.",
                  unknown=["999"],
                  labels={"0": "היריון ראשון", "1": "פחות משנתיים", "2": "2-5 שנים", "3": "יותר מ-5 שנים"}),
    "RF_PPTERM": dict(pos=(318, 318), kind="bin", timing="early", he="לידה מוקדמת בעבר",
                      desc="האם הייתה לאם לידה מוקדמת בעבר. ידוע כגורם הסיכון החזק ביותר.", unknown=["U"]),
    "RF_CESAR": dict(pos=(331, 331), kind="bin", timing="early", he="ניתוח קיסרי בעבר",
                     desc="האם עברה ניתוח קיסרי בלידה קודמת.", unknown=["U"]),
    "RF_INFTR": dict(pos=(325, 325), kind="bin", timing="early", he="טיפולי פוריות",
                     desc="ההיריון הושג בעזרת טיפולי פוריות.", unknown=["U"]),

    # ---------------- בריאות האם לפני ההיריון ----------------
    "M_Ht_In": dict(pos=(280, 281), kind="num", timing="early", he="אמא: גובה (אינץ')",
                    desc="גובה האם באינץ'. 99 = לא ידוע.", unknown=["99"]),
    "PWgt_R": dict(pos=(292, 294), kind="num", timing="early", he="משקל לפני ההיריון (פאונד)",
                   desc="משקל האם לפני ההיריון בפאונד. 999 = לא ידוע.", unknown=["999"]),
    "BMI": dict(pos=(283, 286), kind="num", timing="early", he="BMI לפני ההיריון",
                desc="מדד מסת גוף לפני ההיריון. 99.9 = לא ידוע.", unknown=["99.9"]),
    "CIG_0": dict(pos=(253, 254), kind="num", timing="early", he="סיגריות ליום לפני ההיריון",
                  desc="מספר סיגריות ליום ב-3 החודשים שלפני ההיריון. 99 = לא ידוע.", unknown=["99"]),
    "CIG_1": dict(pos=(255, 256), kind="num", timing="early", he="סיגריות ליום בטרימסטר 1",
                  desc="מספר סיגריות ליום בשליש הראשון. 99 = לא ידוע.", unknown=["99"]),
    "RF_PDIAB": dict(pos=(313, 313), kind="bin", timing="early", he="סוכרת לפני ההיריון",
                     desc="סוכרת שאובחנה לפני ההיריון.", unknown=["U"]),
    "RF_PHYPE": dict(pos=(315, 315), kind="bin", timing="early", he="יתר לחץ דם לפני ההיריון",
                     desc="יתר לחץ דם כרוני שאובחן לפני ההיריון.", unknown=["U"]),
    "PRECARE": dict(pos=(224, 225), kind="num", timing="late", he="חודש תחילת מעקב היריון",
                    desc="באיזה חודש התחיל המעקב (0 = ללא, עד 10). ערכים מעל 3 לא ידועים בטרימסטר הראשון, "
                         "ומי שילדה מוקדם לא יכולה להתחיל מעקב מאוחר. לכן מסומן כמשתנה מאוחר (דליפה).",
                    unknown=["99"]),
    "DPLURAL": dict(pos=(454, 454), kind="ord", timing="early", he="מספר עוברים",
                    desc="1 = יחיד, 2 = תאומים, 3 = שלישייה, 4 = ארבעה ומעלה. מזוהה באולטרסאונד מוקדם.",
                    unknown=[], labels={"1": "יחיד", "2": "תאומים", "3": "שלישייה", "4": "4+"}),

    # ---------------- משתנים שנקבעים מאוחר (דליפת מידע!) ----------------
    "RF_GDIAB": dict(pos=(314, 314), kind="bin", timing="late", he="סוכרת היריון",
                     desc="מאובחנת בדרך כלל בשבועות 24-28, כלומר אחרי הטרימסטר הראשון.", unknown=["U"]),
    "RF_GHYPE": dict(pos=(316, 316), kind="bin", timing="late", he="יתר לחץ דם היריוני",
                     desc="מופיע אחרי שבוע 20, ולכן לא ידוע בטרימסטר הראשון.", unknown=["U"]),
    "RF_EHYPE": dict(pos=(317, 317), kind="bin", timing="late", he="רעלת היריון (אקלמפסיה)",
                     desc="סיבוך של סוף ההיריון. קשור חזק ללידה מוקדמת, אבל לא ידוע מראש.", unknown=["U"]),
    "PREVIS": dict(pos=(238, 239), kind="num", timing="late", he="מספר ביקורי מעקב היריון",
                   desc="סך הביקורים לאורך כל ההיריון. היריון קצר = פחות ביקורים, ולכן המשתנה 'יודע' את התשובה. דליפת מידע קלאסית!",
                   unknown=["99"]),
    "SEX": dict(pos=(475, 475), kind="bin", timing="late", he="מין התינוק",
                desc="M/F. ידוע לרוב רק באמצע ההיריון.", unknown=[]),

    # ---------------- משתני תוצאה ----------------
    "OEGest_Comb": dict(pos=(499, 500), kind="target", timing="outcome", he="שבוע לידה (הערכה מיילדותית)",
                        desc="שבוע ההיריון שבו נולד התינוק, לפי הערכת הרופא. 99 = לא ידוע.", unknown=["99"]),
    "COMBGEST": dict(pos=(490, 491), kind="target", timing="outcome", he="שבוע לידה (משולב, לפי וסת)",
                     desc="שבוע לידה מחושב לפי תאריך הווסת האחרונה. 99 = לא ידוע.", unknown=["99"]),
    "DBWT": dict(pos=(504, 507), kind="target", timing="outcome", he="משקל לידה (גרם)",
                 desc="משקל התינוק בגרמים. 9999 = לא ידוע.", unknown=["9999"]),
}

TARGETS = {
    "PRETERM": dict(he="לידה מוקדמת (לפני שבוע 37)", source="OEGest_Comb", rule="< 37 שבועות"),
    "LBW": dict(he="משקל לידה נמוך (מתחת ל-2,500 גרם)", source="DBWT", rule="< 2500 גרם"),
}

# עמודות שה-CDC מקודד כ-Y/N/U
BIN_COLS = [c for c, f in FIELDS.items() if f["kind"] == "bin" and c != "SEX"]


def colspecs():
    """ממיר את המיקומים של המדריך (מ-1, כולל) לפורמט של pandas.read_fwf (מ-0, לא כולל סוף)."""
    names = list(FIELDS)
    specs = [(FIELDS[n]["pos"][0] - 1, FIELDS[n]["pos"][1]) for n in names]
    return names, specs


def raw_to_compact(df: pd.DataFrame) -> pd.DataFrame:
    """
    מקבל טבלה שנקראה מהקובץ כטקסט (str) ושומר אותה בצורה חסכונית, עדיין עם הקודים המקוריים
    של ה-CDC (כולל 99, U וכו'). את הניקוי עצמו עושים ב-clean() כדי שאפשר יהיה לראות 'לפני ואחרי'.
    """
    out = pd.DataFrame(index=df.index)
    for c, f in FIELDS.items():
        s = df[c].astype("string").str.strip().replace("", pd.NA)
        if f["kind"] in ("num", "target", "ord") or (f["kind"] == "cat"):
            out[c] = pd.to_numeric(s, errors="coerce").astype("float32")
        else:
            out[c] = s.astype("category")
    return out


def _is_unknown(series: pd.Series, codes: list[str]) -> pd.Series:
    if not codes:
        return pd.Series(False, index=series.index)
    if pd.api.types.is_numeric_dtype(series):
        nums = [float(x) for x in codes]
        return series.isin(nums)
    return series.astype("string").isin(codes).fillna(False)


def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    """טבלה שמראה לכל משתנה: כמה ריקים (אזור שלא מדווח) וכמה קודים של 'לא ידוע'."""
    rows = []
    n = len(raw)
    for c, f in FIELDS.items():
        if c not in raw:
            continue
        blank = raw[c].isna().sum()
        unk = _is_unknown(raw[c], f["unknown"]).sum()
        rows.append(dict(משתנה=c, שם=f["he"], ריקים=int(blank), **{"קודי 'לא ידוע'": int(unk)},
                         **{"% חסר בסה\"כ": round(100 * (blank + unk) / max(n, 1), 2)},
                         **{"קודים שמסמנים חסר": ", ".join(f["unknown"]) or "-"}))
    return pd.DataFrame(rows).sort_values("% חסר בסה\"כ", ascending=False)


def clean(raw: pd.DataFrame, singletons_only: bool = False) -> pd.DataFrame:
    """
    שלב ניקוי הנתונים:
      1. כל קוד של 'לא ידוע' (99, 999, 99.9, U ...) הופך ל-NaN, כדי שלא ייחשב כמספר אמיתי.
      2. משתני Y/N הופכים ל-1/0.
      3. נבנים משתני המטרה: PRETERM (שבוע < 37) ו-LBW (משקל < 2500 גרם).
      4. אופציונלי: משאירים רק לידות של עובר יחיד (תאומים כמעט תמיד נולדים מוקדם ומטשטשים את התמונה).
    """
    df = raw.copy()
    for c, f in FIELDS.items():
        if c not in df:
            continue
        mask = _is_unknown(df[c], f["unknown"])
        if f["kind"] == "bin":
            s = df[c].astype("string")
            if c == "SEX":
                df[c] = s.map({"M": 1.0, "F": 0.0}).astype("float32")
            else:
                df[c] = s.map({"Y": 1.0, "N": 0.0}).astype("float32")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
            df.loc[mask, c] = np.nan

    if "ILP_R" in df:
        # המרווח נמדד עד הלידה הנוכחית => מחלקים לקבוצות רחבות. 888 = אין היריון קודם, 0-3 = תאומים (לא מידע אמיתי)
        v = df["ILP_R"]
        df["ILP_R"] = np.select([v == 888, v <= 3, v < 24, v < 60, v >= 60], [0, np.nan, 1, 2, 3],
                                default=np.nan).astype("float32")

    if "OEGest_Comb" in df:
        g = df["OEGest_Comb"]
        df["PRETERM"] = np.where(g.isna(), np.nan, (g < 37).astype(float))
    if "DBWT" in df:
        w = df["DBWT"]
        df["LBW"] = np.where(w.isna(), np.nan, (w < 2500).astype(float))
    if singletons_only and "DPLURAL" in df:
        df = df[df["DPLURAL"] == 1]
    return df


def feature_list(timing: str | None = "early") -> list[str]:
    """רשימת המשתנים המסבירים. timing='early' מחזיר רק משתנים שידועים בטרימסטר הראשון."""
    return [c for c, f in FIELDS.items()
            if f["kind"] != "target" and (timing is None or f["timing"] == timing)]


def label(col: str) -> str:
    if col in FIELDS:
        return f"{FIELDS[col]['he']} ({col})"
    if col in TARGETS:
        return TARGETS[col]["he"]
    return col
