"""
Shared access to Damodaran's industry-level datasets.

Two datasets are used by the engine:

  * betas.xls   - industry betas (unlevered, cash-corrected) and industry
                  debt-to-equity ratios, used by the bottom-up beta policy and
                  by the capital-structure resolver;
  * capex.xls   - industry capital-expenditure and reinvestment statistics,
                  from which the industry sales-to-capital ratio is taken.

Both are fetched once and cached as dated local snapshots under dcf/data/, so
that every valuation in a batch - and every figure in the thesis - refers to
the same, reproducible industry benchmark. Damodaran updates the files each
January; the snapshot date is therefore part of the methodology and should be
cited.


INDUSTRY MATCHING
-----------------
Mapping a vendor industry label to a Damodaran industry is the single most
consequential lookup in the private pipeline. In public mode a bad match
degrades one optional beta policy. In private mode the bottom-up beta is the
only beta available, so the match determines the cost of equity outright.

The previous implementation scored candidates by counting how many tokens of
the vendor label appeared as substrings of the Damodaran name. That failed in
three distinct ways, each observed in testing:

  1. Negation inverted the match. "Beverages - Non-Alcoholic" scored a point
     against "Beverage (Alcoholic)" because the word is contained in the
     label, while "Beverage (Soft)" scored nothing. Coca-Cola was valued as a
     brewer.

  2. Plural and singular did not match. "Beverages" is not a substring of
     "Beverage", so the one token that should have disambiguated the category
     contributed nothing.

  3. Ties were broken by file order. "Software - Infrastructure" scores one
     point against Software (Entertainment), Software (Internet) and Software
     (System & Application) alike; the sort is stable, so the first row in the
     spreadsheet won. Microsoft was valued against entertainment software, an
     unlevered beta of 1.02 instead of 1.25.

The replacement has two layers. An explicit mapping table handles the vendor
labels actually observed in the S&P 500 sample, because comparable-set
selection is a judgement that should be made deliberately and recorded, not
delegated to string similarity - a point Damodaran makes directly when he
discards a two-firm comparable set in favour of a twenty-two-firm one. A
repaired fuzzy matcher handles anything outside the table, and logs when it
does so, so that unmapped labels surface rather than passing silently.

Tie-breaking, where it is still needed, prefers the industry with more
constituent firms. That is not arbitrary: the standard error of an average
falls with the square root of the sample size, so the larger group yields the
more precise estimate. It is the same reasoning that justifies bottom-up betas
in the first place.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"

DATASETS = {
    "betas": (
        "https://pages.stern.nyu.edu/~adamodar/pc/datasets/betas.xls",
        "betas.xls",
    ),
    "capex": (
        "https://pages.stern.nyu.edu/~adamodar/pc/datasets/capex.xls",
        "capex.xls",
    ),
}

# Industries built from few constituents carry a large standard error and
# undercut the averaging argument that motivates the bottom-up approach.
# Matches below this count are logged so they can be reviewed.
THIN_COMPARABLE_SET = 15


# ---------------------------------------------------------------------------
# Explicit mapping: vendor label -> Damodaran industry
# ---------------------------------------------------------------------------
#
# Covers every industry observed in the S&P 500 sample plus common labels
# outside it. Keys are lowercase vendor strings.
#
# REVIEW REQUIRED. Entries marked AMBIGUOUS involve a genuine judgement between
# two defensible Damodaran categories. They reflect a reading of what the
# business actually does, not a mechanical rule, and should be checked by
# someone with domain knowledge before the results are written up. Recording
# the choices here rather than burying them in a matcher is what makes them
# reviewable at all.

INDUSTRY_MAP: dict[str, str] = {
    # --- technology ----------------------------------------------------
    "software - infrastructure": "Software (System & Application)",
    "software - application": "Software (System & Application)",
    "information technology services": "Information Services",   # AMBIGUOUS: vs Computer Services
    "computer hardware": "Computers/Peripherals",
    "consumer electronics": "Electronics (Consumer & Office)",
    "electronic components": "Electronics (General)",
    "electronic gaming & multimedia": "Software (Entertainment)",
    "scientific & technical instruments": "Electronics (General)",  # AMBIGUOUS
    "semiconductors": "Semiconductor",
    "semiconductor equipment & materials": "Semiconductor Equip",
    "communication equipment": "Telecom. Equipment",
    "internet content & information": "Software (Internet)",
    "solar": "Green & Renewable Energy",

    # --- healthcare ----------------------------------------------------
    "drug manufacturers - general": "Drugs (Pharmaceutical)",
    "drug manufacturers - specialty & generic": "Drugs (Pharmaceutical)",
    "biotechnology": "Drugs (Biotechnology)",
    "medical devices": "Healthcare Products",
    "medical instruments & supplies": "Healthcare Products",
    "diagnostics & research": "Healthcare Products",             # AMBIGUOUS
    "medical care facilities": "Hospitals/Healthcare Facilities",
    "medical distribution": "Healthcare Support Services",
    "healthcare plans": "Healthcare Support Services",
    "health information services": "Heathcare Information and Technology",

    # --- consumer ------------------------------------------------------
    "beverages - non-alcoholic": "Beverage (Soft)",
    "beverages - brewers": "Beverage (Alcoholic)",
    "beverages - wineries & distilleries": "Beverage (Alcoholic)",
    "packaged foods": "Food Processing",
    "confectioners": "Food Processing",
    "farm products": "Farming/Agriculture",
    "food distribution": "Food Wholesalers",
    "grocery stores": "Retail (Grocery and Food)",
    "tobacco": "Tobacco",
    "household & personal products": "Household Products",
    "apparel manufacturing": "Apparel",
    "textile manufacturing": "Apparel",
    "footwear & accessories": "Shoe",
    "luxury goods": "Retail (Special Lines)",
    "furnishings, fixtures & appliances": "Furn/Home Furnishings",
    "restaurants": "Restaurant/Dining",
    "leisure": "Recreation",
    "recreational vehicles": "Recreation",
    "travel services": "Recreation",                              # AMBIGUOUS
    "lodging": "Hotel/Gaming",
    "resorts & casinos": "Hotel/Gaming",
    "gambling": "Hotel/Gaming",
    "entertainment": "Entertainment",
    "broadcasting": "Broadcasting",
    "publishing": "Publishing & Newspapers",
    "advertising agencies": "Advertising",

    # --- retail --------------------------------------------------------
    "specialty retail": "Retail (Special Lines)",
    "apparel retail": "Retail (Special Lines)",
    "discount stores": "Retail (General)",
    "department stores": "Retail (General)",
    "internet retail": "Retail (General)",                        # AMBIGUOUS
    "home improvement retail": "Retail (Building Supply)",
    "auto & truck dealerships": "Retail (Automotive)",
    "industrial distribution": "Retail (Distributors)",

    # --- industrials ---------------------------------------------------
    "aerospace & defense": "Aerospace/Defense",
    "farm & heavy construction machinery": "Machinery",
    "specialty industrial machinery": "Machinery",
    "tools & accessories": "Machinery",
    "electrical equipment & parts": "Electrical Equipment",
    "engineering & construction": "Engineering/Construction",
    "residential construction": "Homebuilding",
    "building materials": "Building Materials",
    "building products & equipment": "Construction Supplies",
    "auto manufacturers": "Auto & Truck",
    "auto parts": "Auto Parts",
    "packaging & containers": "Packaging & Container",
    "pollution & treatment controls": "Environmental & Waste Services",
    "waste management": "Environmental & Waste Services",
    "conglomerates": "Diversified",
    "consulting services": "Business & Consumer Services",
    "specialty business services": "Business & Consumer Services",
    "security & protection services": "Business & Consumer Services",
    "staffing & employment services": "Business & Consumer Services",
    "rental & leasing services": "Business & Consumer Services",
    "personal services": "Business & Consumer Services",
    "education & training services": "Education",

    # --- transport -----------------------------------------------------
    "airlines": "Air Transport",
    "railroads": "Transportation (Railroads)",
    "trucking": "Trucking",
    "integrated freight & logistics": "Transportation",
    "marine shipping": "Shipbuilding & Marine",

    # --- energy and materials ------------------------------------------
    "oil & gas e&p": "Oil/Gas (Production and Exploration)",
    "oil & gas integrated": "Oil/Gas (Integrated)",
    "oil & gas midstream": "Oil/Gas Distribution",
    "oil & gas refining & marketing": "Oil/Gas (Integrated)",     # AMBIGUOUS
    "oil & gas equipment & services": "Oilfield Svcs/Equip.",
    "thermal coal": "Coal & Related Energy",
    "coking coal": "Coal & Related Energy",
    "uranium": "Metals & Mining",
    "chemicals": "Chemical (Diversified)",
    "specialty chemicals": "Chemical (Specialty)",
    "agricultural inputs": "Chemical (Basic)",                    # AMBIGUOUS
    "steel": "Steel",
    "copper": "Metals & Mining",
    "aluminum": "Metals & Mining",
    "other industrial metals & mining": "Metals & Mining",
    "gold": "Precious Metals",
    "silver": "Precious Metals",
    "paper & paper products": "Paper/Forest Products",
    "lumber & wood production": "Paper/Forest Products",

    # --- utilities -----------------------------------------------------
    "utilities - regulated electric": "Power",
    "utilities - independent power producers": "Power",
    "utilities - renewable": "Green & Renewable Energy",
    "utilities - regulated gas": "Utility (General)",
    "utilities - diversified": "Utility (General)",
    "utilities - regulated water": "Utility (Water)",

    # --- telecoms ------------------------------------------------------
    "telecom services": "Telecom. Services",

    # --- real estate and financials (mostly excluded upstream) ---------
    "real estate services": "Real Estate (Operations & Services)",
    "asset management": "Investments & Asset Management",
    "capital markets": "Brokerage & Investment Banking",
    "financial data & stock exchanges": "Financial Svcs. (Non-bank & Insurance)",
    "insurance brokers": "Insurance (General)",
}

# Words that reverse the meaning of the token following them.
_NEGATIONS = {"non", "ex", "excluding", "without"}

_STOPWORDS = {"and", "the", "for", "with", "services", "service", "general",
              "other", "products", "product"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _download(url: str, dest: Path) -> None:
    import requests
    log.info("Downloading Damodaran dataset from %s ...", url)
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    log.info("Saved snapshot to %s", dest)


@lru_cache(maxsize=8)
def load_damodaran_dataset(name: str) -> pd.DataFrame:
    """
    Load a Damodaran industry dataset by registry name ('betas', 'capex').

    Uses the local snapshot when present; downloads and caches it otherwise.
    Locates the header row by scanning for a cell containing 'Industry Name',
    because the spreadsheets carry title rows above the header and the offset
    changes between vintages.
    """
    if name not in DATASETS:
        raise KeyError(f"Unknown Damodaran dataset {name!r}; known: {sorted(DATASETS)}")

    url, fname = DATASETS[name]
    path = DATA_DIR / fname
    if not path.exists():
        _download(url, path)

    xls = pd.ExcelFile(path)

    for sheet in xls.sheet_names:
        raw = xls.parse(sheet, header=None)
        for i in range(min(len(raw), 25)):
            row_vals = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
            if any("industry name" in v for v in row_vals):
                df = xls.parse(sheet, header=i)
                df.columns = [str(c).strip() for c in df.columns]
                log.info("Damodaran %s: sheet=%r header_row=%d shape=%s",
                         name, sheet, i, df.shape)
                return df

    df = xls.parse(xls.sheet_names[0])
    df.columns = [str(c).strip() for c in df.columns]
    log.warning("Damodaran %s: header row not found; using first sheet %s", name, df.shape)
    return df


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _industry_column(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        lc = str(c).lower()
        if "industry" in lc and "name" in lc:
            return c
    return None


def _firm_count_column(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        lc = str(c).lower()
        if "number" in lc and "firm" in lc:
            return c
    return None


def _singular(token: str) -> str:
    """
    Crude singularisation, enough for industry labels.

    'beverages' -> 'beverage', 'utilities' -> 'utilit', 'gas' -> 'gas'.
    Exactness is not required: both sides of the comparison pass through the
    same function, so a consistent mangling still matches.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenise(text: str) -> tuple[set[str], set[str]]:
    """
    Split a label into positive tokens and negated tokens.

    'beverages - non-alcoholic' -> ({'beverage'}, {'alcoholic'})

    Separating the two is what stops a negated category matching the thing it
    negates, which is how Coca-Cola came to be valued as a brewer.
    """
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(text).lower())
    raw = [t for t in cleaned.split() if len(t) > 1]

    positive: set[str] = set()
    negated: set[str] = set()
    negate_next = False

    for tok in raw:
        if tok in _NEGATIONS:
            negate_next = True
            continue
        s = _singular(tok)
        if s in _STOPWORDS:
            negate_next = False
            continue
        if negate_next:
            negated.add(s)
            negate_next = False
        else:
            positive.add(s)

    return positive, negated


def _score(guess_pos: set[str], guess_neg: set[str], name: str) -> float:
    """
    Similarity between a vendor label and a Damodaran industry name.

    Overlap is normalised by both token sets rather than counted raw, so that a
    candidate matching one word out of six is not treated as equal to one
    matching two words out of two. A candidate containing a token the vendor
    label explicitly negates is rejected outright.
    """
    name_pos, _ = _tokenise(name)
    if not name_pos or not guess_pos:
        return 0.0

    if guess_neg & name_pos:
        return 0.0

    overlap = guess_pos & name_pos
    if not overlap:
        return 0.0

    precision = len(overlap) / len(name_pos)
    recall = len(overlap) / len(guess_pos)
    return 2 * precision * recall / (precision + recall)


def match_industry(df: pd.DataFrame, industry_guess: str) -> tuple[Optional[str], str]:
    """
    Resolve a vendor industry label to a Damodaran industry name.

    Returns (name, basis) where basis records how the match was made, so that
    a reader of the batch output can distinguish a deliberate mapping from a
    string-similarity guess.
    """
    if df is None or df.empty or not industry_guess:
        return None, "no_input"

    ind_col = _industry_column(df)
    if ind_col is None:
        return None, "no_industry_column"

    names = [str(n) for n in df[ind_col].dropna().tolist()]
    name_set = set(names)

    key = str(industry_guess).strip().lower()
    mapped = INDUSTRY_MAP.get(key)
    if mapped:
        if mapped in name_set:
            return mapped, "explicit_map"
        log.error("Industry map points %r at %r, which is not in the dataset. "
                  "The dataset vintage has probably renamed it - fix INDUSTRY_MAP.",
                  industry_guess, mapped)

    guess_pos, guess_neg = _tokenise(industry_guess)
    count_col = _firm_count_column(df)

    scored = []
    for n in names:
        s = _score(guess_pos, guess_neg, n)
        if s > 0:
            firms = 0.0
            if count_col is not None:
                try:
                    firms = float(df.loc[df[ind_col] == n, count_col].iloc[0])
                except Exception:
                    firms = 0.0
            scored.append((s, firms, n))

    if not scored:
        log.warning("Industry match: no candidate for %r; add it to INDUSTRY_MAP",
                    industry_guess)
        return None, "no_match"

    # Tie-break on the number of constituent firms: the larger group gives the
    # more precise average, which is the whole point of a bottom-up beta.
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_score, best_firms, best_name = scored[0]

    tied = [s for s in scored if abs(s[0] - best_score) < 1e-9]
    basis = f"fuzzy:{best_score:.2f}"
    if len(tied) > 1:
        basis += f"_tiebreak_on_{int(best_firms)}_firms"
        log.warning("Industry match for %r: %d candidates tied at %.2f; chose %r "
                    "(%d firms). Consider an explicit INDUSTRY_MAP entry.",
                    industry_guess, len(tied), best_score, best_name, int(best_firms))
    else:
        log.info("Industry match for %r -> %r (fuzzy score %.2f)",
                 industry_guess, best_name, best_score)

    return best_name, basis


def find_industry_row(df: pd.DataFrame, industry_guess: str) -> Optional[pd.Series]:
    """
    Return the dataset row for the best-matching industry.

    Retained with its original signature: capital_structure.py and the
    accessors below depend on it.
    """
    name, _ = match_industry(df, industry_guess)
    if name is None:
        return None
    ind_col = _industry_column(df)
    rows = df[df[ind_col] == name]
    return rows.iloc[0] if len(rows) else None


def _find_column(row: pd.Series, keyword_sets: list[list[str]]) -> Optional[str]:
    """Return the first column of `row` whose name contains every keyword of a set."""
    for kws in keyword_sets:
        for c in row.index:
            lc = str(c).lower()
            if all(k in lc for k in kws):
                return c
    return None


def _as_float(v) -> Optional[float]:
    try:
        f = float(v)
        return f if f == f else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Public accessors
# ---------------------------------------------------------------------------

def industry_unlevered_beta(industry_guess: str) -> tuple[Optional[float], Optional[str]]:
    """
    Damodaran unlevered beta corrected for cash, for the best-matching industry.

    Warns when the matched industry rests on few constituent firms: a sector
    beta averaged over eight companies carries a standard error that undercuts
    the reason for preferring a sector beta at all, and the batch output should
    make those cases visible rather than presenting them as equivalent to a
    match over three hundred.
    """
    try:
        df = load_damodaran_dataset("betas")
    except Exception as exc:
        log.warning("Damodaran betas unavailable: %s", exc)
        return None, None

    name, basis = match_industry(df, industry_guess)
    if name is None:
        return None, None

    ind_col = _industry_column(df)
    row = df[df[ind_col] == name].iloc[0]

    count_col = _firm_count_column(df)
    if count_col is not None:
        firms = _as_float(row[count_col])
        if firms is not None and firms < THIN_COMPARABLE_SET:
            log.warning("Industry %r has only %d firms; the sector beta is "
                        "imprecise and the match should be reviewed.",
                        name, int(firms))

    col = _find_column(row, [["unlevered", "correct", "cash"], ["unlevered beta corrected"]])
    log.info("Industry beta: %r -> %r (%s)", industry_guess, name, basis)
    return (_as_float(row[col]) if col else None), name


def industry_firm_count(industry_guess: str) -> Optional[int]:
    """
    Number of constituent firms behind the matched industry average.

    Exposed so that callers can record it: a thin comparable set is a caveat
    on the resulting valuation, not a detail of the lookup.
    """
    try:
        df = load_damodaran_dataset("betas")
    except Exception:
        return None
    row = find_industry_row(df, industry_guess)
    if row is None:
        return None
    count_col = _firm_count_column(df)
    if count_col is None:
        return None
    v = _as_float(row[count_col])
    return int(v) if v is not None else None


def industry_sales_to_capital(industry_guess: str) -> tuple[Optional[float], Optional[str]]:
    """
    Damodaran industry sales-to-capital ratio for the best-matching industry.

    The column is located by keyword because its exact label varies between
    dataset vintages. Returns (None, name) when the dataset or column cannot be
    found, in which case callers fall back to firm-level or fundamental
    estimates.
    """
    try:
        df = load_damodaran_dataset("capex")
    except Exception as exc:
        log.warning("Damodaran capex dataset unavailable: %s", exc)
        return None, None

    name, _ = match_industry(df, industry_guess)
    if name is None:
        return None, None

    ind_col = _industry_column(df)
    row = df[df[ind_col] == name].iloc[0]

    col = _find_column(row, [
        ["sales", "capital"],
        ["sales", "invested"],
        ["revenue", "capital"],
        ["sales/capital"],
    ])

    if col is None:
        log.warning("Industry S2C: no sales-to-capital column found in capex dataset "
                    "(columns: %s)", list(row.index)[:12])
        return None, name

    val = _as_float(row[col])
    log.info("Industry S2C column: %r  industry=%s  value=%s", col, name, val)
    return val, name