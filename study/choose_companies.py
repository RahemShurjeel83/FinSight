"""Choose the 30 companies by headline coverage. Reads price dates, never prices.

You don't need this to repeat the study: companies.py already holds the result.
It downloads about 175 MB and took about 2 minutes. The headlines stay in data/.
If it stops, run it again and it carries on from the last finished file.

The rule:
1. Start from every company in the S&P 500 on 29 December 2013.
2. Count a headline if FNSPID tags it to the company and the title names it.
   The same title on the same day counts once.
3. Count only days that have both a headline and a price. (This was tightened after
   the first count, before any returns were seen. See TEST_PLAN.md, section 1.)
4. A company needs 250 such days, 3 years with 40 or more of them, no year with
   more than half of them, and at least 750 days (about 3 years) of prices.
5. Take the 3 companies with the most days in each industry. Ties: A to Z.

Example: a company with headlines on 900 days, but prices for only 500 of those
days, counts as 500.
"""
import html
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from companies import COMPANIES
from get_headlines import COLUMNS, COPY
from get_prices import ARCHIVE

SAVED = Path(__file__).parents[1] / "data" / "all_headlines"
# Wikipedia, "List of S&P 500 companies", as it stood on 29 December 2013.
LIST = "https://en.wikipedia.org/w/index.php?oldid=588150360&action=raw"
START, END = "2014-01-01", "2023-12-19"

# Later tickers of the same company, because FNSPID may use either. Oldest first.
LATER = {
    "ABC": ["COR"], "ACE": ["CB"], "ADS": ["BFH"], "BBT": ["TFC"], "BHI": ["BKR"],
    "CBG": ["CBRE"], "CBS": ["VIAC", "PARA"], "COG": ["CTRA"], "COH": ["TPR"], "CTL": ["LUMN"],
    "DISCA": ["DISCK", "WBD"], "ESV": ["VAL"], "FB": ["META"], "FISV": ["FI"], "GOOG": ["GOOGL"],
    "HCN": ["WELL"], "HCP": ["PEAK", "DOC"], "HRS": ["LHX"], "IR": ["TT"], "JEC": ["J"],
    "KORS": ["CPRI"], "KRFT": ["KHC"], "LB": ["BBWI"], "LTD": ["LB", "BBWI"], "LUK": ["JEF"],
    "MHFI": ["SPGI"], "NU": ["ES"], "PCLN": ["BKNG"], "PKI": ["RVTY"], "PX": ["LIN"],
    "SYMC": ["NLOK", "GEN"], "TMK": ["GL"], "UTX": ["RTX"], "VIAB": ["VIAC", "PARA"],
    "WAG": ["WBA"], "WLP": ["ANTM", "ELV"], "ZMH": ["ZBH"],
}
# Other names a headline may use for the company.
ALSO = {
    "AIG": r"\bAIG\b", "AXP": r"\bAm[Ee]x\b", "BAC": r"BofA", "BBT": r"Truist|BB&T", "CTL": r"Lumen",
    "DD": r"Du ?[Pp]ont", "DIS": r"Disney", "F": r"\bFord\b", "FB": r"\bMeta\b|Facebook",
    "GE": r"\bGE\b", "GM": r"\bGM\b", "GOOG": r"Alphabet|Google", "HPQ": r"\bHP\b", "IBM": r"\bIBM\b",
    "JNJ": r"J&J", "JPM": r"J\.?P\.? ?Morgan", "KO": r"\bCoke\b", "KRFT": r"Kraft", "LOW": r"Lowe[’']?s",
    "MCD": r"McDonald", "MHFI": r"S&P Global", "MMM": r"\b3M\b", "MRK": r"Merck", "PCLN": r"Booking",
    "PG": r"P&G", "UPS": r"\bUPS\b", "UTX": r"Raytheon|\bUTC\b", "WLP": r"Anthem|Elevance",
    "WMT": r"Wal-?[Mm]art",
}
# First words too common to stand alone: "General Mills", not just "General".
COMMON = set(
    "Advanced Air American Applied Archer Automatic Bank Best Boston Capital Cardinal Charles Computer "
    "Consolidated Discover Discovery Dollar Electronic FMC Family First General Global Health Home Host "
    "International Johnson Life Marathon Morgan National New Noble Northeast Northern People's Pepco Philip "
    "Principal Progressive Public Quest Range Red Regions Rockwell Southern Texas The Time Total Under Union "
    "United Vulcan Western Whole Williams".split())
ENDINGS = (r"(?:,? (?:Inc|Corp|Corporation|Co|Cos|Company|Companies|plc|PLC|Ltd|Limited|Group|Holdings?|"
           r"Incorporated|Int'l|N\.V|Enterprises|L\.P)\b\.?|\(.*?\)|,? & Co\.?|\.com)+\s*$")


def company_list():
    """Read ticker, name and industry from the table in the old Wikipedia page."""
    request = urllib.request.Request(LIST, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    text = urllib.request.urlopen(request, timeout=60).read().decode("utf-8")
    table = text[text.find("{|"):]
    rows = []
    for row in table[:table.find("\n|}")].split("\n|-")[2:]:
        cells = [c.strip(" |\n\t") for c in row.split("||")]
        if len(cells) < 5:
            continue
        ticker = re.search(r"\{\{[^|}]+\|\s*([^}|]+)", cells[0]) or re.search(r"\b([A-Z.\-]+)\]?$", cells[0])
        name = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", cells[1])
        name = html.unescape(re.sub(r"<.*|\{\{.*", "", name).strip())
        rows.append((ticker[1].strip(), name, re.sub(r"[\[\]]", "", cells[3])))
    return pd.DataFrame(rows, columns=["ticker", "name", "industry"])


def words_for(ticker, name):
    """The words that name the company: usually the first word of its name."""
    name = re.sub(ENDINGS, "", re.sub(r"^The ", "", name)).strip(" ,&.")
    first = name.split()[0].strip(",")
    too_vague = first in COMMON or (len(first) < 3 and first != "3M")
    words = r"\b" + re.escape(name if too_vague else first)
    return words + ("|" + ALSO[ticker] if ticker in ALSO else "")


def fnspid_tickers(companies):
    """For each company, the FNSPID tickers that belong to it and to no other."""
    listed, taken = set(companies), {}
    for ticker in companies:
        for t in [ticker, ticker.replace(".", "-"), *LATER.get(ticker, [])]:
            if t == ticker or t not in listed:
                taken.setdefault(t, ticker)
    return taken


def save_headlines(path, wanted):
    """Save dates, titles and tickers from one FNSPID file, for the wanted tickers."""
    target = SAVED / Path(path).name
    if target.exists():
        return
    with HfFileSystem().open(path, cache_type="none") as f:
        file = pq.ParquetFile(f, pre_buffer=True)  # one small request per block
        column = file.schema_arrow.names.index("Stock_symbol")
        blocks = []
        for i in range(file.metadata.num_row_groups):
            span = file.metadata.row_group(i).column(column).statistics
            if span.has_min_max and any(span.min <= t <= span.max for t in wanted):
                blocks.append(i)
        table = file.read_row_groups(blocks, columns=COLUMNS).to_pandas()
    part = target.with_suffix(".part")
    table[table["Stock_symbol"].isin(wanted)].to_parquet(part, index=False)
    part.replace(target)  # so a half-written file is never mistaken for a full one


def named_headlines(companies, tickers, trading_days):
    """Headlines that name their company, each moved to its trading day."""
    news = pd.concat(pd.read_parquet(f) for f in sorted(SAVED.glob("*.parquet")))
    news = news.dropna(subset=["Article_title"])
    news["ticker"] = news["Stock_symbol"].map(tickers)
    news["date"] = pd.to_datetime(news["Date"].astype(str).str[:10])
    news["title"] = news["Article_title"].str.strip()
    news = news[news["date"].between(START, trading_days[-1])]
    news = news[~news.assign(key=news["title"].str.lower()).duplicated(["ticker", "date", "key"])]
    news["trading_day"] = trading_days[trading_days.searchsorted(news["date"])]
    keep = {}
    for ticker, group in news.groupby("ticker"):
        own = "|".join(re.escape(t) for t, company in tickers.items() if company == ticker)
        words = words_for(ticker, companies.loc[ticker, "name"]) + rf"|\((?:[A-Z]+: ?)?(?:{own})\)"
        titles = group["title"].str.replace(r"[Pp]rice [Tt]arget", "", regex=True)
        keep[ticker] = group.loc[titles.str.contains(words, regex=True), "trading_day"]
    return keep


def enough(days):
    """The coverage rule, for a list of days that each count once."""
    by_year = days.year.value_counts()
    return len(days) >= 250 and (by_year >= 40).sum() >= 3 and by_year.max() <= len(days) / 2


def main():
    SAVED.mkdir(parents=True, exist_ok=True)
    companies = company_list().set_index("ticker")
    tickers = fnspid_tickers(companies.index)
    paths = sorted(HfFileSystem().glob(COPY))
    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(lambda p: save_headlines(p, set(tickers)), paths), 1):
            print(f"\r{i} of {len(paths)} headline files ready", end="", flush=True)
    print()

    with HfFileSystem().open(ARCHIVE, block_size=2**20) as f, zipfile.ZipFile(f) as archive:
        files = {Path(n).stem.upper(): n for n in archive.namelist()
                 if n.endswith(".csv") and "__MACOSX" not in n}

        def price_dates(ticker):
            for t in [*LATER.get(ticker, [])[::-1], ticker, ticker.replace(".", "-")]:
                if t in files:
                    with archive.open(files[t]) as file:
                        dates = pd.read_csv(file, usecols=["date"], parse_dates=["date"])["date"]
                    return pd.DatetimeIndex(sorted(dates[dates.between("2014-01-02", END)]))
            return pd.DatetimeIndex([])

        trading_days = price_dates("SPY")
        days = named_headlines(companies, tickers, trading_days)
        chosen = []
        for industry, group in companies.groupby("industry"):
            best = []  # (minus the number of days, ticker), so sorting puts the most days first
            order = sorted((-days[t].nunique(), t) for t in group.index if t in days)
            for most, ticker in order:
                # Priced days can't exceed headline days, so nobody further down can win.
                if len(best) >= 3 and most > best[2][0]:
                    break
                priced = price_dates(ticker).intersection(trading_days)
                counted = pd.DatetimeIndex(days[ticker].unique()).intersection(priced)
                if len(priced) >= 750 and enough(counted):
                    best = sorted([*best, (-len(counted), ticker)])
            chosen += [t for _, t in best[:3]]
            print(f"{industry}: " + ", ".join(f"{t} {-n} days" for n, t in best[:3]))

    same = set(chosen) == set(COMPANIES)
    print(f"{len(chosen)} companies chosen. Same as companies.py: {same}")
    if not same:
        print("Only here:", sorted(set(chosen) - set(COMPANIES)))
        print("Only in companies.py:", sorted(set(COMPANIES) - set(chosen)))


if __name__ == "__main__":
    main()
