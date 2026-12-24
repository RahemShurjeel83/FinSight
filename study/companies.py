"""The 30 companies: name, FNSPID tickers, and how a headline names them.

They were chosen by headline coverage, not returns. See TEST_PLAN.md, section 1.
"""
# ticker: (name, tickers used in FNSPID, words to find in the headline)
COMPANIES = {
    "ABBV": ("AbbVie", ["ABBV"], r"\bAbbVie"),
    "CCI": ("Crown Castle", ["CCI"], r"\bCrown"),
    "CLF": ("Cleveland-Cliffs (Cliffs Natural)", ["CLF"], r"\bCliffs"),
    "CMCSA": ("Comcast", ["CMCSA"], r"\bComcast"),
    "CMG": ("Chipotle", ["CMG"], r"\bChipotle"),
    "COST": ("Costco", ["COST"], r"\bCostco"),
    "CRM": ("Salesforce", ["CRM"], r"\bSalesforce"),
    "CSX": ("CSX (railway)", ["CSX"], r"\bCSX"),
    "CTL": ("CenturyLink", ["CTL", "LUMN"], r"\bCenturyLink|Lumen"),
    "CVX": ("Chevron", ["CVX"], r"\bChevron"),
    "D": ("Dominion Energy", ["D"], r"\bDominion"),
    "DUK": ("Duke Energy", ["DUK"], r"\bDuke"),
    "EOG": ("EOG Resources (oil)", ["EOG"], r"\bEOG"),
    "FDX": ("FedEx", ["FDX"], r"\bFedEx"),
    "GE": ("General Electric", ["GE"], r"\bGeneral Electric|\bGE\b"),
    "GILD": ("Gilead Sciences", ["GILD"], r"\bGilead"),
    "GME": ("GameStop", ["GME"], r"\bGameStop"),
    "GS": ("Goldman Sachs", ["GS"], r"\bGoldman"),
    "INTC": ("Intel", ["INTC"], r"\bIntel"),
    "KO": ("Coca-Cola", ["KO"], r"\bCoca|\bCoke\b"),
    "MOS": ("Mosaic (fertiliser)", ["MOS"], r"\bMosaic"),
    "MRK": ("Merck", ["MRK"], r"Merck"),
    "MS": ("Morgan Stanley", ["MS"], r"\bMorgan Stanley"),
    "MU": ("Micron", ["MU"], r"\bMicron"),
    "NEE": ("NextEra Energy", ["NEE"], r"\bNextEra"),
    "NEM": ("Newmont (gold)", ["NEM"], r"\bNewmont"),
    "OXY": ("Occidental Petroleum", ["OXY"], r"\bOccidental"),
    "T": ("AT&T", ["T"], r"\bAT&T"),
    "WAG": ("Walgreens", ["WAG", "WBA"], r"\bWalgreen"),
    "WFC": ("Wells Fargo", ["WFC"], r"\bWells"),
}

INDUSTRIES = {
    "Consumer discretionary": ["CMCSA", "CMG", "GME"],
    "Consumer staples": ["COST", "KO", "WAG"],
    "Energy": ["CVX", "EOG", "OXY"],
    "Financials": ["GS", "MS", "WFC"],
    "Health care": ["ABBV", "GILD", "MRK"],
    "Industrials": ["CSX", "FDX", "GE"],
    "Information technology": ["CRM", "INTC", "MU"],
    "Materials": ["CLF", "MOS", "NEM"],
    "Telecoms": ["CCI", "CTL", "T"],
    "Utilities": ["D", "DUK", "NEE"],
}
