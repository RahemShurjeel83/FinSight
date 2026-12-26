# FinSight

**Does financial news move stock prices, or follow them?**

**Live app:** <https://finsight-ddr8bqnmt8tsaohyfeexad.streamlit.app/>

**Power BI dashboard:** the same results, with filters by industry and company, in [powerbi/](powerbi)

![Power BI dashboard: moves around good and bad news, headlines per year and a company table](powerbi/dashboard.png)

In this study, news followed price moves slightly more than it came before them.
The effect is very small, a second scoring method did not confirm it, and we
cannot tell which came first within a single day.

## What prices did around strong news

![Average daily returns minus SPY, from 5 days before to 5 days after strong good and bad news](results/event_study.png)

*Blue dots: all 30 companies, with a line for the 95% range. White diamonds:
without GME. Grey band: what random dates usually give.*

Most of the move is on the news day itself. Prices had often risen before good
news. **After strong bad news, falls continued:** 0.49% more over the next five
days, or 0.42% without GameStop (GME). Random dates rarely showed falls that
large, though without GME it was close.

## The two main tests

| Test | All 30 companies | Without GME | Result |
|---|---|---|---|
| **News first:** today's news, next day's return | 0.006 (-0.008 to 0.019) | 0.009 (-0.005 to 0.022) | No clear link |
| **Price first:** yesterday's return, today's news | 0.046 (0.033 to 0.058) | 0.045 (0.032 to 0.058) | Small link |
| Difference | 0.040 (0.023 to 0.057) | 0.037 (0.020 to 0.054) | Price first is stronger |

0 means no link and 1 a perfect match. Brackets show the range that fits the
data; if it includes 0, chance could explain the result.

## The extra checks

The plan promised to report all of these, whatever they showed. They never change
the main answer.

| Check | News first, all 30 | News first, without GME | Price first, all 30 | Price first, without GME |
|---|---|---|---|---|
| VADER instead of FinBERT | -0.001 (-0.013 to 0.012) | 0.002 (-0.010 to 0.014) | 0.010 (-0.003 to 0.021) | 0.010 (-0.003 to 0.022) |
| Close-to-close returns | 0.019 (0.007 to 0.032) | 0.021 (0.008 to 0.033) | 0.060 (0.047 to 0.072) | 0.058 (0.045 to 0.072) |
| No headlines about price moves | 0.005 (-0.009 to 0.018) | 0.008 (-0.006 to 0.022) | 0.039 (0.026 to 0.051) | 0.039 (0.026 to 0.052) |
| 2014 to 2018 only | 0.010 (-0.008 to 0.030) | 0.012 (-0.007 to 0.033) | 0.054 (0.035 to 0.072) | 0.055 (0.035 to 0.074) |
| 2019 to 2023 only | -0.003 (-0.023 to 0.016) | 0.000 (-0.020 to 0.019) | 0.042 (0.026 to 0.060) | 0.040 (0.023 to 0.059) |

**One check does show a news-first link.** The main tests use the move from open to
close. Close-to-close returns also include the overnight move, and with them both
news-first ranges leave out 0. Both links are still below 0.03, the size the plan
calls "too small to matter". Headlines published after the market closed could
explain it: the price would react overnight, which counts as the next day's return.
That is possible, not proven, because the headlines have no reliable times.

## Read this with care

- **The effect is small.** Take any two days with news for one company. The one that
  followed the better return also has the better news about 51 to 52 times in 100, on
  average. Pure chance would be 50.
- **Strong bad news partly disagrees.** Prices kept falling, compared with the market, after
  strong bad news. That is news coming before a price move, not after it.
- **VADER does not confirm it.** With VADER, the price-first link is 0.010 and
  could be chance. The main scorer was FinBERT, which matched 150 hand labels
  better (0.592 against 0.479, where 1 is perfect), but still disagreed with
  about 4 in 10. Its lead of 0.113 has a range of -0.009 to 0.234. That includes
  0, so on 150 headlines the lead could also be chance.
- **Order within a day is unknown.** The headlines have dates but no reliable
  times.
- **Coming first is not causing.** One event can move both the price and the news.
- **These are large, much-covered US companies.** Other stocks may differ.

## How it was done

- **Data:** 64,249 headlines about 30 companies in 10 industries, 2014 to 2023.
  Companies were chosen by headline coverage, never by returns.
- **Tone:** each headline scores from -1 (bad) to +1 (good), averaged per company
  and day. Days with no headlines are left out, not counted as neutral.
- **Returns:** the stock's move minus the market's (SPY). If a stock gains 3% and
  SPY gains 1%, the result is +2%.
- **Plan first:** the tests and decision rules were written in
  [TEST_PLAN.md](TEST_PLAN.md) before any returns were calculated.

## See the report

```bash
git clone https://github.com/RahemShurjeel83/FinSight.git
cd FinSight
python -m venv venv
venv\Scripts\activate          # Mac / Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` holds only the four packages the page needs, at the exact versions
I tested with Python 3.13. The page reads the saved summaries in [results/](results)
and downloads no data. It has two screens:

- **Company explorer:** pick one of the 30 companies to see, in plain words,
  whether its news reacts to the price or predicts it, how the stock moved around
  its strongest news, its news by year, and how it compares. One company has
  little data, so these results are noisy and exploratory, and do not change the
  main answer.
- **Full study:** the overall findings, how VADER and FinBERT did against 150
  hand labels, and the method with a made-up example.

![The company explorer](results/report_page.png)

## Repeat the study

This needs the packages above **and** the larger set in
[study/requirements.txt](study/requirements.txt), which adds the statistics,
download and FinBERT packages. You don't need them just to see the report.

```bash
pip install -r study/requirements.txt
python study/get_prices.py
python study/get_headlines.py
python study/score_headlines.py    # FinBERT: about 15 minutes or more
python study/main_tests.py
python study/event_study.py
python study/extra_checks.py
python study/explore_summary.py
python study/company_summary.py
python chart.py
python -m pytest study
```

`make_labels.py` and `compare_models.py` compare VADER and FinBERT with my 150 hand
labels, which are in [results/my_labels.csv](results/my_labels.csv). That file holds
only a number and a label for each headline. The headlines themselves are left out
because of their licence. `make_labels.py` draws the same 150 headlines again,
numbered to match. To use your own labels, replace that file.

`choose_companies.py` shows how the 30 companies were chosen. It starts from the 500
companies in the S&P 500 in December 2013, counts their headlines, and takes the
three with the most coverage in each industry. You don't need to run it, because
[companies.py](study/companies.py) already holds the result. It is a tidied version
of the original one-off scripts, and it picks the same 30.

## Data and licences

- **FNSPID**, by Zihan Dong, Xinyu Fan and Zhiyuan Peng (2024):
  [paper](https://arxiv.org/abs/2402.06698),
  [data](https://huggingface.co/datasets/Zihan1004/FNSPID). Licensed CC BY-NC 4.0:
  **non-commercial use only**. Headlines were read from
  [this copy](https://huggingface.co/datasets/sabareesh88/FNSPID_nasdaq).
- **No headlines or prices are included here**, only summary results and my 150 labels.
  Scripts save raw data in `data/`, which git ignores.
- **[FinBERT](https://huggingface.co/ProsusAI/finbert)** is licensed CC BY-NC-SA
  4.0, also non-commercial.
- **[Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)**,
  listed as MIT, was used only to compare the scorers.
- The code is under the [MIT License](LICENSE). That licence does not cover the
  data.

This is not investment advice.
