# Test plan

**Sections 1 to 7 were written before any returns were calculated or headlines scored. Section 8 lists what was added later.**

Question: does financial news move stock prices, or follow them?

This plan is written before seeing any results, so the tests cannot be adjusted
to fit them.

All worked examples use made-up numbers.

## 1. Data

- **Source:** FNSPID (Dong, Fan and Peng, 2024), licensed CC BY-NC 4.0:
  non-commercial use only. Raw headlines and prices are never committed.
- **Size:** 64,249 headlines, 30 companies, 10 industries, 2 January 2014 to
  19 December 2023.
- **Companies:** the three per industry with the most priced headline days, from
  the S&P 500 as it stood in December 2013.

| Industry | Companies |
|---|---|
| Consumer discretionary | CMG, CMCSA, GME |
| Consumer staples | KO, COST, WBA |
| Energy | EOG, OXY, CVX |
| Financials | WFC, GS, MS |
| Health care | GILD, MRK, ABBV |
| Industrials | GE, FDX, CSX |
| Information technology | MU, INTC, CRM |
| Materials | CLF, NEM, MOS |
| Telecoms | T, CCI, CTL |
| Utilities | DUK, NEE, D |

**Company swap.** GME, CVX and MOS replaced SBUX, SLB and DOW, which had too few
headline days with a price. This was done before any returns were seen.

**GME.** It was the 2021 meme stock and could distort the averages. Every main
result is therefore shown twice, side by side: all 30 companies, and the 29
without GME. A finding counts only if it holds both ways.

**Dates only.** Headlines have a date but no reliable time, so nothing here can
say what happened first within one day. Weekend and holiday headlines move to
the next trading day.

## 2. Measures

**Tone of a day.** Each headline gets a score from -1 (bad news) to +1 (good
news). A company's tone for the day is the average of its headlines.
*Example: scores of 0.8 and 0.2 give a tone of 0.5.*

**Days with no headlines.** They have no tone and are never scored as 0, because silence is not neutral news: the two main tests use only days with at least one headline (the return beside it may fall on a day without any), and in the event study such days cannot be strong news days, but their returns still count inside the 5-days-before-and-after window and they can be drawn as random dates.

**Return minus SPY.** The stock's percentage move minus the move of SPY, a fund
that tracks the S&P 500. This removes what the whole market did.
*Example: the stock rises 3% and SPY rises 1%, so the result is +2%.*

**Price faults.** FNSPID's price files are badly joined at 2 January 2015 and
6 July 2020. Any return that crosses those joins is dropped. Other daily moves
above 40% are checked against stock-split records, without looking at the news,
and each decision is listed in the report.

## 3. Choosing between VADER and FinBERT

This happens first, before any returns are calculated.

- **Test A:** the validation part of
  `zeroshot/twitter-financial-news-sentiment` (listed as MIT).
- **Test B:** 150 headlines from this study, 5 per company, picked at random.
  I label each one good, bad or neutral for the named company, without seeing the
  model scores.

VADER counts as good above +0.05 and bad below -0.05. FinBERT uses its most
likely label.

**Measure: macro-F1.** It scores how well a model finds each label, then averages
the three, so a model cannot win by always answering "neutral". 1 is perfect.
*Example: 0.8 for good, 0.6 for bad and 0.7 for neutral average to 0.7.*

**Rule:** the model with the higher macro-F1 on Test B becomes the main scorer,
because those are the headlines being studied. Test A is reported next to it.
The other model's results are also shown, but do not decide the answer.

## 4. The two main tests

Both use the stock's move from the open to the close, minus SPY's.

| Test | Compares | If true, we expect |
|---|---|---|
| **News first** | Tone on day D with the return on the **next** trading day | Good news before gains |
| **Price first** | The return on the trading day **before** with tone on day D | Gains before good news |

**Statistic: rank correlation.** For each company, sort the days by tone and by
return and check whether the two orders agree. +1 is perfect agreement, 0 is no
link, -1 is opposite. Ranks stop one wild day from deciding the answer. The
result is the plain average over the companies.
*Example: if a company's best-news days are usually its best-return days, the
number is above 0.*

**Confidence interval.** The range of values that fit the data. We rebuild the
data 2,000 times from randomly drawn whole months and see how much the answer
moves. All companies keep the same months, because they often move together.
*Example: 0.04 with a range of 0.01 to 0.07 points to a real link. A range of
-0.02 to 0.10 includes 0, so chance could explain it.*

With two main tests there are two chances of a false alarm, so each uses a
stricter 97.5% range instead of 95%.

**Which is stronger?** The price-first number minus the news-first number, with
a 95% range from the same 2,000 rebuilds.

### How the answer is decided

A link counts if its range excludes 0, with and without GME. Below 0.03 in
size it is called "too small to matter", even if its range excludes 0.

| News first | Price first | We report |
|---|---|---|
| Yes | No | News tends to come before price moves |
| No | Yes | News tends to follow price moves |
| Yes | Yes | Both; one is called stronger only if the difference excludes 0 |
| No | No | No clear link at the daily level |

A link below 0 is reported as a reversal, not as support. If the results with
and without GME disagree, the report says the answer depends on GME.

## 5. Event study

This shows what prices did around strong news days. It supports the main tests
but cannot overturn them. If it disagrees, the report says so.

- **Strong news day:** a day with at least 2 headlines whose tone is in the
  company's top 10% (good) or bottom 10% (bad) of such days. Ties go to the day
  with more headlines, then the earlier date.
- **No overlap:** going in date order, a day is skipped if it falls within 10
  trading days of one already used for that company.
- **Window:** close-to-close returns minus SPY for each day from 5 before to 5
  after. Events whose window crosses a price join are dropped.
- **Reported:** the average path for good and bad news, and three totals:
  before (days -5 to -1), the news day (0) and after (days +1 to +5).
- **Ranges:** 95%, using the same month method as above.
- **Random-date comparison:** 1,000 times, pick the same number of random dates
  for each company in the same years, and draw the same chart.
  *Example: if real events gain 0.9% beforehand, but random dates often gain that
  much too, the 0.9% means nothing.*

Everything is shown with and without GME.

## 6. Extra checks

These are labelled as extra and never change the main answer:

1. The other scorer.
2. Close-to-close returns, which include overnight moves.
3. Leaving out headlines that only describe a price move, such as "shares fall".
   About 6% match the word list.
4. 2014-2018 and 2019-2023 separately.

All of them are reported, whatever they show.

## 7. What this study cannot show

- **Cause.** Coming first is not the same as causing. An earlier event could move
  both the price and the news.
- **Same-day reactions.** Prices often react within minutes. "No link" here would
  not mean that news has no effect.
- **All stocks.** These are large US companies with a lot of coverage. Some
  companies had no price file and are missing.
- **Trading profits.** Costs are not included, and this is not advice.

## 8. Added later

- **Price data.** Returns that cross 2 April 2020 are dropped, like those at the other
  two joins. 5 December 2018 was a market holiday and is not a trading day. Apart from
  the joins, the moves above 40% are GME in 2020-2021 and OXY on 9 March 2020. None is
  a stock split, so all were kept.
- **Company and industry results.** Exploratory: added after the main results were known.
  They use the same method, with 95% ranges, and never change the main answer. They are
  also shown as "times in 100": of any two days with news, how often the day with more
  of one thing also has more of the other. 50 is pure chance.
- **Company explorer.** Also exploratory. It repeats the event study for each company,
  with its own random dates. Fewer than 20 events of one kind is marked too few to read.
