# FinSight in Power BI

![The dashboard](dashboard.png)

An interactive version of the results: filter by industry or company and every chart follows.

**Open it:** install Power BI Desktop (Windows, free), open `FinSight.pbip`, then click **Refresh**.
The data is stored inside the project, so nothing else is needed.

**The model** is a star schema. Two small lookup tables (companies, good or bad news) filter three
number tables (headlines per year, moves around strong news, moves per day). The numbers come from
the summary files in [../results](../results), so no headlines or prices are included.

**The measures** weight each company by its number of strong news days, so the totals match the
study: 64,249 headlines, 1,767 strong news days, and a further -0.49% in the five days after
strong bad news.

Data: FNSPID, CC BY-NC 4.0, non-commercial use only.
