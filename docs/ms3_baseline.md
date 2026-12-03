# MS3: the baseline problem

Numbers from `notebooks/training.ipynb` on the feature snapshot of 29.11.2026. MAE in MW, every
model scored on the same rows.

## The original baseline is beaten

MS2 set the bar as persistence: the same quarter-hour 7 days earlier (lag 672, 94.26 MW) or
2 days earlier (lag 192, 96.09 MW). The target was 80.1 MW, 15 % below the better one.

| | Folds (Sep 2025 to Jun 2026) | Validation (Apr to Jun 2026) | Test (01.07. to 29.11.2026) |
|---|---|---|---|
| lag 192 | | 101.60 | 91.69 |
| lag 672 | 115.23 | 104.99 | 90.39 |
| zero forecast | 89.56 | 76.66 | 64.97 |
| linear regression | 83.23 | 77.9 | |
| LightGBM | 81.25 | 78.6 | 65.46 |

LightGBM beats persistence by about 25 MW on the test period and stays far below 80.1 MW.

**Linear regression** sits between persistence and LightGBM. Over the five folds it is 32 MW
better than lag 672 and 2 MW behind LightGBM (skill on the mean MAE 7.1 % against 9.3 %). With a
9-month window it gains another 0.8 MW, while LightGBM does not react. In April to June both
learned models lose to the zero forecast (77.9 and 78.6 against 76.7 MW). Most of the gain over
persistence needs no tree model: linear regression gets 32 of LightGBM's 34 MW, and the zero
forecast alone gets 26 MW.

## But a forecast of 0 MW meets the target too

The zero forecast scores 64.97 MW on the test period, also far below 80.1 MW. Against it
LightGBM gains only in some seasons: 8.0 % skill as the mean of the fold skills (11.6 % Sep/Oct,
24.0 % Nov/Dec, 0 to 3 % from January to June) and −0.8 % on the test period (+0.2 to +2.4 %
from July to October, −9.6 % in November).

Why the margin is so small:

- **Persistence pays twice for a swing at the wrong time.** It copies a past day's peaks; if a
  peak does not repeat, MAE counts the missed peak and the copied one. The zero forecast never
  makes this error. Beating persistence mostly means not copying swings, and 0 MW already does
  that.
- **MAE rewards the median.** The imbalance centres near 0 MW. Without information about D+1, the
  forecast with the lowest MAE is close to 0, and the `l1` model draws flat forecasts that follow
  the daily level and leave out the swings.
- **The past says little about D+1.** The last known value is 22:45 on D, so the targets lie
  1 to 25 hours ahead. In the 2025 data the strongest feature, lag 96, correlates with the target
  at 0.36, lag 192 at 0.22. The imbalance comes from forecast errors of load, solar, wind and cross-border flows,
  and these depend on the weather of D+1, which no feature describes.
- **Skill comes only with a lasting level.** In autumn 2025 the imbalance held a level over whole
  days, and the model carried it into D+1 (12 to 24 % skill). The test period is calm (zero
  forecast 65 MW against 89.6 MW over the folds), and in November the level shifted: measured
  mean −0.4 MW, forecast mean −18 MW.
- **Tuning does not change this.** The Bayesian search gained 0.24 MW (0.3 %). Daily refits with
  recency weights shrink the November gap to zero from 4.9 to 0.9 MW, but do not close it.

Weather forecasts for D+1 would be the missing information. They are out of scope for this
project (new source, ingestion and features).

## The compromise: the skill rule

The MS2 target is met, but a forecast of 0 MW meets it as well, so meeting it proves nothing. The
champion rule therefore adds a second condition:

1. The first weekly run becomes champion without conditions, so the nightly run always has a
   model to serve. This is the compromise: the current champion would not pass the skill
   condition on the test period (−0.8 %).
2. Every later model replaces it only if its MAE beats the champion's on the same rows **and** its
   skill against the zero forecast is at least 1 %.

Without the second condition, a new champion could be better than the old one and still be worse
than forecasting nothing. The 1 % is a value to observe in MS3: in the monthly replay
(`notebooks/training_shifting_window.ipynb`) it held back August (0.9 %) and November (−7.5 %).
MS4 fixes the threshold and decides what the pipeline serves while the champion is behind the
zero forecast.
