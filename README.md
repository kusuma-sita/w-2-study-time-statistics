# Week 2 Mini-Lab: Study-Time Statistics

## Purpose
I wanted to get comfortable with basic summary statistics (mean, median, variance,
correlation) and a tiny gradient-descent loop before using any ML library. Everything
is done with plain NumPy so each step can be checked by hand.

## Data provenance
Self-created fictional sample of 8 paired values (study hours and quiz marks). It is
a teaching sample only, not real student data.

- study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
- quiz_marks  = [42, 48, 55, 62, 68, 74, 81, 88]

## Limitations (read this first)
- Only 8 invented points, so none of the numbers say anything about real students.
- A high correlation here does **not** show that studying more *causes* higher marks.
- The outlier test shows how fragile the mean, variance and correlation are: moving one
  value from 5.0 to 25.0 changed the correlation from 0.995 to 0.682.
- Correlation is undefined when one list is constant (standard deviation 0), so the
  code returns `nan` instead of dividing by zero.

## Variance convention
Both are reported. **Population** variance divides by n (`ddof=0`); **sample** variance
divides by n-1 (`ddof=1`). Covariance and correlation use the sample (n-1) convention.
The gradient-descent data is standardised with the population standard deviation.

## Setup and run
Needs Python 3.9+ (I used 3.13).

```
pip install -r requirements.txt
python study_stats.py
```

Run it from inside this folder. A successful run prints the results and ends with
10 test lines, all saying PASS.

## Files
| File | What it is |
|---|---|
| `study_stats.py` | Source code (the only script) |
| `requirements.txt` | numpy, matplotlib |
| `outputs/results.txt` | Everything the script printed (generated) |
| `outputs/loss_vs_iteration.png` | Loss vs iteration plot (generated) |
| `outputs/test_report.md` | Test table with case id, expected, actual, result (generated) |

## Plan
- Input: two lists of 8 numbers (above).
- Order: summary stats -> dot product / covariance / correlation -> outlier version ->
  constant vector -> gradient descent at 3 learning rates -> tests -> plot.
- Dependencies actually needed: NumPy for the maths, matplotlib only for the plot.
  scikit-learn is not used.

## Calculation steps (by hand)
- **Mean of hours:** 22.5 / 8 = 2.8125
- **Sample variance of hours:** squared distances from 2.8125 add up to 12.46875,
  and 12.46875 / 7 = 1.78125. Population variance: 12.46875 / 8 = 1.5586.
- **Dot product:** 1.0*42 + 1.5*48 + 2.0*55 + 2.5*62 + 3.0*68 + 3.5*74 + 4.0*81 + 5.0*88 = 1606
- **Correlation:** covariance / (std of hours * std of marks) = 21.3036 / (1.3346 * 16.0424) = 0.995
- **First gradient step:** with standardised data and w = b = 0, the gradient for w is
  -2 * mean(x*y) = -2 * correlation. So with lr = 0.1, w after one step = 0.1 * 2 * 0.995 = 0.199,
  which matches the code (T3).

## Gradient descent setup
Fit `marks ~ w*hours + b` by minimising mean squared error, starting at w = 0, b = 0,
for 30 steps. I standardised both columns first so that the learning rates are easy to
compare. Rates tried: 0.01, 0.1 and 1.1 (the third one was picked on purpose to see a failure).

## Actual results (from my run)
| Case | Mean | Median | Sample var | Pop. var |
|---|---|---|---|---|
| Hours (normal) | 2.8125 | 2.75 | 1.7812 | 1.5586 |
| Hours with 5.0 -> 25.0 | 5.3125 | 2.75 | 64.2812 | 56.2461 |

Marks: mean 64.75, median 65.0, sample var 257.36. Correlation of hours and marks: 0.9950.

| Learning rate | Start loss | Loss after 30 steps | Behaviour |
|---|---|---|---|
| 0.01 | 1.0 | 0.3046 | falls every step but slowly, not finished |
| 0.1 | 1.0 | 0.00998 | falls quickly and levels off |
| 1.1 | 1.0 | about 55,785 | grows every step (diverges) |

## Observations
1. **Outlier:** the median stayed at 2.75 but the mean almost doubled (2.81 to 5.31) and the
   sample variance went up about 36 times. The correlation dropped from 0.995 to 0.682
   because one extreme point dominates the calculation. The median is the more robust summary.
2. **Learning rate:** 0.01 is safe but too slow to finish in 30 steps. 0.1 reaches the best
   fit. 1.1 overshoots the minimum more each step, so the loss explodes. The floor of about
   0.00998 for lr 0.1 equals 1 - correlation^2, which makes sense for a straight-line fit.
3. **Mistakes in my own tests:** on my first run, test T5 failed. I had assumed the mean
   would more than double after the outlier, but it only rose by about 1.9 times. The calculation
   was fine, so I corrected the threshold to "at least 1.5 times". I also fixed a typo in the
   expected median text for T4 (2.75, not 3.25). The thresholds in T5 are my own choice
   and are not a standard rule.

## Test report
See `outputs/test_report.md`, which the script writes from the real numbers each run.
Results are computed by the code, not typed in.
