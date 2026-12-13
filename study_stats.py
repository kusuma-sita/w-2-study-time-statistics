"""Week 2 mini-lab: study-time statistics.

Run:  python study_stats.py
Writes everything it prints to outputs/results.txt, the loss plot to
outputs/loss_vs_iteration.png and the test table to outputs/test_report.md
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed
import matplotlib.pyplot as plt

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
log_lines = []


def say(text=""):
    print(text)
    log_lines.append(str(text))


# ---------------------------------------------------------------- data
# Self-made fictional sample (see README for provenance)
hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)


# ---------------------------------------------------------- statistics
def summary(x, name):
    s = {
        "mean": x.mean(),
        "median": np.median(x),
        "var_pop": x.var(ddof=0),      # divide by n
        "var_sample": x.var(ddof=1),   # divide by n-1
        "std_pop": x.std(ddof=0),
        "std_sample": x.std(ddof=1),
    }
    say(f"--- {name} ---")
    for k, v in s.items():
        say(f"{k:11s}= {v:.4f}")
    return s


def correlation(x, y):
    """Pearson correlation; returns nan if either vector is constant."""
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    if sx == 0 or sy == 0:
        return float("nan")
    cov = np.sum((x - x.mean()) * (y - y.mean())) / (len(x) - 1)
    return cov / (sx * sy)


say("=== 1. Summary statistics (normal case) ===")
say(f"study hours = {hours.tolist()}")
say(f"quiz marks  = {marks.tolist()}")
s_hours = summary(hours, "study hours")
s_marks = summary(marks, "quiz marks")

say("\n=== 2. Dot product, covariance, correlation ===")
dot = float(np.dot(hours, marks))
cov = float(np.sum((hours - hours.mean()) * (marks - marks.mean())) / (len(hours) - 1))
corr = correlation(hours, marks)
say(f"dot(hours, marks)         = {dot:.4f}")
say(f"sample covariance         = {cov:.4f}")
say(f"correlation               = {corr:.4f}")
say(f"np.corrcoef cross-check   = {np.corrcoef(hours, marks)[0, 1]:.4f}")

say("\n=== 3. Outlier test (last hours value 5.0 -> 25.0) ===")
hours_out = hours.copy()
hours_out[-1] = 25.0
s_out = summary(hours_out, "study hours with outlier")
corr_out = correlation(hours_out, marks)
say(f"correlation with outlier  = {corr_out:.4f}")

say("\n=== 4. Constant vector (boundary case) ===")
const = np.full(8, 5.0)
corr_const = correlation(const, marks)
say(f"std of constant vector    = {const.std(ddof=1)}")
say(f"correlation(const, marks) = {corr_const}  (nan = undefined, handled)")


# ------------------------------------------------------ gradient descent
# Fit marks ~ w*hours + b by minimising mean squared error.
# Both columns are standardised first so the learning rates are comparable.
xz = (hours - hours.mean()) / hours.std(ddof=0)
yz = (marks - marks.mean()) / marks.std(ddof=0)


def gradient_descent(lr, steps=30, w0=0.0, b0=0.0):
    w, b = w0, b0
    losses = []
    for _ in range(steps + 1):
        err = w * xz + b - yz
        losses.append(float(np.mean(err ** 2)))
        w -= lr * 2 * np.mean(err * xz)
        b -= lr * 2 * np.mean(err)
    return losses, w, b


say("\n=== 5. Gradient descent (start w=0, b=0, 30 steps) ===")
rates = [0.01, 0.1, 1.1]
all_losses = {}
for lr in rates:
    losses, w, b = gradient_descent(lr)
    all_losses[lr] = losses
    trend = "decreasing every step" if all(
        losses[i + 1] < losses[i] for i in range(len(losses) - 1)) else "NOT decreasing"
    say(f"lr={lr:<5} first loss={losses[0]:.4f}  last loss={losses[-1]:.6g}  "
        f"final w={w:.4f}, b={b:.4f}  -> {trend}")

say("\nLoss at the first 5 iterations:")
for lr in rates:
    say(f"lr={lr:<5} " + ", ".join(f"{v:.4f}" for v in all_losses[lr][:5]))

# plot (log scale because lr=1.1 blows up)
plt.figure(figsize=(7, 4.5))
for lr in rates:
    plt.plot(all_losses[lr], marker="o", markersize=3, label=f"learning rate {lr}")
plt.yscale("log")
plt.xlabel("iteration")
plt.ylabel("loss (MSE, log scale)")
plt.title("Gradient descent loss vs iteration")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/loss_vs_iteration.png", dpi=150)
plt.close()


# ------------------------------------------------------------- tests
# Each result is computed here from the actual numbers, not typed in.
def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# hand values (worked out on paper, see README)
hand_mean = (1.0 + 1.5 + 2.0 + 2.5 + 3.0 + 3.5 + 4.0 + 5.0) / 8       # 22.5/8
sq_dev = sum((v - hand_mean) ** 2 for v in hours.tolist())
hand_var_sample = sq_dev / 7
# first GD step with lr=0.1: w1 = lr * 2 * corr_pop (b stays 0 because means are 0)
corr_pop = float(np.mean(xz * yz))
hand_w1 = 0.1 * 2 * corr_pop
w_after_1 = -0.1 * 2 * np.mean((0 * xz - yz) * xz)

tests = [
    ("T1", "mean of study hours", "22.5/8 = 2.8125",
     f"{s_hours['mean']:.6f}", close(s_hours["mean"], hand_mean)),
    ("T2", "sample variance of study hours", f"sum sq. dev / 7 = {hand_var_sample:.6f}",
     f"{s_hours['var_sample']:.6f}", close(s_hours["var_sample"], hand_var_sample)),
    ("T3", "first GD step, lr=0.1", f"w1 = 0.1*2*corr = {hand_w1:.6f}",
     f"{w_after_1:.6f}", close(w_after_1, hand_w1)),
    ("T4", "outlier: median barely moves", "median unchanged (2.75)",
     f"{s_out['median']:.4f}", close(s_out["median"], s_hours["median"])),
    ("T5", "outlier: mean and variance jump", "mean at least 1.5x larger, sample var at least 10x larger",
     f"mean {s_hours['mean']:.2f}->{s_out['mean']:.2f}, var {s_hours['var_sample']:.2f}->{s_out['var_sample']:.2f}",
     s_out["mean"] > 1.5 * s_hours["mean"] and s_out["var_sample"] > 10 * s_hours["var_sample"]),
    ("T6", "constant vector correlation", "nan (std = 0), no crash",
     str(corr_const), bool(np.isnan(corr_const))),
    ("T7", "GD lr=0.01 decreases loss", "loss falls at every step",
     f"{all_losses[0.01][0]:.4f} -> {all_losses[0.01][-1]:.4f}",
     all(all_losses[0.01][i + 1] < all_losses[0.01][i] for i in range(30))),
    ("T8", "GD lr=0.1 ends lower than lr=0.01", "final loss(0.1) < final loss(0.01)",
     f"{all_losses[0.1][-1]:.3g} vs {all_losses[0.01][-1]:.3g}",
     all_losses[0.1][-1] < all_losses[0.01][-1]),
    ("T9", "GD lr=1.1 is too large", "loss grows (diverges)",
     f"{all_losses[1.1][0]:.4f} -> {all_losses[1.1][-1]:.3g}",
     all_losses[1.1][-1] > all_losses[1.1][0]),
    ("T10", "own correlation matches numpy", "equal within 1e-9",
     f"{corr:.9f} vs {np.corrcoef(hours, marks)[0, 1]:.9f}",
     close(corr, np.corrcoef(hours, marks)[0, 1])),
]

rows = ["| ID | What is tested | Expected | Actual | Result |", "|---|---|---|---|---|"]
for tid, what, exp, act, ok in tests:
    rows.append(f"| {tid} | {what} | {exp} | {act} | {'PASS' if ok else 'FAIL'} |")
report = "# Test report (generated by study_stats.py)\n\n" + "\n".join(rows) + "\n"
with open(f"{OUT}/test_report.md", "w") as f:
    f.write(report)

say("\n=== 6. Tests ===")
for tid, what, exp, act, ok in tests:
    say(f"{tid}: {'PASS' if ok else 'FAIL'}  {what}  | expected: {exp} | actual: {act}")

with open(f"{OUT}/results.txt", "w") as f:
    f.write("\n".join(log_lines) + "\n")
