# Methodology Plan

*Status: Phase 0 draft. Decisions marked **OPEN** are taken at the start of the
phase that needs them and recorded in `development_log.md`.*

This engine is educational. It is **not** a regulatory-compliant FRTB
internal-models capital calculation. Basel references are used only to
motivate methodological choices (e.g. the 97.5% Expected Shortfall level).

---

## 1. Notation and conventions

| Symbol | Meaning |
|---|---|
| $N$ | number of assets (5 by default) |
| $P_{i,t}$ | adjusted closing price of asset $i$ on trading day $t$ |
| $R_{i,t} = P_{i,t}/P_{i,t-1} - 1$ | simple (arithmetic) return |
| $r_{i,t} = \ln(P_{i,t}/P_{i,t-1}) = \ln(1+R_{i,t})$ | logarithmic return |
| $\mathbf{w} \in \mathbb{R}^N$ | portfolio weights, $\mathbf{1}^\top \mathbf{w} = 1$ |
| $\boldsymbol{\mu}, \Sigma$ | mean vector and covariance matrix of daily simple returns |
| $V_t$ | portfolio value in USD at the close of day $t$ |
| $L_t = -R_{p,t}$ | portfolio loss (as a fraction of value) |
| $\alpha$ | confidence level, e.g. 0.99 |

**Sign convention.** Losses are positive. VaR and ES are reported as positive
numbers, both as a percentage of portfolio value and in USD
($\text{VaR}^{\$} = V_{t-1} \cdot \text{VaR}^{\%}$).

**Which return for what.**
- *Simple returns aggregate across assets*: $R_{p,t} = \mathbf{w}^\top \mathbf{R}_t$ exactly.
- *Log returns aggregate across time*: $r_{t \to t+h} = \sum_{s=1}^{h} r_{t+s}$ exactly.
- Portfolio risk is therefore computed from **simple** returns. Log returns are
  used for time aggregation and for some diagnostic statistics.

---

## 2. Positions and rebalancing (DECIDED — Phase 1: daily rebalanced)

Two assumptions need to be stated separately:

1. **Over the risk horizon (one day) positions are fixed.** No intraday trading.
2. **Between horizons**, either
   - **daily rebalanced** (*proposed default*): weights reset to target at every
     close, so $\mathbf{w}$ is constant through time; or
   - **buy-and-hold**: share quantities are fixed at inception and weights drift,
     $w_{i,t} = w_{i,t-1}(1+R_{i,t}) / (1+R_{p,t})$.

Why daily rebalancing is proposed: the historical return series of the
*current* portfolio, $\mathbf{w}^\top \mathbf{R}_t$, is then also the series of
*realised* portfolio returns. Basel backtesting distinguishes "hypothetical"
P&L (yesterday's positions held fixed) from "actual" P&L; under constant
weights and no transaction costs, the two coincide, which keeps the validation
in Phase 3 clean. Limitation: real rebalancing incurs costs, which are ignored.

---

## 3. Module A — Portfolio analytics (Phase 1)

**Portfolio return.** With values $V_{i,t-1} = w_i V_{t-1}$,
$$V_t = \sum_i V_{i,t-1}(1+R_{i,t}) \;\Rightarrow\; R_{p,t} = \frac{V_t}{V_{t-1}} - 1 = \sum_i w_i R_{i,t}.$$
Note $\ln\!\big(\sum_i w_i e^{r_{i,t}}\big) \ne \sum_i w_i r_{i,t}$: the weighted sum
of log returns is only an approximation.

**Expected return** (linearity of expectation): $\mathbb{E}[R_p] = \mathbf{w}^\top \boldsymbol{\mu}$.

**Variance** (bilinearity of covariance):
$$\operatorname{Var}(R_p) = \operatorname{Cov}\Big(\sum_i w_i R_i, \sum_j w_j R_j\Big) = \sum_i\sum_j w_i w_j \sigma_{ij} = \mathbf{w}^\top \Sigma \mathbf{w}.$$
$\Sigma$ is symmetric positive semi-definite, so $\mathbf{w}^\top\Sigma\mathbf{w} \ge 0$
for every $\mathbf{w}$ — a property we test numerically.

**Annualisation.** $\sigma_{\text{ann}} = \sigma_{\text{daily}}\sqrt{252}$ assumes
i.i.d. returns (variances of independent sums add). Volatility clustering
violates this; we state it as an approximation.

**Other quantities.** Daily P&L $= V_{t-1} R_{p,t}$; correlation
$\rho_{ij} = \sigma_{ij}/(\sigma_i\sigma_j)$; rolling volatility over a window
of $m$ days; maximum drawdown
$\text{MDD} = \max_t \big(1 - V_t / \max_{s \le t} V_s\big)$.

*Prerequisites:* expectation/covariance algebra, quadratic forms, PSD matrices.

---

## 4. Module B — Value at Risk (Phase 2; Monte Carlo in Phase 5)

**Definition.** For loss $L$ with distribution function $F_L$,
$$\text{VaR}_\alpha(L) = \inf\{\ell \in \mathbb{R} : F_L(\ell) \ge \alpha\} = F_L^{\leftarrow}(\alpha),$$
the generalised inverse (quantile). The infimum matters for discrete
(empirical) distributions, where $F_L$ is a step function — a real-analysis
point that interviewers like.

**Historical simulation.** Apply today's weights to the last $m$ observed
return vectors, giving $m$ hypothetical losses; VaR is their empirical
$\alpha$-quantile. No distributional assumption, but: depends entirely on the
window, slow to react, and with $m = 250$ at 99% the estimate rests on the 2–3
largest losses. **DECIDED (Phase 2):** order statistic
$L_{(k)}$, $k=\lceil m\alpha\rceil$ (no interpolation); 250-day primary window,
500-day sensitivity. Uncertainty is reported with a distribution-free
order-statistic interval: the number of sample losses below the true quantile
is $\text{Bin}(m,\alpha)$, so $P(L_{(r)}\le q_\alpha<L_{(s)})=B(s-1)-B(r-1)$.

**Parametric (Gaussian).** If $R_p \sim N(\mu_p, \sigma_p^2)$ then
$L \sim N(-\mu_p, \sigma_p^2)$ and
$$\text{VaR}_\alpha = -\mu_p + \sigma_p z_\alpha, \qquad z_\alpha = \Phi^{-1}(\alpha),$$
with $\mu_p = \mathbf{w}^\top\boldsymbol\mu$, $\sigma_p = \sqrt{\mathbf{w}^\top\Sigma\mathbf{w}}$.
$z_{0.95} \approx 1.645$, $z_{0.975} \approx 1.960$, $z_{0.99} \approx 2.326$.
Fast and smooth, but underestimates tail risk when returns are fat-tailed
(excess kurtosis) or skewed. **DECIDED (Phase 2):** $\mu_p = 0$ is the primary
specification (small, noisily estimated, and a positive drift would lower the
risk figure); the with-mean version is a sensitivity.

**Monte Carlo (Gaussian).** Factor $\Sigma = AA^\top$ (Cholesky), draw
$\mathbf{Z} \sim N(\mathbf{0}, I)$, set $\mathbf{R} = \boldsymbol\mu + A\mathbf{Z}$.
Then $\mathbf{w}^\top\mathbf{R} \sim N(\mathbf{w}^\top\boldsymbol\mu, \mathbf{w}^\top\Sigma\mathbf{w})$
*exactly* — the same distribution as the parametric model. So Gaussian MC VaR
converges to parametric VaR (law of large numbers for empirical quantiles);
the only difference is sampling error, which shrinks like $1/\sqrt{n}$. This
is a built-in correctness check. MC becomes useful once we change the
distribution (e.g. Student-$t$) or include non-linear instruments.

*Prerequisites:* quantile functions, normal distribution, Cholesky
decomposition, LLN/CLT.

---

## 5. Module C — Expected Shortfall (Phase 2)

$$\text{ES}_\alpha = \frac{1}{1-\alpha}\int_\alpha^1 \text{VaR}_u \, du,$$
which equals $\mathbb{E}[L \mid L \ge \text{VaR}_\alpha]$ for continuous $L$.

**DECIDED (Phase 2):** the historical estimator integrates the empirical
quantile function exactly, with $k=\lceil m\alpha\rceil$:
$$\widehat{\text{ES}}_\alpha = \frac{(k-m\alpha)L_{(k)} + \sum_{j>k}L_{(j)}}{m(1-\alpha)}.$$

Gaussian closed form: $\text{ES}_\alpha = -\mu_p + \sigma_p \,\dfrac{\varphi(z_\alpha)}{1-\alpha}$.

**VaR vs ES.** VaR answers "how bad is a bad day at the $\alpha$ threshold?";
ES answers "*given* we are beyond it, how bad on average?". ES is coherent
(in particular subadditive), VaR is not in general (Artzner et al., 1999).
Under the Gaussian model $\text{ES}_{0.975} \approx 2.338\,\sigma_p$, close to
$\text{VaR}_{0.99} \approx 2.326\,\sigma_p$ — the motivation for the Basel
FRTB move from 99% VaR to 97.5% ES. Under fat tails, ES rises relative to VaR.
Tested invariant: $\text{ES}_\alpha \ge \text{VaR}_\alpha$.

---

## 6. Module D — Backtesting (Phase 3)

**No look-ahead.** The forecast $\widehat{\text{VaR}}_{t \mid t-1}$ uses only
returns up to and including day $t-1$; it is compared with the realised loss
$L_t$. This is enforced in code and tested by perturbing future data and
checking that past forecasts do not change.

**Exceptions.** $I_t = \mathbf{1}\{L_t > \widehat{\text{VaR}}_{t\mid t-1}\}$. If
the model is correct, $I_t \overset{\text{iid}}{\sim} \text{Bernoulli}(p)$ with
$p = 1-\alpha$, so the count $X \sim \text{Bin}(T, p)$.

**Kupiec (1995) proportion-of-failures test.** $H_0: p = 1-\alpha$. The MLE is
$\hat p = x/T$. Likelihood ratio
$$\text{LR}_{\text{POF}} = -2\ln\frac{(1-p)^{T-x}p^{x}}{(1-\hat p)^{T-x}\hat p^{x}} \;\xrightarrow{d}\; \chi^2_1$$
(Wilks' theorem). Edge case $x = 0$: use $0 \ln 0 = 0$, giving
$\text{LR} = -2T\ln(1-p)$; $x = T$ similarly.

**Christoffersen (1998) independence test.** Models $I_t$ as a two-state Markov
chain and tests whether $P(I_t=1 \mid I_{t-1}=1) = P(I_t=1 \mid I_{t-1}=0)$,
i.e. whether exceptions cluster. Also $\chi^2_1$ asymptotically.

**Interpretation.** A p-value is $P(\text{test statistic at least this extreme} \mid H_0)$,
not the probability that the model is correct. With $T = 250$ and
$\alpha = 0.99$ only 2.5 exceptions are expected, so tests have low power
(high Type II error). The Basel traffic-light zones are used as a reference
point only.

*Prerequisites:* Bernoulli/binomial MLE, likelihood-ratio tests, Type I/II
errors, Markov chains (introduced in the notebook).

---

## 7. Module E — Stress testing (Phase 4)

- **Historical:** replay observed asset returns over a documented window
  (e.g. COVID-19 sell-off, 2022 tightening, March 2023 banking turmoil);
  report cumulative compounded asset returns and the portfolio impact
  $\Delta V = V_0 \sum_i w_i R_i^{\text{window}}$.
- **Hypothetical:** a user-chosen shock vector $\mathbf{s}$ of asset returns,
  $\Delta V = V_0\,\mathbf{w}^\top\mathbf{s}$. Every hypothetical number is
  labelled as an assumption.
- **Rates:** a yield shock is not converted into an IEF loss unless we
  document $\Delta P/P \approx -D\,\Delta y + \tfrac12 C\,(\Delta y)^2$ with a
  sourced, dated duration $D$ and convexity $C$ from the issuer.

---

## 8. Module F — Risk attribution (Phase 5)

$\sigma_p(\mathbf{w}) = \sqrt{\mathbf{w}^\top\Sigma\mathbf{w}}$ is homogeneous of
degree 1, so by **Euler's theorem**
$\sigma_p = \sum_i w_i\,\partial\sigma_p/\partial w_i$. Hence
$$\text{MCR}_i = \frac{(\Sigma\mathbf{w})_i}{\sigma_p}, \quad \text{CCR}_i = w_i\,\text{MCR}_i, \quad \sum_i \text{CCR}_i = \sigma_p.$$
Capital weights and risk contributions differ because a high-volatility,
highly correlated asset (equities) contributes more risk per dollar than a
low-volatility or diversifying one (Treasuries, gold).

---

## 9. Module G — Inflation announcements (Phase 5, optional, exploratory)

A **surprise** is $\text{actual} - \text{pre-release expectation}$, not the
change in CPI. Consensus survey data (e.g. from commercial terminals) is
typically proprietary. Candidate public sources must be checked for
availability and terms of use before any work starts; if only a model-based
nowcast is available, results are labelled "nowcast-based surprises", not
"consensus surprises". No causal claims. No data from any previous employer.

---

## 10. Data caveats affecting methodology

- All five ETFs trade on US exchanges, so closing prices are synchronous.
  VGK and EEM, however, trade while their underlying markets are mostly
  closed, so they partly reflect US-hours information (a proxy limitation).
- Adjusted closes are back-adjusted for dividends and splits. Price *levels*
  change retroactively, but *returns* computed from them are total returns
  and contain no look-ahead.
- Missing data (**DECIDED — Phase 1**): keep only dates on which all assets
  have prices, report every dropped date, and never forward-fill
  (forward-filling creates artificial zero returns that understate
  volatility). Returns are computed *after* alignment, so a dropped date makes
  the next return span two days for every asset simultaneously.
- Incomplete sessions (**DECIDED — Phase 1**): for open-ended downloads, a bar
  dated "today" (New York) is discarded unless the download happened after
  18:00 New York time, because during market hours the provider reports the
  live price as the day's close.
- Large moves and stale prices are flagged for verification, never removed:
  genuine crash days are precisely what a risk model must see.

---

## 11. Candidate references (to be verified against originals before citing in the report)

- Artzner, P., Delbaen, F., Eber, J.-M. and Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*, 9(3).
- Acerbi, C. and Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7).
- Basel Committee on Banking Supervision (1996). *Supervisory framework for the use of "backtesting" in conjunction with the internal models approach to market risk capital requirements.* BIS.
- Basel Committee on Banking Supervision (2019). *Minimum capital requirements for market risk.* BIS.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4).
- Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk*, 3rd ed. McGraw-Hill.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2).
- McNeil, A., Frey, R. and Embrechts, P. (2015). *Quantitative Risk Management*, revised ed. Princeton University Press.
