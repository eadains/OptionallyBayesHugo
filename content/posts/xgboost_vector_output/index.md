---
title: "Joint Frequency-Severity Modeling with Multi-Output XGBoost"
date: 2026-12-06
tags: ["python", "insurance", "xgboost", "extreme-value-theory", "fisher-information", "machine-learning"]
summary: Fitting claim frequency and severity simultaneously with a multi-output XGBoost model.
---

In this post I'm going to build an XGBoost model that models both the frequency and severity portions of insurance policy loss data simultaneously with a multi-output model. In the process of doing this we'll hit on individual claim caps, orthogonal parameterizations, Fisher Information matrices, and more on the nature of infinite variance tails and model estimation.

```python
from typing import Self

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
import xgboost as xgb
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special, stats
from scipy.special import digamma, gammaln, polygamma
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import d2_tweedie_score
from sklearn.utils.validation import check_is_fitted
```

```python
df_freq = pl.read_csv("./data/insurance/freMTPL2freq.csv")
df_sev = pl.read_csv("./data/insurance/freMTPL2sev.csv", infer_schema_length=25000)
```

# Individual Claim Capping

The first thing we're going to do is cap individual claim amounts at some value. The reason for this will be clear later. Any individual claim can be decomposed like this
$$
X = \min(X, u) + \max(X-u, 0)
$$
where $u$ is some constant value. If $X \le u$ then the first term is equal to $X$ and the second term becomes 0. If $X > u$ then the first term becomes $u$ and the second term becomes $X - u$. In both cases the equality holds.

Aggregating individual claims to a policy level (see below for details of this), with $T$ denoting the total claim amount for a policy, $N$ denoting the total number of claims, and taking expectations:
$$
\text{E}[T] = \text{E}[N] \left( \text{E}\left[ \min(X, u) \right] + \text{P}\left(X \gt u \right) \text{E}\left[X - u \mid X \gt u \right] \right)
$$
we take $X$ to stand in for any individual claim which are i.i.d. and then each policy will have $N$ of those claims. The parenthetical term is the expectation of the part below the threshold plus the part above the threshold weighted by the probability of the threshold being exceeded. This can be seen by noting that $\max(X-u, 0)$ can be expressed as a piecewise function with breakpoints decided by whether $X$ is smaller or larger than $u$, and then taking expectations in the usual way.

The $\text{E}\left[X - u \mid X \gt u \right]$ term is called the *mean excess function*. This is useful to separate out because the [Pickands–Balkema–De Haan theorem](https://en.wikipedia.org/wiki/Pickands%E2%80%93Balkema%E2%80%93De_Haan_theorem) tells us that the random variable $X - u \mid X \gt u$ for a large enough $u$ approximately follows a [Generalized Pareto Distribution](https://en.wikipedia.org/wiki/Generalized_Pareto_distribution). This allows us to treat the tail separately from the bulk of the distribution. This is important for insurance data because a small portion of the claims account for a large portion of the total loss:

```python
amounts = np.sort(df_sev["ClaimAmount"].to_numpy())[::-1]
# L(p) = sum of the largest ceil(p n) claims / sum of all n claims
claim_share = np.arange(1, amounts.size + 1) / amounts.size
loss_share = np.cumsum(amounts) / amounts.sum()
top = np.ceil(np.array([0.001, 0.01, 0.1]) * amounts.size).astype(np.int64) - 1

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(claim_share, claim_share, color="0.4", lw=1, ls="--")
ax.annotate(
    "equal shares",
    (0.3, 0.3),
    xytext=(-6, 4),
    textcoords="offset points",
    color="0.4",
    ha="right",
)
ax.plot(claim_share, loss_share, color="#2a78d6", lw=1.8)
ax.plot(
    claim_share[top], loss_share[top], "o", color="#2a78d6", ms=8, mec="white", mew=2
)
for i in top:
    ax.annotate(
        f"top {claim_share[i] * 100:.2g}% of claims: {loss_share[i]:.0%} of loss",
        (claim_share[i], loss_share[i]),
        xytext=(-8, 6),
        textcoords="offset points",
        ha="right",
    )
ax.set_xscale("log")
ax.set_xlim(1 / amounts.size, 1)
ax.set_ylim(0, 1)
ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.01%", "0.1%", "1%", "10%", "100%"])
ax.set_yticks(np.linspace(0, 1, 6), [f"{y:.0%}" for y in np.linspace(0, 1, 6)])
ax.set_xlabel("largest claims, as a share of all claims (log scale)")
ax.set_ylabel("share of total loss")
ax.set_title(
    f"The largest 1% of {amounts.size:,} claims carry {loss_share[top[1]]:.0%} of the loss"
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="0.9", lw=0.8)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()
```

{{< figure src="./xgboost_vector_output2_4_0.png" align=center >}}

First we sort all the individual claims. The x-axis here then measures how far we are through this list, giving us the percentage share of the claim count. The y-axis then shows the cumulative loss, telling us the percentage of total loss the claims we've counted make up. The equal share line shows the case where every claim is identical, this would appear as a straight line on a non-log-scale plot. We can see that the tail of claim amounts grows significantly faster than the equal share case.

Separating the tail allows us to quantitatively appraise the nature of this extreme tail. Most notably, the Generalized Pareto Distribution has a shape parameter $\xi$. The mean of the GPD is defined when $\xi \lt 1$, and the variance is defined for $\xi \lt \frac{1}{2}$. This means we can have cases where $\frac{1}{2} \lt \xi \lt 1$ where the mean is defined but the variance is effectively infinite. This spells problems for our estimation problem because if variance is infinite we get very inefficient estimators. Perhaps more importantly, it also distorts models we fit in undesirable ways. For most objective functions large values have a large degree of impact, so if we have very large outcome values in our data the model fit will be hugely influenced by those points even if there are not very many of them. Regularization can help with this, but when the values are truly huge, even that becomes insufficient. This is a case where the tail wags the dog: the model will fit around the very largest values where by definition we have the fewest observations and therefore the lowest confidence in being able to ascertain model relationships. We'll see below that this infinite variance situation is the one we find ourselves in with this data.

By capping we can solve these issues and return to a "light-tailed" environment that is easier to work in, and we can fit the tail separately, typically using many fewer parameters given the data sparsity. The problem then is how to choose the capping value most effectively to preserve as much useful dispersion information as possible while solving the infinite variance issue.

You can show that the GPD is closed under raising the threshold, meaning that if you have a threshold $u_0$ and raise it to some $u_1 \gt u_0$ then the only parameter that changes is $\sigma$, $\xi$ remains the same. We get that $\sigma_1 = \sigma_0 + \xi(u_1 - u_0)$. This implies that if we can find a threshold for which the estimate of $\xi$ is equal for all threshold values larger, then that should be the lowest threshold value for which the approximation holds. This is the right-side plot below.

We can also show that the mean excess loss function should be linear for all thresholds $u \ge u_0$. From the mean of the GPD we have:
$$
\text{E}\left[X - u \mid X \gt u \right] = \frac{\sigma_u}{1 - \xi} = \frac{\sigma_0 + \xi (u - u_0)}{1 - \xi} = \frac{\sigma_0 - \xi u_0}{1 - \xi} + \frac{\xi}{1 - \xi} u
$$
which is a linear function in terms of $u$ with slope $\frac{\xi}{1 - \xi}$. This implies that if we observe the mean excess loss function being linear above some threshold $u$ then that threshold value should result in a valid approximation. This is the left-side plot below.

```python
def gpd_threshold_path(amounts: ArrayLike, thresholds: ArrayLike) -> pl.DataFrame:
    amounts = np.asarray(amounts, dtype=np.float64)
    rows = []
    for u in np.asarray(thresholds, dtype=np.float64):
        excess = amounts[amounts > u] - u
        xi, _, sigma = stats.genpareto.fit(excess, floc=0.0)
        rows.append(
            {
                "threshold": u,
                "exceedances": excess.size,
                "mean_excess": excess.mean(),
                "xi": xi,
                "sigma": sigma,
                "xi_se": (1 + xi)
                / np.sqrt(excess.size),  # Var(xi_hat) ~ (1 + xi)^2 / n_u
                "excess_share": excess.sum() / amounts.sum(),
            }
        )
    return pl.DataFrame(rows)


THRESHOLD = 20_000.0
# The grid starts above the fixed-amount settlements near 1,100-1,200, whose point masses break the GPD fit
threshold_path = gpd_threshold_path(
    df_sev["ClaimAmount"].to_numpy(), np.geomspace(2_000, 100_000, 41)
)

fig, (ax_excess, ax_shape) = plt.subplots(1, 2, figsize=(10, 3.6))
ax_excess.plot(
    threshold_path["threshold"],
    threshold_path["mean_excess"],
    color="#2a78d6",
    lw=1.8,
    marker="o",
    ms=4,
)
ax_excess.set_xlabel("threshold u")
ax_excess.set_ylabel("mean excess e(u)")
ax_excess.set_title("Mean excess turns linear above 20,000")

ax_shape.fill_between(
    threshold_path["threshold"],
    threshold_path["xi"] - 2 * threshold_path["xi_se"],
    threshold_path["xi"] + 2 * threshold_path["xi_se"],
    color="#2a78d6",
    alpha=0.2,
    lw=0,
)
ax_shape.plot(
    threshold_path["threshold"], threshold_path["xi"], color="#2a78d6", lw=1.8
)
ax_shape.axhline(1.0, color="0.4", lw=1, ls="--")
ax_shape.annotate(
    "infinite mean",
    (2_100, 1.0),
    xytext=(0, 4),
    textcoords="offset points",
    color="0.4",
)
ax_shape.set_xscale("log")
ax_shape.set_xlabel("threshold u")
ax_shape.set_ylabel(r"$\hat\xi \pm 2$ se")
ax_shape.set_title(r"$\hat\xi$ settles near 0.75 above 20,000")

for ax in (ax_excess, ax_shape):
    ax.axvline(THRESHOLD, color="#eb6834", lw=1.2)
plt.tight_layout()
plt.show()

gpd_threshold_path(
    df_sev["ClaimAmount"].to_numpy(), [5_000, 10_000, 15_000, THRESHOLD, 30_000, 50_000]
)
```

{{< figure src="./xgboost_vector_output2_6_0.png" align=center >}}

<div><style>
.dataframe > thead > tr,
.dataframe > tbody > tr {
  text-align: right;
  white-space: pre-wrap;
}
</style>
<small>shape: (6, 7)</small><table border="1" class="dataframe"><thead><tr><th>threshold</th><th>exceedances</th><th>mean_excess</th><th>xi</th><th>sigma</th><th>xi_se</th><th>excess_share</th></tr><tr><td>f64</td><td>i64</td><td>f64</td><td>f64</td><td>f64</td><td>f64</td><td>f64</td></tr></thead><tbody><tr><td>5000.0</td><td>1250</td><td>19980.084248</td><td>0.875202</td><td>3887.497375</td><td>0.053039</td><td>0.411466</td></tr><tr><td>10000.0</td><td>485</td><td>43225.353196</td><td>0.957199</td><td>8682.798225</td><td>0.088872</td><td>0.345387</td></tr><tr><td>15000.0</td><td>302</td><td>63113.890232</td><td>0.88422</td><td>14988.322509</td><td>0.108425</td><td>0.314021</td></tr><tr><td>20000.0</td><td>218</td><td>81525.449908</td><td>0.778436</td><td>23075.460187</td><td>0.120451</td><td>0.292803</td></tr><tr><td>30000.0</td><td>151</td><td>105842.595629</td><td>0.764661</td><td>31114.383376</td><td>0.143606</td><td>0.263308</td></tr><tr><td>50000.0</td><td>89</td><td>153863.262809</td><td>0.705396</td><td>50249.470872</td><td>0.180772</td><td>0.225606</td></tr></tbody></table></div>

We select 20,000 based on a visual analysis, noting that the mean excess loss turns approximately linear after this point, and our estimate of $\xi$ becomes fairly constant.

```python
df_sev = df_sev.group_by("IDpol").agg(
    raw_claim_amount=pl.col("ClaimAmount").sum(),
    capped_claim_amount=pl.col("ClaimAmount").clip(upper_bound=THRESHOLD).sum(),
    large_claims_sum=(pl.col("ClaimAmount") > THRESHOLD).sum(),
    large_amounts=pl.col("ClaimAmount").filter(pl.col("ClaimAmount") > THRESHOLD),
)

df = (
    df_freq.join(df_sev, on="IDpol", how="left", coalesce=True)
    # Ignore cases with claims that have no pay
    .filter(~((pl.col("ClaimNb") > 0) & (pl.col("capped_claim_amount").is_null())))
)
```

# Joint Frequency-Severity Model

The idea of the below is that we assume total claim amount for a given policy in a given year follows a compound Poisson distribution. If we take total claim amount to be $T_i$, total number of claims to be $N_i$ and each individual claim to be $X_i$ then we have:
$$
T_i = \sum_{j=1}^{N_i} X_j
$$

Then we have that the joint distribution of $N$ and $T$ is the combination of the distribution of $N$ which we assume to be Poisson $N \sim \text{Poisson}(e_i \lambda)$ where $e_i$ is the exposure of the policy and $\lambda$ is the rate of claims per unit of exposure. Then we take $T \mid N$ to be Gamma distributed. Since the total claim amount is the sum of all individual claims, if we assume that the individual claims are i.i.d. and Gamma distributed then we get: $T \mid N \sim \text{Gamma}(N\alpha, \theta)$

To get XGBoost to fit this model via maximum likelihood we need the negative log-likelihood, plus its first and second derivatives. As explained in this nice tutorial [here](https://xgboost.readthedocs.io/en/latest/tutorials/advanced_custom_obj.html) XGBoost assumes the objective is convex and for multi-output cases that each parameter is independent of the others. This means that we need the Hessian of our negative log-likelihood to be non-negative and diagonal. Our model assumes that the severity (how much each claim is) is independent from the frequency component (how many claims) so the log-likelihood decomposes linearly in those terms and the second derivatives won't have any cross terms we need to worry about. However, the Gamma distribution we assume for the severity component has two parameters, and in the standard shape/scale parameterization you can do some algebra on the PDF to see that those parameters are dependent on each other so there are non-zero cross terms for their second derivatives. However, if you reparameterize the Gamma distribution in terms of its mean $\mu$ and its shape parameter $\alpha$ this dependence disappears.

From the shape/scale parameterization of the Gamma distribution we [have](https://en.wikipedia.org/wiki/Gamma_distribution): $\mu = \alpha \theta$ and $\sigma^2 = \alpha \theta^2$ the reparameterization is then $\theta = \frac{\mu}{\alpha}$. The algebra for the negative log-likelihood is then straightforward which gives us a function purely in terms of $\mu$ and $\alpha$. This gives us a set of orthogonal parameters that XGBoost likes.

From above we have that:
$$
\sum_{i=1}^N X_i \sim \text{Gamma}(N \alpha, \theta)
$$
to get this to our needed shape/mean parameterization note the expectation of this new random variable we have:
$$
\text{E}\left( \sum_{i=1}^N X_i \right) = N \alpha \theta = N \alpha \frac{\mu}{\alpha} = N \mu
$$
And from the original equality we already know that the new shape parameter is $N \alpha$, so the shape/mean parameterized distribution of the total (summed) claim amount is:
$$
\sum_{i=1}^N X_i \sim \text{Gamma}(N \alpha, N \mu)
$$
So, for each row of our data we need to predict, for the severity component, a value for $\alpha$ and a value for $\mu$, and the likelihood contribution for each row is then a shape/mean parameterized Gamma distribution with shape equal to $N \alpha$ and mean equal to $N \mu$. This gets us from a prediction for each claim amount, which we assume are i.i.d., to a prediction for the *total* claim amount, conditional on the number of claims.

The model for the claim counts themselves is much more straightforward. We assume we know the exposure value, that claim counts are linearly proportional to that exposure, and that claim counts follow a Poisson distribution. Then all we need is a predicted rate, $\lambda$ for each row. The total loglikelihood is then just the claim count portion plus the claim amount portion summed.

Then, when we need to make predictions for total claim amount for unseen policies we take the expected number of claims and multiply it by the expected claim amount to arrive at the total expected claim amount.

---

XGBoost also makes one extra assumption which is that outputs are unconstrained. However, in our case all of our parameters need to be strictly positive, so we need a link function to map unconstrained output values to strictly positive parameter values. We will use a log-link for all parameters in this case. So, we assume for each parameter value $\theta_i$ we have $\theta_i = \exp(z_i)$ where $z_i$ is the unconstrained quantity output by the XGBoost model. Typically we'd need to go through all of our negative log-likelihood functions and replace the parameter value with these exponential terms and deal with a bunch of chain rule algebra. However, there is a neat trick because of the exponential function's derivative being a no-op. We have for a likelihood function $\ell$:
$$
\frac{\partial \ell}{\partial z} = \frac{\partial \ell}{\partial \theta} \frac{\partial \theta}{\partial z} = \frac{\partial \ell}{\partial \theta} \theta
$$
because $\frac{\partial \theta}{\partial z} = \exp(z) = \theta$. This means that we can just take the derivatives of the likelihood in terms of its original parameters, multiply it all by the parameter we're differentiating by, and then do the log-link replacement at the end. This saves a great deal of effort!

---

There is one more problem. I lied a bit earlier when I said that by reparameterizing the Gamma into a shape/mean form you end up with no second derivative cross terms. If you take the derivative of the Gamma negative log-likelihood, properly reparameterized and multiplying through by the parameter using the trick above to take care of the log-link, you end up with:
$$
\frac{\partial^2 \ell}{\partial \alpha \partial \mu} = N \alpha - \frac{\alpha x}{\mu}
$$
which is... not exactly zero. However, if you take the expectation:
$$
\text{E}\left( N \alpha - \frac{\alpha x}{\mu} \right) = N \alpha - \frac{N \alpha \mu}{\mu} = 0
$$
because of the fact explained earlier that the expected value of this sum of Gamma RVs is $N \mu$, we get that $\text{E}(x) = N \mu$.

Luckily, taking this expectation gives us the [Fisher Information](https://en.wikipedia.org/wiki/Fisher_information), which is exactly the expectation of the negative of the second derivative of the loglikelihood function. This is a convenient simplification because it eliminates the off-diagonal terms in the Hessian matrix, which is exactly what we want. We can use this new matrix, which is still always positive semi-definite, as a drop-in replacement for the Hessian. This works for two main reasons.

First, by the definition of the Fisher Information, we can see that if we average over a bunch of values of the Hessian we end up approximating the expectation anyway. Essentially, the observed Hessian is itself an observed noisy estimate of the Fisher information matrix. In many cases, their values end up converging.

Secondly, and more practically, replacing the Hessian doesn't affect the final solution, only the path we take to get there (technically this is only true for the zero regularization case, but putting that aside). XGBoost is implicitly mimicking a Newton method in function space because it uses a second-order Taylor approximation for the objective function. Our primary goal is to satisfy the first-order conditions which imply that the gradient is equal to zero. This gives us the usual Newton update equation: $\theta_{t+1} = \theta_t - \frac{f'(\theta_t)}{f''(\theta_t)}$. The second term there exactly corresponds to the equation XGBoost uses for the optimal leaf weight:
$$
w_i^* = -\frac{\sum g_i}{\sum h_i + \lambda}
$$
where $g_i$ and $h_i$ are the gradient and Hessian over the data respectively. We can see from this that the step is zero iff $g_i = 0 \quad \forall i$. The Hessian is positive semi-definite so the role of the Hessian is only to scale the step size, never to alter its sign. All of this to say that replacing the Hessian with the Fisher Information matrix doesn't alter the point at which the first-order conditions are satisfied, only the scaling of each step we take.

Regardless of all of the technicality, we need the Hessian to be diagonal, and using the Fisher Information matrix in its place allows us to elegantly achieve that in this case.

---

All of this results in the functions below, which give the negative log-likelihood which is our true objective, the gradient, plus the "Hessian" which we take to be the Fisher Information matrix. Note that the below functions aren't numerically optimized. Because of the use of the Gamma function and its derivatives, plus multiplications using exponential terms, there can be instability. However, by using good starting values and a small enough step size I haven't found this to be an issue in my testing, so I'm going to keep them as-is to hew closer to the underlying mathematics.

```python
def negloglike(preds, targets):
    z_1, z_2, z_3 = preds[:, 0], preds[:, 1], preds[:, 2]
    counts, claims = targets[:, 0], targets[:, 1]

    # Assume that all model outputs are on linear unconstrained scale
    # log(factorial(counts)) overflows easily so use gammaln instead
    poisson_nll = gammaln(counts + 1) + np.exp(z_1) - counts * z_1
    gamma_nll = (
        gammaln(counts * np.exp(z_3))
        + counts * np.exp(z_3) * (z_2 - z_3)
        - (counts * np.exp(z_3) - 1) * np.log(claims)
        + (np.exp(z_3) * claims) / np.exp(z_2)
    )
    return poisson_nll + np.where(counts == 0, 0, gamma_nll)


def nll_grad(preds, targets):
    z_1, z_2, z_3 = preds[:, 0], preds[:, 1], preds[:, 2]
    counts, claims = targets[:, 0], targets[:, 1]

    poisson_d_lam = np.exp(z_1) - counts
    gamma_d_alpha = counts * np.exp(z_3) * (
        digamma(counts * np.exp(z_3)) + z_2 - z_3 - np.log(claims) - 1
    ) + (np.exp(z_3) * claims) / np.exp(z_2)
    gamma_d_mu = counts * np.exp(z_3) - (np.exp(z_3) * claims) / np.exp(z_2)
    return np.column_stack(
        [
            poisson_d_lam,
            np.where(counts == 0, 0, gamma_d_mu),
            np.where(counts == 0, 0, gamma_d_alpha),
        ]
    )


def nll_hessian(preds, targets):
    z_1, _, z_3 = preds[:, 0], preds[:, 1], preds[:, 2]
    counts = targets[:, 0]

    # Assume that all model outputs are on linear unconstrained scale
    poisson_d_lam = np.exp(z_1)
    gamma_d_alpha = counts**2 * np.exp(z_3) ** 2 * polygamma(
        1, counts * np.exp(z_3)
    ) - counts * np.exp(z_3)
    gamma_d_mu = counts * np.exp(z_3)
    return np.column_stack(
        [
            poisson_d_lam,
            np.where(counts == 0, 0, gamma_d_mu),
            np.where(counts == 0, 0, gamma_d_alpha),
        ]
    )
```

Now we can move to the implementation in XGBoost. This is mostly straightforward with one hiccup, which is that all of our functions above rely upon three parameters but we are modeling only two quantities. This is because we need two parameters to use for the Gamma distribution to model a single severity quantity. XGBoost expects that the dimension of the data matches the dimension of the parameters. To fix this we pad our data values (number of claims and total claim amount) with a column of zeros that never get used.

The only other detail is the [base margin](https://xgboost.readthedocs.io/en/latest/tutorials/intercept.html), which XGBoost uses as an initial intercept value for each data row. We need this firstly to add the log of exposure to the intercept for the claim count part of the model in order to satisfy the assumption we made above that expected claims are linearly proportional to exposure. Our link function is exponential, so to get the multiplicative relationship we assumed we add the log of exposure to the linear predictor.

Secondly, we need to give the model a better starting value so we don't run into the numerical stability issues I mentioned before. If we let XGBoost randomly initialize the intercept values, the model fails to converge. To fix this we set the intercept for every row to be equal to the overall observed claim frequency and severity respectively. When modeling claim counts, the parameter for the Poisson distribution tells us the expected number of claims per unit of exposure, and when modeling the severity the mean of the Gamma distribution tells us the expected claim amount per claim. So, in the absence of a model, our best guesses for these values would be the observed averages, so that's the best starting point the model can have.

```python
FEATURES = [
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density",
    "Area",
    "VehBrand",
    "VehGas",
    "Region",
]
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]

X = (
    df.select(FEATURES)
    .with_columns(pl.col(CATEGORICAL).rank("dense") - 1)
    .to_numpy()
    .astype(np.float64)
)
feature_types = ["c" if f in CATEGORICAL else "q" for f in FEATURES]
counts = df["ClaimNb"].to_numpy().astype(np.float64)
claims = df["capped_claim_amount"].fill_null(0.0).to_numpy()
exposure = df["Exposure"].to_numpy()
valid = np.random.default_rng(0).random(len(df)) < 0.2

# The third label column only pads the label to num_target = 3; the likelihood reads (counts, claims)
labels = np.column_stack([counts, claims, np.zeros(len(df))])
base_margin = np.column_stack(
    [
        np.log(exposure)
        + np.log(
            counts[~valid].sum() / exposure[~valid].sum()
        ),  # log(e_i) + log(lambda_0)
        np.full(
            len(df), np.log(claims[~valid].sum() / counts[~valid].sum())
        ),  # log(mu_0)
        np.zeros(len(df)),  # log(alpha_0) = 0
    ]
)


def make_dmatrix(rows: NDArray | slice) -> xgb.DMatrix:
    return xgb.DMatrix(
        X[rows],
        label=labels[rows],
        base_margin=base_margin[rows],
        feature_names=FEATURES,
        feature_types=feature_types,
        enable_categorical=True,
    )


def objective(predt: NDArray, dmatrix: xgb.DMatrix) -> tuple[NDArray, NDArray]:
    targets = dmatrix.get_label().reshape(predt.shape)
    return nll_grad(predt, targets), nll_hessian(predt, targets)


def nll_metric(predt: NDArray, dmatrix: xgb.DMatrix) -> tuple[str, float]:
    return "nll", negloglike(predt, dmatrix.get_label().reshape(predt.shape)).mean()


dtrain, dvalid = make_dmatrix(~valid), make_dmatrix(valid)
with np.errstate(divide="ignore", invalid="ignore"):
    booster = xgb.train(
        params={
            "num_target": 3,
            "disable_default_eval_metric": True,
            # "multi_strategy": "multi_output_tree",
            "learning_rate": 0.01,
            "subsample": 0.50,
            "colsample_bytree": 0.50,
            "lambda": 10,
        },
        dtrain=dtrain,
        num_boost_round=2_000,
        obj=objective,
        custom_metric=nll_metric,
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=50,
        verbose_eval=50,
    )
booster = booster[: booster.best_iteration + 1]

# Note that all model outputs are on the linear scale
# All of our likelihood and gradient functions above implicitly embed the exponential transformation
# in their derivations
lam, mu, alpha = np.exp(booster.predict(make_dmatrix(slice(None)))).T
```

    [0]	train-nll:0.48079	valid-nll:0.47326
    [50]	train-nll:0.47632	valid-nll:0.46975
    [100]	train-nll:0.47375	valid-nll:0.46810
    [150]	train-nll:0.47178	valid-nll:0.46701
    [200]	train-nll:0.47048	valid-nll:0.46650
    [250]	train-nll:0.46944	valid-nll:0.46623
    [300]	train-nll:0.46842	valid-nll:0.46599
    [350]	train-nll:0.46761	valid-nll:0.46593
    [400]	train-nll:0.46685	valid-nll:0.46592
    [407]	train-nll:0.46675	valid-nll:0.46592

One note: you can use the `multi_strategy` parameter to set XGBoost to use vector leaf output. This allows the model to jointly model each output with each leaf node having multiple output values instead of just a single value. The default mode for the multi-output case is fitting a separate set of trees for each output. The vector-leaf mode instead only fits a single set of trees. For this dataset I find that enabling this increases performance slightly. I don't present results for that here because generating Shapley values for the vector-leaf trees is currently unsupported by the SHAP Python package, so it's more straightforward for illustration to use the default mode.

We can then do normal model diagnostics. Note that I am early stopping and computing all of these diagnostics on the same validation set which is not best practice, but I'm doing it here for simplicity of illustration.

For deviance squared, note that we want to compute these quantities on the scaled versions of our data, frequency and severity, rather than on claim counts and total claim amounts directly. This is because of how the deviance squared computation treats the null model. The sklearn function takes the null model to be just the weighted average value of $y$. Adding the exposure as a sample weight achieves this. If we instead used claim counts directly as our $y$ and $e_i \lambda_i$ for our predicted values $\hat{y}$ the null model becomes the average claim count over all policies without adjusting for exposure. This means under the null model we predict the same quantity for all policies regardless of whether their exposure was 0.1 or 10, which ignores the proportionality we've been assuming. The model gets exposure for free as a known constant, so we want our null model to also use this information.

Likewise for the severity component, if we used total claim amounts for $y$ and $N \mu$ for our predicted values $\hat{y}$ the null model would be ignoring the fact that our model assumes that severity is conditioned on number of claims. In this case the null model would predict the average claim amount for every policy regardless of whether it had 0 claims or 10.

In both cases, using the claim counts or claim severities directly essentially gives the model credit for things the null model would also know, namely exposures for the frequency side and claim counts for the severity side. We want to compute the deviance on the thing the model is actually predicting, which is frequency and severity; the form of our model naturally rescales them to get to what our data is measuring which is total claim counts and total claim amounts.

```python
claimant = valid & (counts > 0)
# D^2 = 1 - D(y, y_hat) / D(y, y_bar): Poisson on N_i / e_i weighted by e_i, Gamma on T_i / N_i weighted by N_i
print(
    "Poisson D^2:",
    d2_tweedie_score(
        counts[valid] / exposure[valid],
        lam[valid] / exposure[valid],
        sample_weight=exposure[valid],
        power=1,
    ),
)
print(
    "Gamma D^2",
    d2_tweedie_score(
        claims[claimant] / counts[claimant],
        mu[claimant],
        sample_weight=counts[claimant],
        power=2,
    ),
)
```

    Poisson D^2: 0.058707282561116236
    Gamma D^2 0.0022304217858301056

It's worth noting the very low Gamma $D^2$. This means that we can do quite well predicting claim frequency, but considerably worse predicting claims severity. This is one useful property of separating frequency and severity for modeling purposes: it allows you to determine where you are actually predicting well.

We can also look at Shapley values for each parameter separately. We do some transformation to make things more intuitive. The SHAP values by default will show the relationship between features and parameters. This makes sense for $\lambda$ and $\mu$ in our case, but $\alpha$ on its own doesn't have a nice interpretation. Instead, we can do a transformation to get the SHAP values for $\lambda$, $\mu$, and the variance of the Gamma distribution so we can see not only what affects expected severity but also what affects the expected variance of the severity.

We do this with a simple linear transformation of the raw SHAP values. First, note that the XGBoost outputs are all on the linear predictor scale, so we have: $(z_1, z_2, z_3) = \left( \ln(\lambda), \ln(\mu), \ln(\alpha) \right)$. The variance of a Gamma distribution is $\alpha \theta^2$ which under our mean/shape parameterization is $\frac{\mu^2}{\alpha}$. On the linear scale then we need $\ln(\frac{\mu^2}{\alpha}) = 2 z_2 - z_3$.

If we take a matrix:
$$
T = \begin{bmatrix}
1 & 0 & 0 \\\\
0 & 1 & 0 \\\\
0 & 2 & -1
\end{bmatrix}
$$
then we get:
$$
T \begin{bmatrix} z_1 \\\\ z_2 \\\\ z_3 \end{bmatrix} = \begin{bmatrix} z_1 \\\\ z_2 \\\\ 2z_2 - z_3 \end{bmatrix}
$$
note in the code below we use the transpose and multiply in reversed order.

This transformation works *only* because we are computing the SHAP values on the linear scale and they themselves decompose linearly so they recombine easily.

```python
OUTPUTS = [
    r"$\log \lambda$ (frequency)",
    r"$\log \mu$ (mean claim)",
    r"$\log \mu^2 / \alpha$ (claim variance)",
]
TRANSFORM = np.array(
    [[1, 0, 0], [0, 1, 2], [0, 0, -1]]
)  # (z_1, z_2, z_3) -> (z_1, z_2, 2 z_2 - z_3)

sample = np.random.default_rng(0).choice(len(X), 10_000, replace=False)
raw = shap.TreeExplainer(booster)(X[sample])
shap_values = shap.Explanation(
    values=raw.values @ TRANSFORM,
    base_values=raw.base_values @ TRANSFORM,
    data=raw.data,
    display_data=df[sample].select(FEATURES).to_numpy(),
    feature_names=FEATURES,
)

fig, axes = plt.subplots(
    len(FEATURES), len(OUTPUTS), figsize=(12, 3 * len(FEATURES)), sharey="col"
)
for i, feature in enumerate(FEATURES):
    for k, output in enumerate(OUTPUTS):
        ax = axes[i, k]
        shap.plots.scatter(
            shap_values[:, feature, k],
            ax=ax,
            show=False,
            color="#2a78d6",
            alpha=0.5,
            dot_size=6,
            hist=False,
        )
        ax.set_title(output if i == 0 else "")
        ax.set_ylabel("SHAP value" if k == 0 else "")
        if feature == "Density":
            ax.set_xscale("log")
            ax.set_xlim(df["Density"].min(), df["Density"].max())
plt.tight_layout()
plt.show()
```

{{< figure src="./xgboost_vector_output2_18_1.png" align=center >}}

We can also look at a traditional lift chart. Note that I'm ignoring the excess tail factor that should be added in here. We cap the claims above so we should add in an estimate of the mean excess loss to every row here, but for sake of brevity I'm going to ignore that. It doesn't affect the overall interpretation here too much, but if doing this in a real application this would be an important addition to ensure the predicted expectation is as unbiased as possible.

```python
def lift_table(
    exposure: ArrayLike, actual: ArrayLike, predicted: ArrayLike, n_bins: int = 10
) -> pl.DataFrame:
    exposure, actual, predicted = (
        np.asarray(a, dtype=np.float64) for a in (exposure, actual, predicted)
    )
    order = np.argsort(predicted / exposure)
    exposure_share = np.cumsum(exposure[order]) / exposure.sum()
    return (
        pl.DataFrame(
            {
                "bin": np.clip(np.ceil(exposure_share * n_bins), 1, n_bins).astype(
                    np.int64
                ),
                "exposure": exposure[order],
                "actual": actual[order],
                "predicted": predicted[order],
            }
        )
        .group_by("bin")
        .agg(
            pl.col("exposure").sum(),
            pl.col("actual", "predicted").sum() / pl.col("exposure").sum(),
        )
        .sort("bin")
    )


# E[N_i] = e_i lambda_i and E[T_i] = E[N_i] mu_i, with lam already including exposure
predicted_loss = lam.astype(np.float64) * mu
frequency_lift = lift_table(exposure[valid], counts[valid], lam[valid])
loss_lift = lift_table(exposure[valid], claims[valid], predicted_loss[valid])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, lift, title, ylabel in [
    (axes[0], frequency_lift, "Frequency", "claims per policy-year"),
    (axes[1], loss_lift, "Capped claim amount", "capped loss per policy-year"),
]:
    for column, color in [("predicted", "#2a78d6"), ("actual", "#eb6834")]:
        ax.plot(
            lift["bin"],
            lift[column],
            color=color,
            lw=1.8,
            marker="o",
            ms=6,
            label=column,
        )
        ax.annotate(
            column,
            (lift["bin"][-1], lift[column][-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set_xticks(lift["bin"])
    ax.set_xlim(0.5, len(lift) + 1.8)
    ax.set_xlabel("decile of predicted rate (equal exposure, validation set)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.8)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.show()
```

{{< figure src="./xgboost_vector_output2_20_0.png" align=center >}}

Finally, we can diagnose our distributional assumptions by looking at the [Probability Integral Transform](https://en.wikipedia.org/wiki/Probability_integral_transform). If our distributional assumptions are correct then by using the CDF of our assumed distribution we should end up with data that has a standard uniform distribution. This only works cleanly for continuous random variables, so we have to do some work to use it for the Poisson distribution.

The argument goes something like this:

Consider the inverse CDF $F^{-1}$, we have for a given value $u \in [0, 1]$ that $F^{-1}(u) = \min \\{ n : F(n) \ge u \\}$. This is how we would typically sample a discrete random variable, we go from continuous uniform values to discrete integer values because of the step-like nature of the CDF (and thereby its inverse).

We can see that $F^{-1}(u) = n$ exactly when $F(n-1) \lt u \le F(n)$. This is because the CDF of a discrete random variable has jumps at each distinct value of its support $n$ (natural numbers in the case of the Poisson distribution here). We have $F(n-1) = P(N \lt n)$ because of the fact that the CDF will be constant over the interval $[n-1, n)$, algebraically, where we take $x_i$ to be the support of the discrete distribution:
$$
F(n-1) = P(N \le n-1) = \sum_{x_i \le n-1} P(N = x_i)
$$
so
$$
\begin{align*}
F(n) = P(N \le n) = \sum_{x_i \le n} P(N = x_i) &= \sum_{x_i \le n - 1} P(N=x_i) + P(N = n) \newline
&= F(n-1) + P(N = n)
\end{align*}
$$
This tells us that at each support value $n$ there is a jump in the CDF of size $P(N = n)$.

So, for any given value of $u$ with $F^{-1}(u) = n$ we know that it will lie on an interval $(F(n-1), F(n)]$ (we're dealing with the inverse CDF here so the closed side of the interval swaps). This gives us our sampling: we return the respective value of $n$ given the interval that $u$ lands in. However, we can also do the reverse: for a given value of $n$ we can return a uniform value that would have produced it. This is exactly what we want to do in our case, we want to convert our claim counts into equivalent uniform samples.

We can achieve this by again looking at the intervals. For a given value of $n$ we know from the above that the set of uniform values that would result in that value of $n$ lie on the interval $(F(n-1), F(n)]$, so to get a uniform sample from $n$ we just sample a uniform distribution over the interval. We achieve this by taking the uniform distribution to have a starting point on the left side of the interval and having width equal to the size of the interval which is exactly $P(N = n)$ which can be seen easily from above: $u = F(n - 1) + v P(N = n)$ where $v \sim \text{U}(0, 1)$. So, we get $u \sim \text{U}(F(n-1), F(n))$.

All of this allows us to convert discrete values into a uniform distribution. The important bit is that we essentially smear out each discrete value into a uniform over an interval using random sampling. If we just used the CDF directly we obviously cannot achieve a continuous uniform distribution. We do this below where we compute $F(n_i - 1)$ for every row and add that to $P(N = n_i)$ times some standard uniform samples to get what we need.

```python
# u_i = F(n_i - 1) + v_i p(n_i), v_i ~ U(0, 1), with N_i ~ Poisson(e_i lambda_i)
pit_counts = stats.poisson.cdf(counts[valid] - 1, lam[valid]) + np.random.default_rng(
    0
).random(valid.sum()) * stats.poisson.pmf(counts[valid], lam[valid])
# u_i = F(t_i), with T_i | N_i ~ Gamma(N_i alpha_i, mu_i / alpha_i)
pit_claims = stats.gamma.cdf(
    claims[claimant],
    counts[claimant] * alpha[claimant],
    scale=mu[claimant] / alpha[claimant],
)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, pit, title in [
    (
        axes[0],
        pit_counts,
        f"Claim count, randomised PIT ({pit_counts.size:,} policies)",
    ),
    (
        axes[1],
        pit_claims,
        f"Capped claim total given count ({pit_claims.size:,} claimants)",
    ),
]:
    ax.hist(
        pit,
        bins=20,
        range=(0, 1),
        density=True,
        color="#2a78d6",
        edgecolor="white",
        lw=2,
    )
    ax.axhline(1.0, color="0.4", lw=1, ls="--")
    ax.set_xlim(0, 1)
    ax.set_xlabel("PIT value")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("density")
axes[0].annotate(
    "uniform", (0.02, 1.0), xytext=(0, 4), textcoords="offset points", color="0.4"
)
plt.tight_layout()
plt.show()
```

{{< figure src="./xgboost_vector_output2_22_0.png" align=center >}}

We can see from this that our claim count model works quite well, however, the PIT graph for the severity component looks considerably less good. This is mainly due to clumping of total claim amounts around certain values:

```python
totals = claims[claimant]
amounts, n_policies = np.unique(totals, return_counts=True)
clumps = amounts[n_policies / totals.size > 0.02]
ZOOM = (1_090, 1_240)

grid = np.union1d(
    np.geomspace(totals.min(), totals.max(), 2_000), np.linspace(*ZOOM, 500)
)
# F(t) = (1 / n) sum_i Gamma(t; N_i alpha_i, mu_i / alpha_i), the model's pooled distribution of T_i | N_i
model_cdf = stats.gamma.cdf(
    grid[:, None],
    counts[claimant] * alpha[claimant],
    scale=mu[claimant] / alpha[claimant],
).mean(axis=1)
empirical_cdf = np.searchsorted(np.sort(totals), grid, side="right") / totals.size

fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1.4, 1])
for ax in (ax_full, ax_zoom):
    ax.plot(grid, model_cdf, color="#2a78d6", lw=1.8, label="model (pooled Gamma)")
    ax.step(grid, empirical_cdf, where="post", color="#eb6834", lw=1.8, label="actual")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.8)
    ax.set_axisbelow(True)

ax_full.axvspan(*ZOOM, color="0.9", lw=0, zorder=0)
ax_full.set_xscale("log")
ax_full.set_xlim(50, 25_000)
ax_full.set_ylim(0, 1)
ax_full.set_xlabel("capped claim total per claimant (log scale)")
ax_full.set_ylabel("share of claimants at or below")
ax_full.set_title(
    f"{np.isin(totals, clumps).mean():.0%} of claimants sit on {clumps.size} exact totals"
)
ax_full.legend(frameon=False, loc="upper left")

# 1,128.00 and 1,128.12 are one riser at this scale, so they share a label
for value in np.unique(np.round(clumps)):
    members = clumps[np.round(clumps) == value]
    ax_zoom.annotate(
        f"{' / '.join(f'{m:,.2f}'.removesuffix('.00') for m in members)}  ({np.isin(totals, members).mean():.0%})",
        (members.max(), (totals < members.min()).mean()),
        xytext=(5, 3),
        textcoords="offset points",
        va="bottom",
        color="0.3",
    )
ax_zoom.set_xlim(*ZOOM)
ax_zoom.set_ylim(0.25, 0.8)
ax_zoom.set_xlabel("capped claim total per claimant")
ax_zoom.set_title("Each clump is a jump no Gamma can make")
plt.tight_layout()
plt.show()
```

{{< figure src="./xgboost_vector_output2_24_0.png" align=center >}}

From the shape of the aggregated model distribution and the empirical CDF, you can easily see why the PIT graph looks the way it does: the entire shape of the empirical CDF looks quite different than the model predicted distribution because of the discrete jumps at certain total claim amount values. To rectify this you could add point masses to the model. The severity component would then become a mixed model, some probabilities of the claim amount being equal to some set of exact values (the jumps in the empirical CDF) plus the probability of the claim amount coming from a Gamma distribution.

Note, however, that these concerns about distributional accuracy do not matter if you only care about the mean prediction. If you look at the Gamma negative log-likelihood of one policy's contribution as a function of $\mu$, dropping any terms that don't include $\mu$ you get:
$$
\ell(\mu) = \alpha \left( N \ln(\mu) + \frac{T}{\mu} \right)
$$
taking the expectation taking claim counts $N$ and features $x$ as given and differentiating gives:
$$
\begin{align*}
\frac{\partial}{\partial \mu} \text{E}[\ell] &= \alpha \left( \frac{N}{\mu} - \frac{\text{E}[T \mid N, x]}{\mu^2} \right) = 0 \newline
&\rightarrow \mu^* = \frac{\text{E}[T \mid N, x]}{N}
\end{align*}
$$
So, solving the first-order condition for $\mu$ only depends on the expectation of the total claim amount. The influence of the point masses is here only through the expectation. This means that we are still consistently estimating the mean regardless of whether we get our distributional assumption completely correct. What we're losing mainly is finite-sample efficiency of the estimation of this expectation. Plus, we don't get consistent estimates for $\alpha$ and start to lose our distributional interpretations about quantiles, variance, etc.

This presents an interesting trade-off. [Gourieroux, Monfort and Trognon (1984)](http://dx.doi.org/10.2307/1913471) prove that you get a consistent estimate for the mean whenever the likelihood is part of the linear exponential family. These are distributions that can be expressed like this in terms of the mean $m$:
$$
f(t; m) = \exp\left( A(m) + B(t) + C(m)t \right)
$$
the reason is that the score function (first derivative) becomes linear in $t$ so it has zero expectation whenever $\text{E}[T] = m$ regardless of what $t$'s true distribution is.

However, something like the lognormal distribution is *not* in this family. The score function does not become linear in $t$. For the lognormal the maximum likelihood for the parameter $m$ goes to $\text{E}[\ln(T)]$. Jensen's inequality tells us that $\exp(m) \ne \text{E}[T]$, so you need a correction. *If* the underlying distribution is truly lognormal then the usual formula for the mean, $\exp \left( \mu + \frac{\sigma^2}{2} \right)$, is correct, however, this correction results in structural bias under distributional misspecification. [Duan (1983)](https://doi.org/10.1080/01621459.1983.10478017) provides a nonparametric correction that is consistent even under misspecification and also shows that the standard lognormal correction can be quite biased even under mild misspecification.

However, the nonlinearity in the lognormal does have advantages, namely that it downweights the tails more than a Gamma distribution does. This can mean that with data that has extreme tail observations the lognormal distribution can provide a lower mean squared error even though the mean is biased because of misspecification. This is a classic bias-variance tradeoff.

The capping we use here is designed to mitigate this exact concern. We cap the tails to make the Gamma well-behaved so we can avoid the bias issue of using a lognormal on the raw data. In general, this is a situation where the tail wags the dog. You can use a distribution that tames the tails like a lognormal and then use something like Duan's Smearing Estimator to try to recover an unbiased mean estimate in a way that reduces misspecification risk. Alternatively, you can cap the tails and then fit a linear exponential family distribution and avoid dealing with the bias issue, although this then requires a post-hoc adjustment for the capping.

Another thing to think about is heteroscedasticity. In the presence of heteroscedasticity the linear exponential family *still* estimates the mean consistently in an unbiased way. However, the lognormal does not. Notably, Duan's Smearing Estimator assumes homoscedasticity. If this doesn't hold you need to estimate a varying smearing correction for each data point, which takes you straight back to estimating the variance anyway, which may be infinite for uncapped claim amounts.

# Conclusion

This ended up getting into the mathematical weeds more than I anticipated given the relative simplicity of the underlying model, but I think this is interesting. The main point is that you can use XGBoost to effectively fit any model that has a diagonal Fisher Information matrix under some parameterization, and you can use some clever tricks like using the Fisher Information matrix to achieve this in a lot of cases.

The lesson about the mean estimation also turned out to be insightful. The tails of insurance claims have always led me to believe that the log-normal would be appropriate. However, the significance of the tails and their sparseness makes practical estimation of lognormal parameters very hard. Given the Generalized Pareto parameter we estimate at the start, claim amounts are very badly behaved, likely having infinite variance that makes estimating the mean very noisy even if it's technically finite. Trying to fit all of this into a single lognormal severity estimation seems challenging if not impossible if one cares about the reliability of the results.

I find it much better to cap claims to avoid the tail issue entirely and then use a distribution with an unbiased mean estimate. This nicely sidesteps concerns about misspecification because our estimate of the mean will be consistent regardless. You get to sidestep so many statistical pitfalls by capping and dealing with the tails separately: bias, heteroscedasticity, convergence, etc., etc. Once you assume any model will be misspecified and the presence of heteroscedasticity, which in my experience with empirical data are almost always good things to assume, modeling logs just seems like a bad idea.

You have to make so many more assumptions in order for the results to make sense. In order to get consistent estimates for the mean you have to either make a distributional assumption, a violation of which creates unavoidable bias even in the limit of infinite data, or use something like Duan's Smearing Estimator. However, for that to work you have to assume the residuals are homoscedastic. Either way, both methods require finite-sample estimates from data that likely has infinite variance, something I think is worth assuming for any data with tails enough to warrant taking logs in the first place, which dramatically reduces sample efficiency, driving noisy correction estimates.
