# CausalMixtures.jl: Model and Posterior Computation

*Version 1.0, December 2026. This is the reference for the model, the priors, the samplers and the estimands of CausalMixtures.jl, written so that the sampler can be reimplemented from it. It describes the code at commit `da3d541` of branch `sampler-rewrite`; where this document and the code differ, the code is right and this document is wrong. Appendix A lists every default, and Appendix B maps each formula to its function, file and line. The closed forms are checked against the code by `docs/checks/model_doc_checks.jl`. Items marked **[planned]** are not implemented.*

---

## Notation

| Symbol | Meaning |
|---|---|
| $i=1,\dots,n$ | units |
| $d_i\in\{0,1\}$ | observed treatment |
| $y_i$ | observed outcome, $y_i=d_iy_{1i}+(1-d_i)y_{0i}$ |
| $\mathbf w_i\in\mathbb R^{k_w}$ | covariates in the selection equation, with an intercept |
| $\mathbf x_i\in\mathbb R^{k_x}$ | covariates in the outcome equations, with an intercept |
| $\tilde{\mathbf w}_i,\tilde{\mathbf x}_i$ | the same covariates with the intercept column removed |
| $d_i^*$ | latent selection index |
| $\mathbf z_i=(d_i^*,y_{1i},y_{0i})'$ | latent vector of unit $i$ |
| $y_{\text{miss},i}$ | the unobserved potential outcome, $d_iy_{0i}+(1-d_i)y_{1i}$ |
| $\Sigma=[\sigma_{ab}]_{a,b=1}^3$ | error covariance of $(v,u_1,u_0)$, with $\sigma_{11}=1$ |
| $\sigma_{23}$ | $\mathrm{Cov}(u_1,u_0)$, called $\sigma_{10}$ in the econometrics literature |
| $\boldsymbol\delta,\ \Omega$ | $\boldsymbol\delta=(\sigma_{12},\sigma_{13})'$ and $\Omega=\mathrm{Cov}(u_1,u_0\mid v)$ (§2.3) |
| $c_i$ | cluster label of unit $i$ |
| $S_j=\{i:c_i=j\}$, $n_j=\lvert S_j\rvert$ | members of cluster $j$ and their number |
| $k$ | number of occupied clusters |
| $\mathbf a_j=(a_{d,j},a_{1,j},a_{0,j})'$ | intercepts of cluster $j$ |
| $\mathbf m,\ T=\mathrm{diag}(\tau_d^2,\tau_1^2,\tau_0^2)$ | mean and covariance of the cluster intercepts (§2.2) |
| $\mathbf r=(r_1,r_0)$ | the scale of the outcome block of $\Sigma$'s prior (§2.2) |
| $G_0$ | base measure of the Dirichlet process |
| $\alpha$ | concentration parameter |
| $N_p(\cdot\mid\mu,S)$ | $p$-variate normal density |
| $\Phi,\phi$ | standard normal cdf and pdf |
| $\mathrm{Gamma}(a,b)$, $IG(a,b)$ | shape $a$ and rate $b$; inverse gamma with density $\propto x^{-a-1}e^{-b/x}$ |

---

## 1. Model

### 1.1 Selection and potential outcomes

For unit $i$:

$$d_i^*=\mathbf w_i'\gamma+v_i,\qquad y_{1i}=\mathbf x_i'\beta_1+u_{1i},\qquad y_{0i}=\mathbf x_i'\beta_0+u_{0i},$$

$$d_i=\mathbf 1(d_i^*>0),\qquad y_i=d_iy_{1i}+(1-d_i)y_{0i}.$$

Stacking gives $\mathbf z_i=H_i\beta+\varepsilon_i$ with

$$H_i=\begin{pmatrix}\mathbf w_i'&0&0\\0&\mathbf x_i'&0\\0&0&\mathbf x_i'\end{pmatrix},\qquad \beta=(\gamma',\beta_1',\beta_0')',\qquad \varepsilon_i=(v_i,u_{1i},u_{0i})'\sim N_3(\mathbf 0,\Sigma),\quad\sigma_{11}=1.$$

Only $d_i$ and $y_i$ are observed. Both $d_i^*$ and $y_{\text{miss},i}$ are latent. With $k=1$ this is the Gaussian treatment model of Chib & Hamilton (2000).

### 1.2 Dirichlet process mixture

The parameters may vary across units:

$$\theta_i=(\beta_i,\Sigma_i)\mid G\sim G,\qquad G\sim\mathrm{DP}(\alpha,G_0).$$

Equivalently, units carry labels $c_i$ with a Chinese-restaurant-process prior, and cluster $j$ has parameters $\theta_j\sim G_0$, drawn independently. Conley et al. (2008) use the same construction for the errors of an instrumental-variable model.

Each unit's design is split into a cluster part and a global part:

$$\mathbf z_i=H^c_i\,\beta^c_{c_i}+H^g_i\,b+\varepsilon_i,\qquad \varepsilon_i\sim N_3(\mathbf 0,\Sigma_{c_i}).$$

There are two slope modes, set by `InputParams(slopes = ...)`:

- `:common` (the default): $H^c_i=I_3$, so $\beta^c_j=\mathbf a_j$ holds the cluster intercepts, and $H^g_i=\mathrm{blockdiag}(\tilde{\mathbf w}_i',\tilde{\mathbf x}_i',\tilde{\mathbf x}_i')$ carries slopes $b=(\tilde\gamma',\tilde\beta_1',\tilde\beta_0')'$ shared by all clusters;
- `:cluster`: $H^c_i=H_i$, every coefficient is cluster-specific, and the global part is empty.

The mixture weights do not depend on covariates, so $E[y_1\mid\mathbf x]$ and $E[y_0\mid\mathbf x]$ stay linear in $\mathbf x$. The flexibility is in the joint error distribution, which can be skewed, heavy-tailed or multimodal; in intercept heterogeneity, plus slope heterogeneity under `:cluster`; and in selection on unobservables that differs across clusters through $\Sigma_j$.

### 1.3 Identification

1. The latent index has no scale, so $\sigma_{11}=1$ in every cluster.
2. Under selection on unobservables, the outcome equations are identified only if $\mathbf w$ contains at least one variable excluded from $\mathbf x$. Without one, identification rests on functional form, which is weak here because the error distribution is the flexible part of the model.
3. A treated unit's observed-data likelihood involves $(\sigma_{12},\sigma_{22})$ and a control's involves $(\sigma_{13},\sigma_{33})$, so $\sigma_{23}$ never enters the likelihood. The data inform it only through the constraint $\Sigma\succ0$ (Poirier & Tobias 2003). Quantities that depend on the joint law of $(y_1,y_0)$ are therefore prior-sensitive (§4.2–4.3). Chib (2007) gives an analysis that avoids the joint law altogether.
4. A cluster whose members are almost all treated, or almost all controls, carries almost no information about its missing arm, so those parameters are set by the prior. The hierarchical intercept prior (§2.2) lets such clusters borrow strength from the others, and every fit records the share of units in clusters that are under 5% or over 95% treated (§4.4).
5. Cluster labels are exchangeable. Only label-invariant functionals, such as treatment effects, partition summaries and $\alpha$, are interpreted.

---

## 2. Priors

### 2.1 Scale

With `scale_data = (true, true)` the outcome and every covariate column with more than two distinct values are centred and divided by their sample standard deviation. Binary columns and the intercept are left unchanged. The priors below are calibrated for this standardized scale. Treatment effects are reported on the original scale by multiplying by $s_y=\mathrm{sd}(y)$. With `scale_data[1] = false`, $s_y=1$. The keyword constructor's default is `scale_data = (false, false)` (Appendix A), so a user must set it.

### 2.2 Base measure and hyperpriors

The defaults come from `setup_default_priors`, with keyword names given here in parentheses. All prior means are zero.

**Cluster intercepts.** With `hierarchical = true` (the default),

$$\mathbf a_j\mid\mathbf m,T\sim N_3(\mathbf m,T),\qquad \mathbf m\sim N_3(\boldsymbol\mu_m,V_m),\qquad \tau_l^2\sim IG(3,\,2s_l^2),\quad l\in\{d,1,0\},$$

where $\boldsymbol\mu_m=\mathbf 0$ and $V_m=\mathrm{diag}(s_d^2,s_1^2,s_0^2)$ are the intercept block of the fixed prior: $s_d=0.5$ (`sd_intercept_d`) and $s_1=s_0=1$ (`sd_intercept`). The prior mean of $\tau_l^2$ is $s_l^2$, so a cluster intercept has marginal prior variance $2s_l^2$. With `hierarchical = false` the intercepts have the fixed prior $\mathbf a_j\sim N_3(\mathbf 0,V_m)$. Under `slopes = :cluster` the hierarchy covers the intercept entries of $\beta^c_j$ only, and the per-cluster slopes keep their fixed prior.

**Slopes.** Under `:common`, $b\sim N(\mathbf 0,V_g)$ with probit slopes $N(0,0.5^2)$ (`sd_probit`) and outcome slopes $N(0,1)$ (`sd_outcome`). Under `:cluster`, every cluster draws its own slopes, probit $N(0,0.5^2)$ and outcome $N(0,0.5^2)$. The coefficients are independent a priori.

**Covariance.** $\Sigma_j$ has the inverse-Wishart prior $IW(\rho,\rho R)$ restricted to $\sigma_{11}=1$ (§2.3), with $\rho=10$ (`rho`) and $R=\mathrm{diag}(1/\rho,\,r_1,\,r_0)$. Its density on $\{\Sigma\succ0:\sigma_{11}=1\}$ is

$$p(\Sigma)\propto|\Sigma|^{-(\rho+4)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\rho R\,\Sigma^{-1})\big).$$

**The learned $\Sigma$ scale.** With `sigma_scale = :hier`, the default for `marginal` and `gaussian`, $r_1$ and $r_0$ are parameters with independent priors

$$r_l\sim\mathrm{Gamma}(a_r,b_r),\qquad a_r=2\ (\texttt{r\_shape}),\quad b_r=2/0.153\ (\texttt{r\_rate}),$$

so $E[r_l]=0.153$. The value `r` passed to `setup_default_priors` is then only the starting value. The scale enters $G_0$ through $\Omega_j\sim IW_2(\rho,\ \rho\,\mathrm{diag}(r_1,r_0))$ (§2.3), and every step that draws from $G_0$ (the auxiliary draws of the label step, the G0 draws in `effects` and `rand_ppd`) uses the current $\mathbf r$. Since $\boldsymbol\delta_j\mid\Omega_j$ does not involve $\mathbf r$, the full conditional given the $k$ occupied clusters is

$$r_l\mid\Omega_1,\dots,\Omega_k\sim\mathrm{Gamma}\Big(a_r+\tfrac{k\rho}2,\ b_r+\tfrac\rho2\textstyle\sum_{j=1}^k(\Omega_j^{-1})_{ll}\Big),$$

a Gibbs step (`update_sigma_scale!`). It needs a diagonal $R$. With `sigma_scale = :fixed`, $R$ is used as given. `setup_default_priors(raw; r = :auto)` is an empirical-Bayes option for `:fixed`: it runs per-arm least squares of $y$ on $\mathbf x$, takes the residual variances $\hat s_1^2,\hat s_0^2$ relative to $\mathrm{Var}(y)$, and sets $r_l=0.153\,\hat s_l^2/0.3$, clamped to $[0.01,0.5]$ (`auto_sigma_scale`). The samplers other than `marginal` and `gaussian` support only `:fixed`.

**Concentration.** $\alpha\sim\mathrm{Gamma}(2,2)$ (`alpha_shape`, `alpha_rate`), started at $\alpha=1$ (`alpha`). With `alpha_shape = 0`, $\alpha$ is fixed at `alpha`.

*Provenance.* C3 is the calibrated prior of Phase 2 (`docs/priors.md`). The earlier diffuse defaults put 92% of prior propensity mass outside $(0.05,0.95)$ and implied $\mathrm{sd}(y)\approx12$ for standardized data; C3 gives 6% and 1.1. The hierarchy is Phase 4d (`bench/phase4d.md`). The learned scale is Phase 6a' and became the default after tier 1 (`bench/phase6b.md`), where it raised mixture PATT coverage from 0.48 and 0.61 to 0.93 and 0.85. `sd_intercept_d = 1` reduces PATT bias (`bench/phase6c.md`) but adds 7–8 points to the stuck rate (`bench/phase6d.md`), so it stays 0.5.

### 2.3 The restricted inverse-Wishart and its sampler

Write $IW(\nu,S)$ for the law of $\Sigma$ when $\Sigma^{-1}$ is Wishart with $\nu$ degrees of freedom and scale $S^{-1}$, so that its $p\times p$ density is proportional to $|\Sigma|^{-(\nu+p+1)/2}\exp(-\tfrac12\mathrm{tr}(S\Sigma^{-1}))$.

**Sampler (Nobile 2000), `NobileWishart(nu, S)`.**

1. Reverse the coordinates so the constrained entry is last.
2. Let $L$ be the lower Cholesky factor of $S^{-1}$. Bartlett's decomposition writes $W=\Sigma^{-1}=LAA'L'$, with $A$ lower triangular, $A_{11}^2\sim\chi^2_\nu$, $A_{22}^2\sim\chi^2_{\nu-1}$ and off-diagonal entries $N(0,1)$.
3. Because $L$ and $A$ are triangular, the constrained diagonal entry of $\Sigma=W^{-1}$ equals $1/(L_{33}A_{33})^2$. It depends only on $A_{33}$, which is independent of the other entries of $A$.
4. Conditioning on $\sigma=1$ therefore fixes $A_{33}=1/L_{33}$, and the rest is drawn as usual.

The map $A_{33}\mapsto\sigma$ is one-to-one, so the conditioning is well defined. The draw is from $IW(\nu,S)$ conditioned on $\sigma_{11}=1$, with the density of §2.2 on that set. The cluster posterior given residuals $\mathbf e_i$ is the same family with $(\nu,S)=(\rho+n_j,\ \rho R+\sum_{i\in S_j}\mathbf e_i\mathbf e_i')$.

**The $(\boldsymbol\delta,\Omega)$ form.** Write $\Psi=\rho R$ and partition $\Sigma$ with $\sigma_{11}=1$ as

$$\Sigma=\begin{pmatrix}1&\boldsymbol\delta'\\ \boldsymbol\delta&\Omega+\boldsymbol\delta\boldsymbol\delta'\end{pmatrix},\qquad \Omega=\mathrm{Cov}(u_1,u_0\mid v).$$

The map $(\sigma_{12},\sigma_{13},\sigma_{22},\sigma_{23},\sigma_{33})\mapsto(\boldsymbol\delta,\Omega)$ has Jacobian 1, and $|\Sigma|=|\Omega|$. Expanding $\Sigma^{-1}$ by blocks gives

$$\mathrm{tr}(\Psi\Sigma^{-1})=\text{const}+\Psi_{11}(\boldsymbol\delta-\mathbf c)'\Omega^{-1}(\boldsymbol\delta-\mathbf c)+\mathrm{tr}(\Psi_{22\cdot1}\Omega^{-1}),\qquad \mathbf c=\Psi_{21}/\Psi_{11},\quad \Psi_{22\cdot1}=\Psi_{22}-\Psi_{21}\Psi_{12}/\Psi_{11}.$$

So the restricted density $|\Omega|^{-(\rho+4)/2}\exp(-\tfrac12\mathrm{tr}(\Psi\Sigma^{-1}))$ factors as $N_2(\boldsymbol\delta\mid\mathbf c,\Omega/\Psi_{11})$ times a density in $\Omega$. The normal factor has normalizing constant proportional to $|\Omega|^{1/2}$, so

$$\boldsymbol\delta\mid\Omega\sim N_2(\mathbf c,\ \Omega/\Psi_{11}),\qquad p(\Omega)\propto|\Omega|^{-(\rho+3)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\Psi_{22\cdot1}\Omega^{-1})\big),$$

that is, $\Omega\sim IW_2(\nu_\Omega,\Psi_{22\cdot1})$ with $\nu_\Omega=\rho$ in the convention above, and $E[\Omega]=\Psi_{22\cdot1}/(\rho-3)$. Under C3, $\Psi_{11}=1$, $\mathbf c=\mathbf 0$ and $\Psi_{22\cdot1}=\rho\,\mathrm{diag}(r_1,r_0)$, so $\boldsymbol\delta\mid\Omega\sim N_2(\mathbf 0,\Omega)$. The checks script confirms $\nu_\Omega=\rho$ by Monte Carlo (and rejects $\rho+1$), and the Geweke forward means agree: $E[\sigma_{22}]=2E[\Omega_{11}]=2\rho\cdot0.153/(\rho-3)=0.437$ (`bench/geweke_4d_long.md`). The obstacle to integrating $\Sigma$ out in closed form is therefore the independent prior on $\beta$, not the $\sigma_{11}$ restriction.

---

## 3. Posterior computation

The main sampler, `model = "marginal"` (Design A), is a partially collapsed Gibbs sampler. It integrates out $G$ (the Pólya-urn representation), integrates the cluster coefficients $\beta^c$ out of the label update, and handles new clusters with Neal's (2000) Algorithm 8 with $m=2$ auxiliary covariance draws. §3.1–3.8 are the steps of the default sweep, §3.9–3.11 the optional and burn-in steps, and §3.13 gives the order.

### 3.1 Cluster sufficient statistics

Let $\tilde{\mathbf z}_i=\mathbf z_i-H^g_ib$. Write $(\boldsymbol\mu_c,V_c)$ for the prior mean and covariance of $\beta^c$; with the hierarchy, its intercept block is $(\mathbf m,T)$ at their current values. Given $\Sigma_j$, $\beta^c_j$ has a conjugate normal posterior:

$$Q_j=V_c^{-1}+\sum_{i\in S_j}H^{c\prime}_i\Sigma_j^{-1}H^c_i,\qquad \mathbf r_j=V_c^{-1}\boldsymbol\mu_c+\sum_{i\in S_j}H^{c\prime}_i\Sigma_j^{-1}\tilde{\mathbf z}_i,\qquad \beta^c_j\mid\cdot\sim N(Q_j^{-1}\mathbf r_j,\ Q_j^{-1}).$$

Under `:cluster`, with $\mathbf h_{1i}=\mathbf w_i$ and $\mathbf h_{2i}=\mathbf h_{3i}=\mathbf x_i$,

$$\sum_{i\in S_j}H_i'\Sigma^{-1}H_i=\Big[(\Sigma^{-1})_{ab}\textstyle\sum_{i\in S_j}\mathbf h_{ai}\mathbf h_{bi}'\Big]_{a,b=1}^3,\qquad \sum_{i\in S_j}H_i'\Sigma^{-1}\tilde{\mathbf z}_i=\Big[\textstyle\sum_b(\Sigma^{-1})_{ab}\sum_{i\in S_j}\mathbf h_{ai}\tilde z_{bi}\Big]_{a=1}^3.$$

So each cluster keeps only $\sum\mathbf w\mathbf w'$, $\sum\mathbf w\mathbf x'$, $\sum\mathbf x\mathbf x'$ and $\sum\mathbf h\tilde{\mathbf z}'$, none of which depend on $\Sigma$, and adding or removing a unit costs $O(K_c^2)$ with $K_c=\dim\beta^c$. Under `:common`, $Q_j=V_c^{-1}+n_j\Sigma_j^{-1}$ and $\mathbf r_j=V_c^{-1}\boldsymbol\mu_c+\Sigma_j^{-1}\sum_{i\in S_j}\tilde{\mathbf z}_i$, both of dimension 3.

### 3.2 Collapsed predictive

Integrating $\beta^c$ against its cluster posterior without unit $i$ gives

$$p(\tilde{\mathbf z}_i\mid\text{rest of }j,\Sigma_j)=N_3\big(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{ij},\ S_{ij}\big),\qquad \boldsymbol\mu_{ij}=H^c_iQ_{j,-i}^{-1}\mathbf r_{j,-i},\quad S_{ij}=\Sigma_j+H^c_iQ_{j,-i}^{-1}H^{c\prime}_i.$$

For an auxiliary cluster with $\Sigma^{\text{aux}}$ drawn from $G_0$ (with the current $\mathbf r$), the prior replaces the cluster posterior: $\boldsymbol\mu=H^c_i\boldsymbol\mu_c$ and $S=\Sigma^{\text{aux}}+H^c_iV_cH^{c\prime}_i$.

### 3.3 Label update (R2)

The default label step (`label_step = :r2`) draws $(c_i,d_i^*,y_{\text{miss},i})$ jointly for each unit in turn, scoring each candidate cluster on the observed data only. For unit $i$:

1. Remove $i$ from its cluster. If the cluster is now empty, its $\Sigma$ becomes auxiliary slot 1 and the other slot is a fresh draw from $G_0$; otherwise both slots are fresh draws.
2. Let $o=2$ if $d_i=1$ and $o=3$ otherwise, $s_i=2d_i-1$, $\mathbf g_i=H^g_ib$ the global part of $\mathbf z_i$ (zero under `:cluster`), and $\tilde y_i=y_i-g_{i,o}$. Treatment means $\tilde z_{d}>-g_{i,d}$. Marginalizing the predictive $N_3(\boldsymbol\mu,S)$ of a candidate cluster over the missing coordinate, and over $\tilde z_d$ on the side that agrees with $d_i$, gives
$$p(d_i,\tilde y_i\mid\boldsymbol\mu,S)=N\big(\tilde y_i\mid\mu_o,S_{oo}\big)\;\Phi\!\left(s_i\,\frac{\mu_d+g_{i,d}+S_{do}S_{oo}^{-1}(\tilde y_i-\mu_o)}{\sqrt{S_{dd}-S_{do}^2/S_{oo}}}\right).$$
3. Sample $c_i$ with
$$\Pr(c_i=j)\propto n_{-i,j}\,p(d_i,\tilde y_i\mid\boldsymbol\mu_{ij},S_{ij}),\qquad \Pr(c_i=\text{aux }l)\propto\frac{\alpha}{m}\,p(d_i,\tilde y_i\mid\boldsymbol\mu_{il},S_{il}),\quad l=1,2.$$
4. From the chosen cluster's predictive, draw $\tilde z_{d,i}$ from $N\big(\mu_d+S_{do}S_{oo}^{-1}(\tilde y_i-\mu_o),\ S_{dd}-S_{do}^2/S_{oo}\big)$ truncated to $(-g_{i,d},\infty)$ if $d_i=1$ and to $(-\infty,-g_{i,d})$ otherwise, then draw $y_{\text{miss},i}$ from the predictive's normal conditional given $(\tilde z_{d,i},\tilde y_i)$. Set $\mathbf z_i=\tilde{\mathbf z}_i+\mathbf g_i$. This is the same as drawing $d_i^*$ truncated at 0.
5. If an auxiliary slot was chosen, open a cluster with its $\Sigma$. Its $\beta^c$ is set in step (ii) of the sweep before anything uses it.

Scoring on the observed data removes the label move's dependence on the unit's previously imputed $y_{\text{miss},i}$, which carries the old cluster's $\sigma_{23}$ and made labels sticky. Some dependence on $\sigma_{23}$ remains through $Q_{j,-i}$, built from the other members' latent data. The option `label_step = :augmented` scores $N_3(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{ij},S_{ij})$ on the current latent data and leaves them unchanged.

**Validity.** Algorithm 8 leaves the conditional law of $c_i$ invariant given everything except $\beta^c$ (Neal 2000). It needs only that cluster parameters be i.i.d. from $G_0$, and $G_0=G_{0,\beta}\times G_{0,\Sigma}$ factorizes, so $\beta^c$ is integrated analytically while $\Sigma$ is auxiliary. R2 is a block Gibbs update of $(c_i,d_i^*,y_{\text{miss},i})$ under the same marginalization. Because every $\beta^c_j$ is redrawn from its full conditional (§3.4) before any step conditions on it, the sweep is a valid partially collapsed Gibbs sampler (van Dyk & Park 2008).

*Provenance.* R2 is Phase 4b (`bench/phase4b.md`). Its first version omitted the shift $g_{i,d}$; the Geweke test caught it under `:common` (|z| = 62). R2 raised effect ESS by 1.8–3.8×.

### 3.4 Cluster coefficients, shared slopes and covariances

Each is drawn from its full conditional (Gibbs):

- $\beta^c_j\sim N(Q_j^{-1}\mathbf r_j,Q_j^{-1})$ for every occupied cluster (`update_marginal_coefs!`);
- under `:common`, $b\sim N(P^{-1}\mathbf s,P^{-1})$ (`update_global_slopes!`), with
$$P=V_g^{-1}+\sum_iH^{g\prime}_i\Sigma_{c_i}^{-1}H^g_i,\qquad \mathbf s=V_g^{-1}\boldsymbol\mu_g+\sum_iH^{g\prime}_i\Sigma_{c_i}^{-1}\big(\mathbf z_i-H^c_i\beta^c_{c_i}\big),$$
  accumulated per cluster with the identity of §3.1;
- $\Sigma_j\sim IW\big(\rho+n_j,\ \rho R+\sum_{i\in S_j}\mathbf e_i\mathbf e_i'\big)$ restricted to $\sigma_{11}=1$, where $\mathbf e_i=\mathbf z_i-H^c_i\beta^c_j-H^g_ib$ and $R$ holds the current $\mathbf r$ (`update_marginal_sigmas!`).

### 3.5 Collapsed $\sigma_{23}$ step (R3), an option

With `sigma23_step = true`, after the $\Sigma$ step each cluster's $\sigma_{23}$ is drawn with $y_{\text{miss}}$ integrated out. The likelihood of $(d^*,y_{\text{obs}})$ then does not involve $\sigma_{23}$, so its full conditional is the prior conditional

$$p(\sigma_{23,j}\mid\cdot)\propto|\Sigma_j|^{-(\rho+4)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\rho R\,\Sigma_j^{-1})\big)\quad\text{on}\quad\big|\sigma_{23}-\sigma_{12}\sigma_{13}\big|<\sqrt{(\sigma_{22}-\sigma_{12}^2)(\sigma_{33}-\sigma_{13}^2)},$$

the interval where $\Sigma_j\succ0$. It is drawn by slice sampling with shrinkage from the full bounded interval (Neal 2003), which is exact, and then $y_{\text{miss}}$ of every member is redrawn from §3.6 given $(d^*,y_{\text{obs}})$. This marginalize-then-redraw step is a valid partially collapsed update: nothing after it conditions on the old $y_{\text{miss}}$.

*Provenance.* R3 is Phase 4c (`bench/phase4c.md`). It is valid (Geweke and unit tests) but did not improve ATE mixing in any sampler: $\sigma_{23}$ is not the bottleneck. It is off by default.

### 3.6 Latent data given parameters

Write $m_d=\mathbf w_i'\gamma$, $m_1=\mathbf x_i'\beta_1$ and $m_0=\mathbf x_i'\beta_0$, using the cluster's coefficients plus the global part. Each member's missing outcome is drawn first (`update_latent!`). For a treated unit ($y_{0i}$ missing):

$$y_{0i}\mid d_i^*,y_{1i}\sim N\big(m_0+c_{0d}(d_i^*-m_d)+c_{0y}(y_{1i}-m_1),\ \omega_0\big),$$

$$c_{0d}=\frac{\sigma_{22}\sigma_{13}-\sigma_{23}\sigma_{12}}{\sigma_{22}-\sigma_{12}^2},\quad c_{0y}=\frac{\sigma_{23}-\sigma_{13}\sigma_{12}}{\sigma_{22}-\sigma_{12}^2},\quad \omega_0=\sigma_{33}-\frac{\sigma_{13}^2\sigma_{22}-2\sigma_{12}\sigma_{13}\sigma_{23}+\sigma_{23}^2}{\sigma_{22}-\sigma_{12}^2}.$$

Controls are symmetric: swap the indices $2\leftrightarrow3$ and the arms $1\leftrightarrow0$. The selection index is then drawn from

$$d_i^*\mid y_{1i},y_{0i}\sim N\big(m_d+s_1(y_{1i}-m_1)+s_0(y_{0i}-m_0),\ \omega_d\big),$$

truncated to $(0,\infty)$ if $d_i=1$ and to $(-\infty,0]$ otherwise, where

$$s_1=\frac{\sigma_{33}\sigma_{12}-\sigma_{23}\sigma_{13}}{D},\quad s_0=\frac{\sigma_{22}\sigma_{13}-\sigma_{23}\sigma_{12}}{D},\quad \omega_d=1-\frac{\sigma_{12}^2\sigma_{33}-2\sigma_{12}\sigma_{13}\sigma_{23}+\sigma_{13}^2\sigma_{22}}{D},\quad D=\sigma_{22}\sigma_{33}-\sigma_{23}^2.$$

Both are Gibbs steps.

### 3.7 Concentration parameter

Following Escobar & West (1995), draw $\eta\mid\alpha,k\sim\mathrm{Beta}(\alpha+1,n)$, then $\alpha$ from the mixture

$$\pi_\eta\,\mathrm{Gamma}(a+k,\ b-\log\eta)+(1-\pi_\eta)\,\mathrm{Gamma}(a+k-1,\ b-\log\eta),\qquad \frac{\pi_\eta}{1-\pi_\eta}=\frac{a+k-1}{n(b-\log\eta)},$$

with $(a,b)=(2,2)$ and the component chosen at random. The step is skipped when `alpha_shape = 0`.

### 3.8 Intercept hyperparameters

With `hierarchical = true`, given the $k$ occupied clusters' intercepts, each coordinate $l\in\{d,1,0\}$ is updated as

$$m_l\sim N\Big(P_l^{-1}\big(\mu_{m,l}/V_{m,l}+\textstyle\sum_ja_{l,j}/\tau_l^2\big),\ P_l^{-1}\Big),\qquad P_l=1/V_{m,l}+k/\tau_l^2,$$

then, with the new $\mathbf m$,

$$\tau_l^2\sim IG\big(3+\tfrac k2,\ 2s_l^2+\tfrac12\textstyle\sum_j(a_{l,j}-m_l)^2\big).$$

These are two Gibbs steps (`update_hyper!`). The new $(\mathbf m,T)$ becomes the intercept block of $(\boldsymbol\mu_c,V_c)$ for the next sweep, including the auxiliary predictives of §3.2.

### 3.9 The ridge block, an option

With `ridge_block = true`, the $\Sigma$ step of §3.4 is replaced, per cluster, by a joint draw in the $(\boldsymbol\delta,\Omega)$ form of §2.3. Given the latent data, $d^*_i\sim N(m_d,1)$ involves neither the outcome coefficients nor $(\boldsymbol\delta,\Omega)$, and $(y_{1i},y_{0i})\mid d_i^*$ is bivariate normal with mean $(m_1,m_0)+\boldsymbol\delta v_i$, $v_i=d_i^*-m_d$, and covariance $\Omega$. So:

1. the cluster's outcome coefficients $B$ and $\boldsymbol\delta$ are drawn jointly given $\Omega$ from their Gaussian full conditional, a two-equation regression on $(\mathbf x_i,v_i)$ with prior $B\sim N$ (the conditional of the cluster prior given the selection coefficients) and $\boldsymbol\delta\mid\Omega\sim N(\mathbf c,\Omega/\Psi_{11})$;
2. then $\Omega\mid B,\boldsymbol\delta\sim IW_2\big(\rho+n_j+1,\ \Psi_{22\cdot1}+E'E+\Psi_{11}(\boldsymbol\delta-\mathbf c)(\boldsymbol\delta-\mathbf c)'\big)$, with $E$ the $n_j\times2$ residuals, the $+1$ and the last term coming from the prior of $\boldsymbol\delta$.

Both are Gibbs steps. In `gaussian`, $\beta\mid\Sigma$ is drawn first and the ridge block follows.

*Provenance.* Phase 4f (`bench/phase4f.md`). The block is valid but gave no mixing gain: given the latent data, the intercepts and $\sigma_{1k}$ are nearly uncorrelated, and the slow coupling is between $\theta$ and $(d^*,y_{\text{miss}})$. It is off by default.

### 3.10 The collapsed observed-data move

This is the move set by `collapsed_move`. Its default is `:all` for `marginal` and `gaussian`, and the other samplers do not implement it. It updates the parameters that couple most strongly with the latent data while those data are integrated out, then redraws the latent data.

**Block and target.** For each occupied cluster $j$ the move updates $\theta_j=(a_{1,j},a_{0,j},\boldsymbol\delta_j)$ under `:outcome`, or $\theta_j=(a_{d,j},a_{1,j},a_{0,j},\boldsymbol\delta_j)$ under `:all`, the $a$'s being the intercept entries of the cluster's coefficients. It holds $\Omega_j$ fixed, and with it every slope (including $b$), $a_{d,j}$ under `:outcome`, the labels, $\alpha$, $(\mathbf m,T)$, $\mathbf r$ and the other clusters. The latent data $(d^*_i,y_{\text{miss},i})_{i\in S_j}$ are integrated out. The target is

$$\log\pi(\theta_j)=\log N\big(\mathbf a^{\text{blk}}_j\mid\mathbf m_I,V_I\big)+\log N_2\big(\boldsymbol\delta_j\mid\mathbf c,\Omega_j/\Psi_{11}\big)+\sum_{i\in S_j}\ell_i(\theta_j)+\text{const},$$

where $N(\mathbf m_I,V_I)$ is the conditional of the block's intercepts given the cluster's other coefficients under the current prior of $\beta^c$ (with the hierarchy, independent $N(m_l,\tau_l^2)$; in `gaussian`, the fixed prior), $\boldsymbol\delta\mid\Omega$ is the factor of §2.3 with the current $\mathbf r$, and $\ell_i$ is the observed-data (Heckman 1979) log-likelihood with $s_i=\mathbf w_i'\gamma_j$ on the full coefficient vector:

$$\ell_i=\begin{cases}\log N(y_i\mid m_1,\sigma_{22})+\log\Phi\Big(\dfrac{s_i+(\sigma_{12}/\sigma_{22})(y_i-m_1)}{\sqrt{1-\sigma_{12}^2/\sigma_{22}}}\Big),&d_i=1,\\[2ex]\log N(y_i\mid m_0,\sigma_{33})+\log\Phi\Big(-\dfrac{s_i+(\sigma_{13}/\sigma_{33})(y_i-m_0)}{\sqrt{1-\sigma_{13}^2/\sigma_{33}}}\Big),&d_i=0.\end{cases}$$

Here $\sigma_{kk}=\Omega_{kk}+\delta_k^2$ moves with $\boldsymbol\delta$, and $\sigma_{23}=\Omega_{12}+\delta_1\delta_2$. With $\Omega_j$ fixed, the IW$_2$ factor of $\Omega_j$ is a constant and $(\mathbf a,\boldsymbol\delta)$ are moved in their own coordinates, so no Jacobian enters.

**Steps.** For each occupied cluster:

1. Propose $\theta'=\theta+\lambda U^{-1}\mathbf e$, $\mathbf e\sim N(\mathbf 0,I)$, where $U'U=n_jC^{-1}+P_{\text{prior},j}$ and $P_{\text{prior},j}=\mathrm{blockdiag}(V_I^{-1},\ \Psi_{11}\Omega_j^{-1})$. The proposal covariance is $S_j=\lambda^2(n_jC^{-1}+P_{\text{prior},j})^{-1}$, where $C^{-1}$ is a per-unit information matrix shared by all clusters.
2. Accept with probability $\min\{1,\pi(\theta')/\pi(\theta)\}$. $S_j$ depends only on what the move holds fixed and on $(C^{-1},\lambda)$, so the proposal is symmetric.
3. Repeat steps 1–2 `collapsed_steps` times (default 1).
4. Accepted or not, redraw every member's latent data jointly from $p(d^*_i,y_{\text{miss},i}\mid y_i,d_i,\theta_j,\Sigma_j)$: $d^*_i$ from its normal conditional given $y_i$ (with $y_{\text{miss}}$ integrated out), truncated to the side of 0 given by $d_i$, then $y_{\text{miss},i}$ given $(d^*_i,y_i)$. This is step 4 of §3.3 with the unit's full mean and no shift.

**Validity.** Write $L$ for the members' latent data and $\pi(\theta,L)=\pi(\theta)\,p(L\mid\theta)$ for the conditional of $(\theta_j,L)$ given everything else; $\pi(\theta)$ above is its $\theta$-marginal. The MH steps leave $\pi(\theta)$ invariant, and the exact redraw $L\sim p(L\mid\theta)$ then restores $\pi(\theta,L)$ whatever $L$ was, so several MH steps followed by one redraw are valid. This is a partially collapsed step: the redraw overwrites all of $L$, and nothing after the move conditions on the old latent data.

**Adaptation.** $C^{-1}$ starts at $I$ and $\lambda$ at 1. During sweeps $1,\dots,A$ of the chain, with $A$ = `collapsed_adapt` (default 1000) counted over `dpm!` calls:

- after each MH step, $\log\lambda\leftarrow\log\lambda+t^{-0.6}\big(\min(1,\pi(\theta')/\pi(\theta))-0.30\big)$, a Robbins–Monro recursion (Robbins & Monro 1951) toward acceptance 0.30, with $t$ the number of adaptive steps so far;
- on every 10th adaptive sweep, before proposing, for each cluster with $n_j\ge10$, the Hessian $H$ of $\sum_{i\in S_j}\ell_i$ at the current $\theta_j$ is computed by central differences (step $10^{-3}$); if $-H/n_j$ is finite and positive definite, it is averaged into $C^{-1}$ (a running mean over the accepted Hessians).

From sweep $A+1$ on, $(C^{-1},\lambda)$ are frozen and the kernel is the fixed one above. The adaptive sweeps use the current state to set the proposal, so they do not leave $\pi$ invariant (Andrieu & Thoms 2008; Roberts & Rosenthal 2009). They are burn-in: discard at least the first $A$ sweeps. `dpm!` warns while the chain has not passed sweep $A$, and `effects` warns when its `burn` keeps a draw from an adaptive sweep. `collapsed_acceptance(state)` reports the acceptance rate after adaptation and the frozen proposal.

**Restriction.** The move needs an intercept in both formulas. `dpm_init` throws otherwise, for `marginal` and `gaussian` alike. Without intercepts, pass `collapsed_move = :none`. In `marginal`, `slopes = :common` and `hierarchical = true` need both intercepts as well, so such a model also needs `slopes = :cluster` and `hierarchical = false`.

*Provenance.* Phase 4g (`bench/phase4g.md`, `bench/geweke_4g_long.md`). On unimodal data the move gave 2–6× effect ESS for 6–25% more time. It became the `marginal` default in Phase 6e (`bench/phase6e.md`: 2.1–3.8× ESS on 20 weak-IV datasets, R-hat > 1.1 in 12 → 0 of them) and the `gaussian` default in Phase 6f (`bench/phase6f.md`: bottleneck ESS per second 1.37–1.88× in each of the four data families the rule covered).

### 3.11 The burn-in hold

`burnin_hold` holds the shared slopes and the intercept hyperparameters fixed at the start of the chain. Its default `:auto` gives $H=500$ held sweeps for `model = "marginal"` with `slopes = :common` and `hierarchical = true`, and $H=0$ otherwise (`hold_sweeps`). An integer sets $H$ directly; an integer above 0 outside that scope is an error.

**What is held.** Before the chain's first sweep, the sampler computes a one-cluster fit. It copies the state, puts every unit in one cluster, draws that cluster's $\theta$ from the prior as the initial state does (§3.12), and runs 300 sweeps without the label step, numbered 1 to 300 so that its own collapsed move adapts. The fit is the average of $b$, $\mathbf m$ and $\tau^2$ over sweeps 101–300. Its random numbers come from `Xoshiro(rand(rng, UInt64))`, so the fit takes one draw from the chain's generator. The chain's $b$ (in every cluster), $\mathbf m$ and $\tau^2$ are set to the fit. During sweeps $1,\dots,H$ the steps that update $b$ (§3.4) and $(\mathbf m,T)$ (§3.8) are skipped; every other step runs as usual.

**Why the stationary distribution is untouched.** The held sweeps are not draws from the posterior and must be discarded. From sweep $H+1$ on, every sweep is the standard kernel, which leaves the posterior invariant. The chain is therefore the standard chain started from the state at sweep $H$, and the hold changes only that starting state. Convergence and the limiting distribution are those of the standard kernel.

**Burn-in rule.** With the defaults, discard the first $\max(A,H)=\max(1000,500)=1000$ sweeps. `dpm!` and `effects` warn when fewer are discarded. If $H\ge A>0$ with the move on, `dpm_init` warns (`warn_hold_adapt`): the move's adaptation then happens entirely during the hold, so the frozen proposal is tuned to the held state. That chain is still valid.

If `burnin_hold` is set after the chain has started, or the first call ran with `test = true`, no fit is computed, and the remaining sweeps numbered $\le H$ hold $b$ and $(\mathbf m,T)$ at their current values.

*Provenance.* Phase 7 (`bench/phase7_diag.md`, `bench/phase7_confirm.md`, `bench/phase7_stage6.md`). Chains on mixture data at $n=2000$ were either slow or trapped in an early transient with a treatment-separated cluster. The hold removed almost all traps (reps with a trapped chain: 14 of 100 → 0 of 100) and lowered the stuck rate from 0.37 to 0.28. It costs 1–2% per chain.

### 3.12 Initial state

`dpm_init(raw, priors, params; rng)` sets:

- the labels uniformly on $\{1,\dots,J\}$ with $J$ = `priors.prior_dp.J` (20 by default), then, for `marginal` and `dpm`, the occupied labels renumbered $1,\dots,k$;
- each cluster's $\beta_j\sim N(\boldsymbol\mu,V_0)$ and $\Sigma_j\sim IW(\rho,\rho R)$ restricted, from the prior with the priors' $R$; in `marginal`, the shared $b$ is cluster 1's draw of the slopes;
- $(\mathbf m,T)=(\boldsymbol\mu_m,V_m)$, the hyperprior means; $\mathbf r=(R_{22},R_{33})$; $\alpha$ = `alpha`;
- $d_i^*$ from $N(0,1)$ truncated to agree with $d_i$, and $y_{1i}=y_{0i}=y_i$;
- for the collapsed move, $C^{-1}=I$ and $\lambda=1$.

The hold's fit (§3.11) is computed at the first `dpm!` call.

### 3.13 One sweep

`marginal`, in the order of `marginal_sweep!`:

| Step | Update | Status | Section |
|---|---|---|---|
| 0 | Set the prior of $\beta^c$ from the current $(\mathbf m,T)$ | with `hierarchical = true` (default) | 3.8 |
| (i) | Labels with $\beta^c$ integrated out: R2, jointly with $d^*$ and $y_{\text{miss}}$ | default; `label_step = :augmented` option | 3.3 |
| (ii) | $\beta^c_j$ for every occupied cluster | always | 3.4 |
| (iii) | Shared slopes $b$ | `:common`; skipped during the hold | 3.4, 3.11 |
| (iv) | $\Sigma_j$ | default; replaced by the ridge block with `ridge_block = true` | 3.4, 3.9 |
| (iv'') | Collapsed move and latent redraw, per cluster | default `:all`; adapts in sweeps $1..A$ | 3.10 |
| (iv') | $\sigma_{23,j}$ with $y_{\text{miss}}$ integrated out, then $y_{\text{miss}}$ (R3) | option `sigma23_step = true` | 3.5 |
| (v) | Latent refresh: $y_{\text{miss}}$, then $d^*$, per cluster | always | 3.6 |
| (vi) | $\alpha$ | unless `alpha_shape = 0` | 3.7 |
| (vii) | $\mathbf m$, then $\tau^2$ | `hierarchical = true`; skipped during the hold | 3.8 |
| (viii) | $\mathbf r$ | `sigma_scale = :hier` (default) | 2.2 |

`gaussian` ($k=1$, `update_gaussian_params!`) has no labels, no $\alpha$ and no hierarchy. Its sweep is: $\Sigma\mid\beta$ then $\beta\mid\Sigma$ (or $\beta\mid\Sigma$ then the ridge block); the collapsed move; R3 if on; the latent refresh; $\mathbf r$ if `:hier`.

The Geweke harness runs a rotation of each sweep that starts with the latent steps, so that the statistics see their output (§5.1). A rotation of a valid sweep is valid.

The label step costs $O\big(n(k+m)K_c^2\big)$ per sweep, with $K_c=3$ under `:common`; the other steps cost $O(nK^2)$ with $K=\dim\beta$. The collapsed move adds one pass over the members per MH step, plus the Hessians during adaptation; in Phase 4g it added 6–25% to the time per sweep.

### 3.14 Other samplers in the package

- `gaussian`: the $k=1$ benchmark with prior $\beta\sim N(\boldsymbol\mu,V_0)$ as given (no hierarchy), sweep as in §3.13. `dpm_init` resets $J$ to 1, with a warning, when the priors have $J\ne1$. Maintained, with the move and `:hier` on by default.
- `blocked`: truncated stick-breaking (Ishwaran & James 2001) with $J=20$. Labels are drawn with weights $w_jN_3(\mathbf z_i\mid H_i\beta_j,\Sigma_j)$ on the augmented data; then $v_j\sim\mathrm{Beta}(1+n_j,\ \alpha+\sum_{l>j}n_l)$ for $j<J$, $v_J=1$, $w_j=v_j\prod_{l<j}(1-v_l)$; then $\theta_j$ from the prior for empty components and by $\Sigma\mid\beta$, $\beta\mid\Sigma$ for occupied ones, with the latent refresh; then $\alpha\mid v\sim\mathrm{Gamma}\big(a+J-1,\ b-\sum_{j<J}\log(1-v_j)\big)$. Its chains disagree on $k$ (R-hat about 1.3, `bench/phase4a.md`), so it is a cross-check for treatment effects only. It supports only the fixed prior, `sigma_scale = :fixed` and no move.
- `dpm`: the original Pólya-urn sampler, superseded by Design A. Its new-cluster weight is $\alpha N_3(\mathbf z_i\mid H_i\beta^*,\Sigma^*)$ with $(\beta^*,\Sigma^*)$ drawn from the posterior given $\mathbf z_i$ alone, not the prior predictive $\alpha\int N_3(\mathbf z_i\mid\theta)\,dG_0(\theta)$, so it does not target the posterior (`docs/sampler_review.md`). It is still the keyword constructor's default `model` (Appendix A).
- `fmn`: a legacy finite mixture with $J$ components and $\mathrm{Dir}(\alpha/J,\dots,\alpha/J)$ weights integrated out: label weights $(n_{-i,j}+\alpha/J)\,N_3(\mathbf z_i\mid H_i\beta_j,\Sigma_j)$, with $\alpha$ fixed.

---

## 4. Estimands

### 4.1 Per-draw treatment effects

`effects(out, input; burn, n_g0 = 20, weights = :dirichlet)` computes, for each saved draw $t$ after `burn`, a mixture $\sum_j\pi_jN_3(H\beta_j,\Sigma_j)$ and three effects from it.

**Weights.** For `marginal` and `dpm`, $(\pi_1,\dots,\pi_k,\pi_0)\sim\mathrm{Dir}(n_1,\dots,n_k,\alpha)$ over the occupied clusters (`weights = :mean` uses the Dirichlet mean instead). $\pi_0$ is the mass of $G$ off the occupied atoms. It is split equally over $n_{g0}$ fresh draws from $G_0$, each with weight $\pi_0/n_{g0}$; `n_g0 = 0` drops it. In `marginal`, a $G_0$ draw takes $\beta^c\sim N(\boldsymbol\mu_c,V_c)$ with the draw's $(\mathbf m,T)$, the draw's $b$, and $\Sigma\sim IW(\rho,\rho R^{(t)})$ with the draw's $\mathbf r$. In `dpm`, it takes $\beta\sim N(\boldsymbol\mu,V_0)$ and the priors' $R$. `blocked` uses the stick weights, `fmn` uses $n_j/n$, and `gaussian` uses $\pi_1=1$.

**Effects.** Let $\Delta_j(\mathbf x)=\mathbf x'(\beta_{1j}-\beta_{0j})$ and $s_j=\mathbf w'\gamma_j$. With $\sigma_{11}=1$, $E[u_k\mid v>-s]=\sigma_{1k}\phi(s)/\Phi(s)$ and $E[u_k\mid v<-s]=-\sigma_{1k}\phi(s)/(1-\Phi(s))$, so the mixture's effects on the treated and untreated at $(\mathbf x,\mathbf w)$ are

$$\mathrm{TT}(\mathbf x,\mathbf w)=\frac{\sum_j\pi_j\Phi(s_j)\big[\Delta_j(\mathbf x)+(\sigma_{12,j}-\sigma_{13,j})\phi(s_j)/\Phi(s_j)\big]}{\sum_j\pi_j\Phi(s_j)},$$

$$\mathrm{TUT}(\mathbf x,\mathbf w)=\frac{\sum_j\pi_j\big(1-\Phi(s_j)\big)\big[\Delta_j(\mathbf x)-(\sigma_{12,j}-\sigma_{13,j})\phi(s_j)/(1-\Phi(s_j))\big]}{\sum_j\pi_j\big(1-\Phi(s_j)\big)}.$$

The per-draw estimands, on the original $y$ scale, are

$$\mathrm{PATE}^{(t)}=s_y\sum_j\pi_j\,\bar{\mathbf x}'(\beta_{1j}-\beta_{0j}),\qquad \mathrm{PATT}^{(t)}=\frac{s_y}{n_1}\sum_{i:d_i=1}\mathrm{TT}(\mathbf x_i,\mathbf w_i),\qquad \mathrm{PATU}^{(t)}=\frac{s_y}{n_0}\sum_{i:d_i=0}\mathrm{TUT}(\mathbf x_i,\mathbf w_i),$$

with $\bar{\mathbf x}=\frac1n\sum_i\mathbf x_i$ and $n_1,n_0$ the numbers of treated and untreated units. "Population" means the population of units drawn from the fitted mixture $G$, including the mass off the occupied clusters, with covariates distributed as in the sample: PATE is $\frac1n\sum_iE_G[y_1-y_0\mid\mathbf x_i]$, and PATT and PATU average over the treated and untreated units' own $(\mathbf x_i,\mathbf w_i)$. They are not sample effects, which would condition on each unit's own errors. Centering cancels in a difference, so the scale factor $s_y$ is all that maps back to the original units. Under `:common`, $\Delta_j(\mathbf x)=(a_{1,j}-a_{0,j})+\tilde{\mathbf x}'(\tilde\beta_1-\tilde\beta_0)$. The sums over $j$ do not depend on the labels and the $G_0$ draws are exchangeable, so the effects are label-invariant.

With saved latent draws (`latent_thin > 0`), `effects` also returns the sample effects SATT and SATU: $s_y$ times the mean of $y_{1i}-y_{0i}$ over the treated and over the untreated units, with the observed outcome against the imputed counterfactual.

`effects_summary` pools the per-draw values over chains and reports the mean, sd and quantiles, which are credible intervals, with bulk ESS and R-hat (§4.4) over the chains cut to a common length.

### 4.2 Predictive distribution of individual gains

`rand_ppd(out, input, xnew, wnew)` draws, for each saved draw $t$, the latent triple of a new unit. In `marginal` it picks an occupied cluster with probability $\propto n_j$ or a new one with probability $\propto\alpha$ (the Pólya-urn predictive), takes a new cluster's $\beta^c\sim N(\boldsymbol\mu_c,V_c)$ at the draw's $(\mathbf m,T)$, the draw's $b$, and $\Sigma\sim IW(\rho,\rho R^{(t)})$, and draws $\mathbf z_{\text{new}}\sim N_3(H_{\text{new}}\beta,\Sigma)$. `dpm_ate` returns $s_y(y_{1,\text{new}}-y_{0,\text{new}})$ for every draw and, as `tt`, for the draws with $d^*_{\text{new}}>0$. The spread of these draws includes the unit's own errors and so depends on $\sigma_{23}$ (§1.3). They form a predictive distribution for one individual, not a credible interval for an average effect.

### 4.3 Share who benefit: sensitivity and bounds [planned]

**Sensitivity [planned].** Report $\Pr(y_1>y_0)$ under several priors for $\sigma_{23}$: $\rho_{10}=0$, uniform on the positive-definite interval of §3.5, and its endpoints. With R3's slice sampler this needs only a redraw of $\sigma_{23}$ on the saved draws.

**Bounds [planned].** The distribution of $\Delta=y_1-y_0$ is not identified, but its cdf is bounded by functionals of the identified marginals $F_1$ and $F_0$. For every $y$, $\{y_1\le y\}\cap\{y_0\ge y-\delta\}\subset\{\Delta\le\delta\}$ and $\{\Delta\le\delta\}\subset\{y_1\le y\}\cup\{y_0\ge y-\delta\}$, which give, for continuous $F_0$,

$$\max\Big(\sup_y\{F_1(y)-F_0(y-\delta)\},\,0\Big)\le F_\Delta(\delta)\le1+\min\Big(\inf_y\{F_1(y)-F_0(y-\delta)\},\,0\Big).$$

These are the Makarov (1982) bounds. They are pointwise sharp (Williamson & Downs 1990; Fan & Park 2010). For a discontinuous $F_0$, replace $F_0(y-\delta)$ by its left limit in the lower bound. The share who benefit, $1-F_\Delta(0)$, then lies between one minus the upper bound and one minus the lower bound at $\delta=0$. In the model, $F_k$ is the per-draw mixture cdf of $y_k$ averaged over the sample's covariates.

### 4.4 Diagnostics

- The separated share is, at each saved draw, the share of units in clusters with fewer than 5% or more than 95% treated members (`out.out_sep`). For `marginal`, `dpm!` warns when its posterior mean exceeds 0.05.
- $k_{\ge5\%}$ is the number of clusters holding at least 5% of the units. Raw $k$ is inflated by tiny clusters from the DP tail, so the bench reports this instead (`bench/coverage.jl`); the package does not export it.
- `rhat(chains)` splits each chain in half, rank-normalizes the pooled draws to normal scores $\Phi^{-1}\big((r-0.375)/(S+0.25)\big)$, and computes $\sqrt{\hat V^+/W}$ for the ranks and for the folded draws $\lvert x-\mathrm{median}\rvert$. It reports the larger value (Vehtari et al. 2021).
- `ess_bulk` is the multi-chain effective sample size of the rank-normalized split chains, with autocorrelations $\hat\rho_t=1-(W-\overline{\text{acov}}_t)/\hat V^+$ summed by Geyer's (1992) initial monotone sequence. `ess_mean` does the same on the raw split chains.
- `partition_summary(out)` needs saved labels. It returns the posterior similarity matrix $\hat p_{ii'}=\Pr(c_i=c_{i'})$, and as point partition the saved partition minimizing the Binder (1978) loss with equal costs, $\sum_{i<i'}\lvert\mathbf 1(c_i=c_{i'})-\hat p_{ii'}\rvert$, searched over up to 500 evenly spaced saved partitions as in Dahl (2006). It also returns the posterior of $k$ and the mean separated share.

---

## 5. Validation

### 5.1 Geweke tests

The harness (`test/GewekeHarness.jl`, run by `bench/geweke.jl`) compares a successive-conditional simulator with an independent forward simulator (Geweke 2004). The forward simulator `prior_draw` draws $(\alpha,c,\theta,\mathbf z)$ from the prior without calling the samplers' own prior code. The successive-conditional simulator alternates "simulate $\mathbf z$ given $(c,\theta)$" with one sweep. Both use $n=20$ units with the standardized covariates of `generate_hedonic_data(20, seed)`, C3 priors, and 500k sweeps against 500k forward draws. The statistics are label-invariant: $\alpha$, $k$, unit 1's intercepts and $\Sigma$, the shared slopes, $(\mathbf m,\log\tau^2)$, $\log\mathbf r$, the mean intercept gap, unit 1's cluster share, and their squares; with the move on, also products of intercepts and $\sigma_{1k}$, and latent-residual statistics. The z-scores use the sweep chain's ESS. Since the Phase 4e review, each sweep is rotated so that the latent steps run first and their output reaches the statistics.

Configurations run: `marginal` `:common` and `:cluster` (4a–4d), with R3 (4c), with the ridge block (4f), with the learned scale (6a'), with the move `:outcome` and `:all` (4g, 6e); `gaussian` (4b–6f); `blocked`. Max |z| over 24–66 statistics is 1.5–2.9 in most runs. The highest values, 3.4–3.7, fall on correlated partition statistics for seed 1 only, and seeds 2 and 3 give 1.7–2.5 (`bench/geweke_6ap_long.md`, `bench/geweke_4g_long.md`).

Planted bugs fail: $\Sigma_j$ with $\rho+n_j+1$ degrees of freedom (|z| 9–12), the predictive without $HQ^{-1}H'$ (7–38), Escobar–West without the random indicator (31–45), R2 without the shift $g_d$ (62 under `:common`), R2 without the $\Phi$ term (12–15), the $\mathbf r$ update with shape $a_r+k\rho$ (310–370), auxiliary draws at C3's $r$ (10–11), the move without its prior (8.9–24) and the move with $\Sigma_{uu}$ held instead of $\Omega$ (4.9–9.4) (`bench/phase4a.md`, `bench/phase4b.md`, `bench/phase6a_prime.md`, `bench/geweke_4g_long.md`). Two bugs planted as "must fail" in Phase 4c turned out to be valid samplers. The move's "no redraw" bug is invalid but only weakly visible to this harness.

The burn-in hold is not Geweke-tested: its sweeps are burn-in by construction, and the unit tests check that a chain after sweep $H$, and any chain with $H=0$, runs the standard kernel bit for bit.

### 5.2 Gold standard

For $k=1$, `obsdata_sampler` samples the observed-data posterior directly, with no data augmentation: random-walk Metropolis on $(\beta,\boldsymbol\delta,\text{log-Cholesky of }\Omega)$ with the Heckman likelihood, a proposal adapted during burn-in (Haario et al. 2001) and then frozen. The data-augmentation chains match it to the third decimal from every initialization (`bench/phase5b.md`). This showed that a PATU miss under C3 was the posterior, not mixing.

### 5.3 Coverage

Tier 1 (`bench/phase6b.md`, `bench/coverage_tier1_summary.md`): `simulate_selection` scenarios `:gaussian` and `:mixture`, $n\in\{500,2000\}$, $R^2\in\{0.5,0.95\}$, a strong instrument, 100 replications per cell, 4 chains. It led to the learned scale. Phase 6d (`bench/phase6d.md`) crossed `sd_intercept_d` $\in\{0.5,1\}$ with the move off and `:all` over six cells (40–150 replications) and led to the move as default.

### 5.4 Mixing

Mixing studies report ESS per 1000 draws and the share of replications with R-hat > 1.1 over 4–16 chains: Phase 4g (`bench/phase4g.md`), 6e (`bench/phase6e.md`), 6f (`bench/phase6f.md`) and Phase 7 (`bench/phase7_diag.md`, `bench/phase7_confirm.md`, `bench/phase7_stage6.md`). Phase 7 found that the remaining stuck chains at $n=2000$ mix slowly through the partition; with the hold and twice the sweeps, 4 of the 28 reps still stuck under the hold alone stay stuck.

### 5.5 Known limitations

- PATT on mixture data is biased by about $-0.2$ at $n=500$ and covers 0.83–0.86 (6c, 6d). The cause is the selection-intercept prior pulling cluster propensities together. The hold does not fix it (0.78–0.85 at $R^2=0.5$, `bench/phase7_confirm.md`).
- At $n\approx2000$ on mixture data, chains still get stuck in about 28% of replications with the defaults. Run about twice the sweeps used at $n=500$, use several chains, and check R-hat.
- Mixing and identification both weaken with the instrument. The move helps mixing on weak-instrument data (6e), but coverage there has not been measured.
- Coverage tiers 2–4 (misspecified scenarios `:skewed` and `:roy`, realistic spot checks, weak instruments) have not been run.

---

## Appendix A. Defaults

**`InputParams(model = m)`**, generated from Julia at commit `da3d541`. `hold_sweeps(p)` is the resolved value of `burnin_hold`.

| Field | `marginal` | `gaussian` | `blocked` | `dpm` | `fmn` | Decided in |
|---|---|---|---|---|---|---|
| `M` | 100 | 100 | 100 | 100 | 100 | original |
| `scale_data` | (false, false) | (false, false) | (false, false) | (false, false) | (false, false) | original; C3 assumes (true, true) |
| `verbose` | true | true | true | true | true | original |
| `model` | — | — | — | — | — | default `"dpm"`, original |
| `thin` | 1 | 1 | 1 | 1 | 1 | Phase 3 (`bench/phase3.md`) |
| `latent_thin` | 0 | 0 | 0 | 0 | 0 | Phase 3 |
| `slopes` | :common | :common | :common | :common | :common | Phase 4a (`bench/phase4a.md`) |
| `label_step` | :r2 | :r2 | :r2 | :r2 | :r2 | Phase 4b (`bench/phase4b.md`) |
| `sigma23_step` | false | false | false | false | false | Phase 4c (`bench/phase4c.md`) |
| `hierarchical` | true | true | true | true | true | Phase 4d (`bench/phase4d.md`) |
| `ridge_block` | false | false | false | false | false | Phase 4f (`bench/phase4f.md`) |
| `sigma_scale` | :hier | :hier | :fixed | :fixed | :fixed | Phase 6b (`bench/phase6b.md`) |
| `r_shape` | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | Phase 6a' (`bench/phase6a_prime.md`) |
| `r_rate` | 13.0719 (= 2/0.153) | 13.0719 | 13.0719 | 13.0719 | 13.0719 | Phase 6a' |
| `collapsed_move` | :all | :all | :none | :none | :none | Phase 6e, 6f (`bench/phase6e.md`, `bench/phase6f.md`) |
| `collapsed_steps` | 1 | 1 | 1 | 1 | 1 | Phase 4g (`bench/phase4g.md`) |
| `collapsed_adapt` | 1000 | 1000 | 1000 | 1000 | 1000 | Phase 4g |
| `burnin_hold` | :auto | :auto | :auto | :auto | :auto | Phase 7 (`bench/phase7_stage6.md`) |
| `hold_sweeps(p)` | 500 | 0 | 0 | 0 | 0 | Phase 7 (`bench/phase7_confirm.md`) |

`hierarchical`, `slopes`, `label_step` and `ridge_block` affect only the samplers that implement them. The model-dependent defaults of `sigma_scale` and `collapsed_move` are set by the keyword constructor, so changing `p.model` afterwards does not update them; `burnin_hold = :auto` is resolved at each use and does follow such a change. The positional constructors give `burnin_hold = 0`, and those of 14 arguments also `collapsed_move = :none`.

**`setup_default_priors(raw; ...)`** (or `(kx, kz; ...)`), all from Phase 2 (`docs/priors.md`) unless noted:

| Keyword | Default | Meaning |
|---|---|---|
| `J` | 20 | initial clusters (`marginal`, `dpm`); truncation (`blocked`, `fmn`) |
| `alpha` | 1.0 | initial $\alpha$, or its value when fixed |
| `alpha_shape`, `alpha_rate` | 2.0, 2.0 | $\alpha\sim\mathrm{Gamma}(2,2)$; shape 0 fixes $\alpha$ |
| `sd_intercept` | 1.0 | outcome intercepts $s_1=s_0$ |
| `sd_intercept_d` | 0.5 | selection intercept $s_d$ (kept in 6c, 6d) |
| `sd_probit` | 0.5 | probit slopes |
| `slopes` | :common | the slope mode the prior is built for |
| `sd_outcome` | 1.0 (`:common`), 0.5 (`:cluster`) | outcome slopes |
| `rho` | 10 | $\rho$ |
| `r` | 0.153 | $r_1=r_0$, or a pair, or `:auto` (Phase 6a, `bench/phase6a.md`) |

**Constants in the code.**

| Constant | Value | Where | Decided in |
|---|---|---|---|
| auxiliary draws $m$ | 2 | `DesignA` | Phase 4a |
| hyperprior of $\tau_l^2$ | $IG(3,2s_l^2)$ | `DesignA` | Phase 4d |
| `AUTO_HOLD` | 500 | `src/gibbsinput.jl` | Phase 7 |
| hold fit sweeps, averaging window | 300; 101–300 | `BURNIN_FIT_SWEEPS`, `BURNIN_FIT_AVG` | Phase 7 (`bench/phase7_diag.md`, arm D6) |
| move: target acceptance, RM exponent | 0.30; $t^{-0.6}$ | `collapsed_cluster!` | Phase 4g |
| move: Hessian every, min $n_j$, step | 10th adaptive sweep; 10; $10^{-3}$ | `collapsed_move!`, `num_hessian` | Phase 4g |
| move: initial $C^{-1}$, $\lambda$ | $I$; 1 | `CollapsedAdapt` | Phase 4g |
| separated thresholds; warning level | 0.05 / 0.95; 0.05 | `separated_share`, `warn_separated` | Phase 4d |
| `effects`: `n_g0`, `weights` | 20; `:dirichlet` | `effects` | Phase 5 (`bench/phase5.md`) |
| partition candidates | 500 | `partition_summary` | Phase 5 |
| `r = :auto` clamp | $[0.01,0.5]$ | `auto_sigma_scale` | Phase 6a |
| slice sampler cap | 10,000 shrinkage steps | `slice_sigma23` | Phase 4c |

---

## Appendix B. Code map

Line numbers are for commit `da3d541`. "Unit test" names the test set that covers the formula; "Doc check" names the test set of `docs/checks/model_doc_checks.jl` that checks this document's statement of it.

| Item | Function | File:line | Unit test | Doc check |
|---|---|---|---|---|
| §2.1 standardization | `standardize`, `dpm_init` | `src/misc_functions.jl:120`, `src/dpm_init.jl:72` | none | none |
| §2.2 default priors | `setup_default_priors` | `src/simulation_utils.jl:179` | `test_priors.jl` "Default priors are C3" | §1-2 |
| §2.2 hyperpriors of $(\mathbf m,T)$ | `DesignA` | `src/dpm_marginal.jl:86` | `test_hierarchical.jl` | §3.8 |
| §2.2 $\mathbf r$ update | `update_sigma_scale!` | `src/sampler_functions.jl:387` | `test_sigma_scale.jl` "r_k \| Omega" | §2.2 |
| §2.2 current $R$ | `sigma_R`, `draw_R` | `src/sampler_functions.jl:378`, `src/effects.jl:78` | `test_sigma_scale.jl` "option wiring" | none |
| §2.2 `r = :auto` | `auto_sigma_scale` | `src/simulation_utils.jl:236` | `test_auto_scale.jl` | none |
| §2.3 restricted IW | `NobileWishart` | `src/misc_functions.jl:30` | `test_phase1_fixes.jl` "NobileWishart matches brute-force" | §2.3 |
| §2.3 $(\boldsymbol\delta,\Omega)$ form | `sigma_delta_omega`, `RidgePrior` | `src/ridge_block.jl:38`, `:29` | `test_ridge_block.jl` "prior mapping" | §2.3 |
| §3.1 statistics | `stats_add!`, `cluster_Qr` | `src/dpm_marginal.jl:258`, `:295` | `test_designA.jl` "statistics" | none |
| §3.2 predictive | `predictive!`, `post_cache!` | `src/dpm_marginal.jl:413`, `:409` | `test_designA.jl` "collapsed predictives" | none |
| §3.3 labels | `update_marginal_labels!` | `src/dpm_marginal.jl:421` | `test_designA.jl` | none |
| §3.3 R2 score | `r2_score` | `src/dpm_marginal.jl:330` | `test_designA.jl` "R2 observed-data score" | §3.3 |
| §3.3 R2 draw | `r2_draw` | `src/dpm_marginal.jl:340` | `test_designA.jl` "R2 draws" | none |
| §3.4 $\beta^c_j$ | `update_marginal_coefs!` | `src/dpm_marginal.jl:536` | `test_designA.jl` "beta^c and b draws" | none |
| §3.4 $b$ | `update_global_slopes!` | `src/dpm_marginal.jl:550` | `test_designA.jl` "beta^c and b draws" | none |
| §3.4 $\Sigma_j$ | `update_marginal_sigmas!` | `src/dpm_marginal.jl:582` | Geweke planted bug (4a) | none |
| §3.5 R3 density, interval | `sigma23_logdens`, `sigma23_interval` | `src/sampler_functions.jl:415`, `:428` | `test_sigma23.jl` | §3.5 |
| §3.5 R3 step | `slice_sigma23`, `update_sigma23!` | `src/sampler_functions.jl:436`, `:452` | `test_sigma23.jl` | none |
| §3.6 latent conditionals | `LatentMoments` | `src/sampler_functions.jl:242` | `test_phase3_refactor.jl` "kernels" | §3.6 |
| §3.6 latent refresh | `update_latent!` | `src/sampler_functions.jl:270` | Geweke (latent-first) | none |
| §3.7 $\alpha$ | `update_alpha!` | `src/sampler_functions.jl:292` | `test_phase1_fixes.jl` "Fix 3" | §3.7 |
| §3.8 $(\mathbf m,T)$ | `update_hyper!`, `sync_hyper!` | `src/dpm_marginal.jl:200`, `:186` | `test_hierarchical.jl` "m \| a, tau2" | §3.8 |
| §3.9 ridge block | `ridge_theta_post`, `ridge_omega_post`, `ridge_draw` | `src/ridge_block.jl:53`, `:106`, `:133` | `test_ridge_block.jl` "conditionals" | none |
| §3.10 Heckman likelihood | `obs_loglik` | `src/observed_data.jl:16` | `test_observed_data.jl` "log-likelihood" | §3.10 |
| §3.10 move target | `collapsed_logtarget`, `collapsed_block`, `cond_gauss` | `src/collapsed_move.jl:137`, `:98`, `:65` | `test_collapsed_move.jl` "target = prior x" | §3.10 |
| §3.10 proposal, adaptation | `collapsed_cluster!`, `num_hessian` | `src/collapsed_move.jl:196`, `:153` | `test_collapsed_move.jl` "adaptation" | none |
| §3.10 latent redraw | `collapsed_redraw!` | `src/collapsed_move.jl:169` | `test_collapsed_move.jl` "joint latent redraw" | none |
| §3.10 per sweep | `collapsed_move!` | `src/collapsed_move.jl:241` | `test_collapsed_move.jl` "wiring" | none |
| §3.11 hold length | `hold_sweeps`, `AUTO_HOLD` | `src/gibbsinput.jl:164`, `:150` | `test_burnin_hold.jl` | none |
| §3.11 hold fit | `burnin_fit`, `set_burnin_fit!` | `src/dpm_marginal.jl:702`, `:731` | `test_burnin_hold.jl` "one-cluster fit" | none |
| §3.11 warnings | `warn_adapting`, `warn_hold_adapt`, `warn_burn_adapt` | `src/dpm_init.jl:290`, `:309`, `src/effects.jl:202` | `test_burnin_hold.jl` "warnings" | none |
| §3.12 initial state | `dpm_init` | `src/dpm_init.jl:27` | `testdpm_init.jl` | none |
| §3.13 marginal sweep | `marginal_sweep!`, `dpm_marginal!` | `src/dpm_marginal.jl:622`, `:741` | `test_burnin_hold.jl` "held during sweeps" | none |
| §3.13 gaussian sweep | `update_gaussian_params!` | `src/sampler_functions.jl:467` | `test_samplers.jl` | none |
| §3.14 blocked | `update_blocked_labels!`, `compute_v`, `update_blocked_alpha!` | `src/sampler_functions.jl:571`, `:537`, `:638` | `test_phase1_followups.jl` | none |
| §3.14 dpm, fmn | `sample_label!`, `sample_fmn_label!` | `src/sampler_functions.jl:134`, `:516` | `test_samplers.jl` (smoke) | none |
| §4.1 TT, TUT | `te_point` | `src/effects.jl:40` | `test_effects.jl` "closed-form TT and TUT" | §4.1 |
| §4.1 weights, $G_0$ draws | `draw_weights`, `draw_mixture` | `src/effects.jl:66`, `:87` | `test_effects.jl` "Dirichlet weights" | none |
| §4.1 PATE, PATT, PATU | `effects` | `src/effects.jl:154` | `test_effects.jl` | §4.1 effects |
| §4.2 predictive gains | `rand_marginal`, `dpm_ate` | `src/dpm_marginal.jl:776`, `src/dpm_ppd.jl:223` | `test_samplers.jl` "PPD and ATE" | none |
| §4.4 separated share | `separated_share` | `src/sampler_functions.jl:331` | `test_hierarchical.jl` "separated-units share" | none |
| §4.4 R-hat, ESS | `rhat`, `ess_bulk`, `ess_mean` | `src/diagnostics.jl:62`, `:103`, `:111` | `test_diagnostics.jl` | none |
| §4.4 partition | `partition_summary` | `src/effects.jl:254` | `test_effects.jl` "partition summaries" | none |
| §5.1 forward simulator | `prior_draw` | `src/prior_predictive.jl:130` | `test_prior_predictive.jl` | §1-2 |
| §5.2 gold standard | `obsdata_sampler` | `src/observed_data.jl:92` | `test_observed_data.jl` | none |

---

## References

- Andrieu, C. & Thoms, J. (2008). A tutorial on adaptive MCMC. *Statistics and Computing* 18(4), 343–373. doi:10.1007/s11222-008-9110-y
- Binder, D. A. (1978). Bayesian cluster analysis. *Biometrika* 65(1), 31–38. doi:10.1093/biomet/65.1.31
- Chib, S. (2007). Analysis of treatment response data without the joint distribution of potential outcomes. *Journal of Econometrics* 140(2), 401–412. doi:10.1016/j.jeconom.2006.07.009
- Chib, S. & Hamilton, B. H. (2000). Bayesian analysis of cross-section and clustered data treatment models. *Journal of Econometrics* 97(1), 25–50. doi:10.1016/S0304-4076(99)00065-2
- Conley, T. G., Hansen, C. B., McCulloch, R. E. & Rossi, P. E. (2008). A semi-parametric Bayesian approach to the instrumental variable problem. *Journal of Econometrics* 144(1), 276–305. doi:10.1016/j.jeconom.2008.01.007
- Dahl, D. B. (2006). Model-based clustering for expression data via a Dirichlet process mixture model. In K.-A. Do, P. Müller & M. Vannucci (eds.), *Bayesian Inference for Gene Expression and Proteomics*, 201–218. Cambridge University Press. doi:10.1017/CBO9780511584589.011
- Escobar, M. D. & West, M. (1995). Bayesian density estimation and inference using mixtures. *Journal of the American Statistical Association* 90(430), 577–588. doi:10.1080/01621459.1995.10476550
- Fan, Y. & Park, S. S. (2010). Sharp bounds on the distribution of treatment effects and their statistical inference. *Econometric Theory* 26(3), 931–951. doi:10.1017/S0266466609990168
- Geweke, J. (2004). Getting it right: joint distribution tests of posterior simulators. *Journal of the American Statistical Association* 99(467), 799–804. doi:10.1198/016214504000001132
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. *Statistical Science* 7(4), 473–483. doi:10.1214/ss/1177011137
- Haario, H., Saksman, E. & Tamminen, J. (2001). An adaptive Metropolis algorithm. *Bernoulli* 7(2), 223–242. doi:10.2307/3318737 [verify: last page; Crossref gives the first page only]
- Heckman, J. J. (1979). Sample selection bias as a specification error. *Econometrica* 47(1), 153–161. doi:10.2307/1912352 [verify: last page; Crossref gives the first page only]
- Ishwaran, H. & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors. *Journal of the American Statistical Association* 96(453), 161–173. doi:10.1198/016214501750332758
- Makarov, G. D. (1982). Estimates for the distribution function of a sum of two random variables when the marginal distributions are fixed. *Theory of Probability and Its Applications* 26(4), 803–806. doi:10.1137/1126086 (Russian original 1981)
- Neal, R. M. (2000). Markov chain sampling methods for Dirichlet process mixture models. *Journal of Computational and Graphical Statistics* 9(2), 249–265. doi:10.1080/10618600.2000.10474879
- Neal, R. M. (2003). Slice sampling. *Annals of Statistics* 31(3), 705–767. doi:10.1214/aos/1056562461
- Nobile, A. (2000). Comment: Bayesian multinomial probit models with a normalization constraint. *Journal of Econometrics* 99(2), 335–345. doi:10.1016/S0304-4076(00)00035-X
- Poirier, D. J. & Tobias, J. L. (2003). On the predictive distributions of outcome gains in the presence of an unidentified parameter. *Journal of Business & Economic Statistics* 21(2), 258–268. doi:10.1198/073500103288618945
- Robbins, H. & Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics* 22(3), 400–407. doi:10.1214/aoms/1177729586
- Roberts, G. O. & Rosenthal, J. S. (2009). Examples of adaptive MCMC. *Journal of Computational and Graphical Statistics* 18(2), 349–367. doi:10.1198/jcgs.2009.06134
- van Dyk, D. A. & Park, T. (2008). Partially collapsed Gibbs samplers. *Journal of the American Statistical Association* 103(482), 790–796. doi:10.1198/016214508000000409
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved $\widehat R$ for assessing convergence of MCMC (with discussion). *Bayesian Analysis* 16(2), 667–718. doi:10.1214/20-BA1221
- Williamson, R. C. & Downs, T. (1990). Probabilistic arithmetic. I. Numerical methods for calculating convolutions and dependency bounds. *International Journal of Approximate Reasoning* 4(2), 89–158. doi:10.1016/0888-613X(90)90022-T

All entries were checked against Crossref (api.crossref.org) by DOI or by bibliographic query in December 2026. Fan & Park appeared online in 2009; the volume is 2010.
