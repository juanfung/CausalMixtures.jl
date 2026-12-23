# CausalMixtures.jl: Model and Posterior Computation

*Version 1.0, December 2026. This is the reference for the model, the priors, the samplers and the estimands of CausalMixtures.jl, written so that the sampler can be reimplemented from it. It describes `src/` at commit `afeaacb`. If the two disagree, the code is authoritative. Appendix A lists every default, and Appendix B maps each formula to its function, file and line. The closed forms are checked against the code by `docs/checks/model_doc_checks.jl`. Items marked **[planned]** are not implemented.*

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
| $\boldsymbol\xi_i=(\xi_{d,i},\xi_{1,i},\xi_{0,i})'$, $q_i$ | the unit's mean $H_i\beta$ under its cluster's coefficients; $q_i=\xi_{d,i}=\mathbf w_i'\gamma$ |
| $\Sigma=[\sigma_{ab}]_{a,b=1}^3$ | error covariance of $(v,u_1,u_0)$, with $\sigma_{11}=1$ |
| $\sigma_{23}$ | $\mathrm{Cov}(u_1,u_0)$, called $\sigma_{10}$ in the econometrics literature |
| $\boldsymbol\delta,\ \Omega$ | $\boldsymbol\delta=(\sigma_{12},\sigma_{13})'$ and $\Omega=\mathrm{Cov}(u_1,u_0\mid v)$ (§2.3) |
| $c_i$ | cluster label of unit $i$ |
| $S_j=\{i:c_i=j\}$, $n_j=\lvert S_j\rvert$ | members of cluster $j$ and their number |
| $k$ | number of occupied clusters |
| $\mathbf a_j=(a_{d,j},a_{1,j},a_{0,j})'$ | intercepts of cluster $j$ |
| $\mathbf m,\ T=\mathrm{diag}(\tau_d^2,\tau_1^2,\tau_0^2)$ | mean and covariance of the cluster intercepts (§2.2) |
| $s_d,s_1,s_0$; $s_y$ | prior standard deviations of the intercepts; the sample sd of $y$ |
| $\mathbf r=(r_1,r_0)$ | the scale of the outcome block of $\Sigma$'s prior (§2.2) |
| $M_{\text{aux}}$ | number of auxiliary clusters in the label step (2) |
| $N_p$; $\Phi,\phi$ | $p$-variate normal density; standard normal cdf and pdf |
| $\mathrm{Gamma}(a,b)$, $IG(a,b)$ | shape and rate; inverse gamma, density $\propto x^{-a-1}e^{-b/x}$ |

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

Equivalently, units carry labels $c_i$ with a Chinese-restaurant-process prior, and clusters have independent parameters $\theta_j\sim G_0$, as in the instrumental-variable model of Conley et al. (2008).

Each unit's design is split into a cluster part and a global part:

$$\mathbf z_i=H^c_i\,\beta^c_{c_i}+H^g_i\,b+\varepsilon_i,\qquad \varepsilon_i\sim N_3(\mathbf 0,\Sigma_{c_i}).$$

There are two slope modes, set by `InputParams(slopes = ...)`:

- `:common` (the default): $H^c_i=I_3$, so $\beta^c_j=\mathbf a_j$ holds the cluster intercepts, and $H^g_i=\mathrm{blockdiag}(\tilde{\mathbf w}_i',\tilde{\mathbf x}_i',\tilde{\mathbf x}_i')$ carries slopes $b=(\tilde\gamma',\tilde\beta_1',\tilde\beta_0')'$ shared by all clusters;
- `:cluster`: $H^c_i=H_i$, every coefficient is cluster-specific, and the global part is empty.

The mixture weights do not depend on covariates, so $E[y_1\mid\mathbf x]$ and $E[y_0\mid\mathbf x]$ stay linear in $\mathbf x$. The mixture lets the error distribution be skewed, heavy-tailed or multimodal, and lets the intercepts, the slopes under `:cluster`, and $\Sigma_j$ vary by cluster.

### 1.3 Identification

1. The latent index has no scale, so $\sigma_{11}=1$ in every cluster.
2. Under selection on unobservables, the outcome equations are identified only if $\mathbf w$ contains at least one variable excluded from $\mathbf x$. Without one, identification rests on functional form, which is weak here because the error distribution is the flexible part of the model.
3. A treated unit's observed-data likelihood involves $(\sigma_{12},\sigma_{22})$ and a control's involves $(\sigma_{13},\sigma_{33})$, so $\sigma_{23}$ never enters the likelihood. The data inform it only through $\Sigma\succ0$ (Poirier & Tobias 2003), so quantities that depend on the joint law of $(y_1,y_0)$ are prior-sensitive (§4.2–4.3; compare Chib 2007, who avoids the joint law).
4. A cluster whose members are almost all treated, or almost all controls, has its missing arm set by the prior. The hierarchical intercepts (§2.2) let it borrow strength, and every fit records the share of units in such clusters (§4.4).
5. Cluster labels are exchangeable. Only label-invariant functionals, such as treatment effects, partition summaries and $\alpha$, are interpreted.

---

## 2. Priors

### 2.1 Scale

With `scale_data = (true, true)` the outcome and every covariate column with more than two distinct values are centred and divided by their sample standard deviation. Binary columns and the intercept are left unchanged. The priors below are calibrated for this scale, and effects are mapped back by multiplying by $s_y$ ($s_y=1$ when $y$ is not scaled). It is the keyword constructor's default.

### 2.2 Base measure and hyperpriors

The defaults come from `setup_default_priors` (keywords in parentheses). All prior means are zero.

**Cluster intercepts.** With `hierarchical = true` (the default),

$$\mathbf a_j\mid\mathbf m,T\sim N_3(\mathbf m,T),\qquad \mathbf m\sim N_3(\boldsymbol\mu_m,V_m),\qquad \tau_l^2\sim IG(3,\,2s_l^2),\quad l\in\{d,1,0\},$$

where $\boldsymbol\mu_m=\mathbf 0$ and $V_m=\mathrm{diag}(s_d^2,s_1^2,s_0^2)$ are the intercept block of the fixed prior: $s_d=0.5$ (`sd_intercept_d`) and $s_1=s_0=1$ (`sd_intercept`). The prior mean of $\tau_l^2$ is $s_l^2$, so a cluster intercept has marginal prior variance $2s_l^2$. With `hierarchical = false` the intercepts have the fixed prior $\mathbf a_j\sim N_3(\mathbf 0,V_m)$. Under `slopes = :cluster` the hierarchy covers the intercept entries of $\beta^c_j$ only, and the per-cluster slopes keep their fixed prior.

**Slopes.** Under `:common`, $b\sim N(\mathbf 0,V_g)$ with probit slopes $N(0,0.5^2)$ (`sd_probit`) and outcome slopes $N(0,1)$ (`sd_outcome`). Under `:cluster`, every cluster draws its own slopes, probit $N(0,0.5^2)$ and outcome $N(0,0.5^2)$, all independent.

**Covariance.** $\Sigma_j$ has the inverse-Wishart prior $IW(\rho,\rho R)$ restricted to $\sigma_{11}=1$ (§2.3), with $\rho=10$ (`rho`) and $R=\mathrm{diag}(1/\rho,\,r_1,\,r_0)$. Its density on $\{\Sigma\succ0:\sigma_{11}=1\}$ is

$$p(\Sigma)\propto|\Sigma|^{-(\rho+4)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\rho R\,\Sigma^{-1})\big).$$

**The learned $\Sigma$ scale.** With `sigma_scale = :hier`, the default for `marginal` and `gaussian`, $r_1$ and $r_0$ are parameters with independent priors

$$r_l\sim\mathrm{Gamma}(a_r,b_r),\qquad a_r=2\ (\texttt{r\_shape}),\quad b_r=2/0.153\ (\texttt{r\_rate}),$$

so $E[r_l]=0.153$. The value `r` passed to `setup_default_priors` is then only the starting value. The scale enters $G_0$ through $\Omega_j\sim IW_2(\rho,\ \rho\,\mathrm{diag}(r_1,r_0))$ (§2.3), and every draw from $G_0$ uses the current $\mathbf r$. Since $\boldsymbol\delta_j\mid\Omega_j$ does not involve $\mathbf r$, the full conditional given the $k$ occupied clusters is

$$r_l\mid\Omega_1,\dots,\Omega_k\sim\mathrm{Gamma}\Big(a_r+\tfrac{k\rho}2,\ b_r+\tfrac\rho2\textstyle\sum_{j=1}^k(\Omega_j^{-1})_{ll}\Big),$$

a Gibbs step (`update_sigma_scale!`). It needs a diagonal $R$. With `sigma_scale = :fixed`, $R$ is used as given. `setup_default_priors(raw; r = :auto)`, an empirical-Bayes option for `:fixed`, sets $r_l=0.153\,\hat s_l^2/0.3$ clamped to $[0.01,0.5]$, with $\hat s_l^2$ the per-arm least-squares residual variance relative to $\mathrm{Var}(y)$.

**Concentration.** $\alpha\sim\mathrm{Gamma}(2,2)$ (`alpha_shape`, `alpha_rate`), started at $\alpha=1$ (`alpha`). With `alpha_shape = 0`, $\alpha$ is fixed at `alpha`.

*Provenance.* C3 is the Phase 2 calibration (`docs/priors.md`), and the learned scale became the default after tier 1 raised mixture PATT coverage at $R^2=0.95$ from 0.48 and 0.61 to 0.93 and 0.85 (`bench/phase6b.md`).

### 2.3 The restricted inverse-Wishart and its sampler

Write $IW(\nu,S)$ for the law of $\Sigma$ when $\Sigma^{-1}$ is Wishart with $\nu$ degrees of freedom and scale $S^{-1}$, so that its $p\times p$ density is proportional to $|\Sigma|^{-(\nu+p+1)/2}\exp(-\tfrac12\mathrm{tr}(S\Sigma^{-1}))$.

The sampler `NobileWishart(nu, S)` follows Nobile (2000). It reverses the coordinates so the constrained entry is last, and lets $L$ be the lower Cholesky factor of $S^{-1}$. Bartlett's decomposition writes $W=\Sigma^{-1}=LAA'L'$, with $A$ lower triangular, $A_{11}^2\sim\chi^2_\nu$, $A_{22}^2\sim\chi^2_{\nu-1}$ and off-diagonal entries $N(0,1)$. Because $L$ and $A$ are triangular, the constrained entry of $\Sigma$ equals $1/(L_{33}A_{33})^2$, a one-to-one function of $A_{33}$ alone, which is independent of the rest of $A$. Conditioning on it being 1 therefore fixes $A_{33}=1/L_{33}$, and the rest is drawn as usual. The draw is from $IW(\nu,S)$ conditioned on $\sigma_{11}=1$, with the density of §2.2 on that set. The cluster posterior given residuals $\mathbf e_i$ is the same family with $(\nu,S)=(\rho+n_j,\ \rho R+\sum_{i\in S_j}\mathbf e_i\mathbf e_i')$.

**The $(\boldsymbol\delta,\Omega)$ form.** Write $\Psi=\rho R$ and partition $\Sigma$ with $\sigma_{11}=1$ as

$$\Sigma=\begin{pmatrix}1&\boldsymbol\delta'\\ \boldsymbol\delta&\Omega+\boldsymbol\delta\boldsymbol\delta'\end{pmatrix},\qquad \Omega=\mathrm{Cov}(u_1,u_0\mid v).$$

The map $(\sigma_{12},\sigma_{13},\sigma_{22},\sigma_{23},\sigma_{33})\mapsto(\boldsymbol\delta,\Omega)$ has Jacobian 1, and $|\Sigma|=|\Omega|$. Expanding $\Sigma^{-1}$ by blocks gives

$$\mathrm{tr}(\Psi\Sigma^{-1})=\text{const}+\Psi_{11}(\boldsymbol\delta-\mathbf c)'\Omega^{-1}(\boldsymbol\delta-\mathbf c)+\mathrm{tr}(\Psi_{22\cdot1}\Omega^{-1}),\qquad \mathbf c=\Psi_{21}/\Psi_{11},\quad \Psi_{22\cdot1}=\Psi_{22}-\Psi_{21}\Psi_{12}/\Psi_{11}.$$

So the restricted density $|\Omega|^{-(\rho+4)/2}\exp(-\tfrac12\mathrm{tr}(\Psi\Sigma^{-1}))$ factors as $N_2(\boldsymbol\delta\mid\mathbf c,\Omega/\Psi_{11})$ times a density in $\Omega$. The normal factor has normalizing constant proportional to $|\Omega|^{1/2}$, so

$$\boldsymbol\delta\mid\Omega\sim N_2(\mathbf c,\ \Omega/\Psi_{11}),\qquad p(\Omega)\propto|\Omega|^{-(\rho+3)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\Psi_{22\cdot1}\Omega^{-1})\big),$$

that is, $\Omega\sim IW_2(\nu_\Omega,\Psi_{22\cdot1})$ with $\nu_\Omega=\rho$ in the convention above, and $E[\Omega]=\Psi_{22\cdot1}/(\rho-3)$. Under C3, $\Psi_{11}=1$, $\mathbf c=\mathbf 0$ and $\Psi_{22\cdot1}=\rho\,\mathrm{diag}(r_1,r_0)$, so $\boldsymbol\delta\mid\Omega\sim N_2(\mathbf 0,\Omega)$. The obstacle to integrating $\Sigma$ out in closed form is therefore the independent prior on $\beta$, not the $\sigma_{11}$ restriction.

---

## 3. Posterior computation

The main sampler, `model = "marginal"` (Design A), is a partially collapsed Gibbs sampler. It integrates out $G$ (the Pólya-urn representation), integrates the cluster coefficients $\beta^c$ out of the label update, and handles new clusters with Neal's (2000) Algorithm 8 with $M_{\text{aux}}=2$ auxiliary covariance draws. §3.13 gives the order of the steps.

### 3.1 Cluster sufficient statistics

Let $\tilde{\mathbf z}_i=\mathbf z_i-H^g_ib$. Write $(\boldsymbol\mu_c,V_c)$ for the prior mean and covariance of $\beta^c$; with the hierarchy, its intercept block is $(\mathbf m,T)$ at their current values. Given $\Sigma_j$, $\beta^c_j$ has a conjugate normal posterior:

$$Q_j=V_c^{-1}+\sum_{i\in S_j}H^{c\prime}_i\Sigma_j^{-1}H^c_i,\qquad \mathbf r_j=V_c^{-1}\boldsymbol\mu_c+\sum_{i\in S_j}H^{c\prime}_i\Sigma_j^{-1}\tilde{\mathbf z}_i,\qquad \beta^c_j\mid\cdot\sim N(Q_j^{-1}\mathbf r_j,\ Q_j^{-1}).$$

Under `:cluster`, both sums are assembled from the $\Sigma$-free cross-products $\sum\mathbf w\mathbf w'$, $\sum\mathbf w\mathbf x'$, $\sum\mathbf x\mathbf x'$ and $\sum\mathbf h\tilde{\mathbf z}'$ (with $\mathbf h=\mathbf w$ in the selection row and $\mathbf x$ in the outcome rows), weighted by the entries of $\Sigma_j^{-1}$, so adding or removing a unit costs $O(K_c^2)$ with $K_c=\dim\beta^c$. Under `:common`, $Q_j=V_c^{-1}+n_j\Sigma_j^{-1}$ and $\mathbf r_j=V_c^{-1}\boldsymbol\mu_c+\Sigma_j^{-1}\sum_{i\in S_j}\tilde{\mathbf z}_i$, both of dimension 3.

### 3.2 Collapsed predictive

Integrating $\beta^c$ against its cluster posterior without unit $i$ gives

$$p(\tilde{\mathbf z}_i\mid\text{rest of }j,\Sigma_j)=N_3\big(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{ij},\ S_{ij}\big),\qquad \boldsymbol\mu_{ij}=H^c_iQ_{j,-i}^{-1}\mathbf r_{j,-i},\quad S_{ij}=\Sigma_j+H^c_iQ_{j,-i}^{-1}H^{c\prime}_i.$$

For an auxiliary cluster with $\Sigma^{\text{aux}}$ drawn from $G_0$ (with the current $\mathbf r$), the prior replaces the cluster posterior: $\boldsymbol\mu=H^c_i\boldsymbol\mu_c$ and $S=\Sigma^{\text{aux}}+H^c_iV_cH^{c\prime}_i$.

### 3.3 Label update (R2)

The default label step (`label_step = :r2`) draws $(c_i,d_i^*,y_{\text{miss},i})$ jointly for each unit in turn, scoring each candidate cluster on the observed data only. For unit $i$:

1. Remove $i$ from its cluster. If the cluster is now empty, its $\Sigma$ becomes auxiliary slot 1 and the other slot is a fresh draw from $G_0$; otherwise both slots are fresh draws.
2. Let $o=2$ if $d_i=1$ and $o=3$ otherwise, $\kappa_i=2d_i-1$, $\mathbf g_i=H^g_ib$ the global part of $\mathbf z_i$ (zero under `:cluster`), and $\tilde y_i=y_i-g_{i,o}$. Treatment means $\tilde z_{d}>-g_{i,d}$. Marginalizing the predictive $N_3(\boldsymbol\mu,S)$ of a candidate cluster over the missing coordinate, and over $\tilde z_d$ on the side that agrees with $d_i$, gives
$$p(d_i,\tilde y_i\mid\boldsymbol\mu,S)=N\big(\tilde y_i\mid\mu_o,S_{oo}\big)\;\Phi\!\left(\kappa_i\,\frac{\mu_d+g_{i,d}+S_{do}S_{oo}^{-1}(\tilde y_i-\mu_o)}{\sqrt{S_{dd}-S_{do}^2/S_{oo}}}\right).$$
3. Sample $c_i$ with
$$\Pr(c_i=j)\propto n_{-i,j}\,p(d_i,\tilde y_i\mid\boldsymbol\mu_{ij},S_{ij}),\qquad \Pr(c_i=\text{aux }l)\propto\frac{\alpha}{M_{\text{aux}}}\,p(d_i,\tilde y_i\mid\boldsymbol\mu_{il},S_{il}),\quad l=1,2.$$
4. From the chosen cluster's predictive, draw $\tilde z_{d,i}$ from $N\big(\mu_d+S_{do}S_{oo}^{-1}(\tilde y_i-\mu_o),\ S_{dd}-S_{do}^2/S_{oo}\big)$ truncated to $(-g_{i,d},\infty)$ if $d_i=1$ and to $(-\infty,-g_{i,d})$ otherwise, then draw $y_{\text{miss},i}$ from the predictive's normal conditional given $(\tilde z_{d,i},\tilde y_i)$. Set $\mathbf z_i=\tilde{\mathbf z}_i+\mathbf g_i$. This is the same as drawing $d_i^*$ truncated at 0.
5. If an auxiliary slot was chosen, open a cluster with its $\Sigma$. Its $\beta^c$ is drawn in step 2 of the sweep (§3.13) before anything uses it.

Scoring on the observed data removes the dependence on the unit's own imputed $y_{\text{miss},i}$, which carries the old cluster's $\sigma_{23}$ and made labels sticky. The other members' latent data still enter, through $\mathbf r_{j,-i}$ and so $\boldsymbol\mu_{ij}$; $\Sigma_j$ enters through $Q_{j,-i}$ and $S_{ij}$. The option `label_step = :augmented` scores $N_3(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{ij},S_{ij})$ on the current latent data and leaves them unchanged.

**Validity.** Algorithm 8 leaves the conditional law of $c_i$ given everything except $\beta^c$ invariant (Neal 2000); since $G_0=G_{0,\beta}\times G_{0,\Sigma}$, $\beta^c$ is integrated analytically while $\Sigma$ is auxiliary. R2 is a block Gibbs update of $(c_i,d_i^*,y_{\text{miss},i})$ under the same marginalization. Because every $\beta^c_j$ is redrawn from its full conditional (§3.4) before any step conditions on it, the sweep is a valid partially collapsed Gibbs sampler (van Dyk & Park 2008).

*Provenance.* R2 is Phase 4b (`bench/phase4b.md`), where Geweke caught a first version that omitted the shift $g_{i,d}$.

### 3.4 Cluster coefficients, shared slopes and covariances

Each is drawn from its full conditional (Gibbs):

- $\beta^c_j\sim N(Q_j^{-1}\mathbf r_j,Q_j^{-1})$ for every occupied cluster (`update_marginal_coefs!`);
- under `:common`, $b\sim N(P_b^{-1}\mathbf f_b,P_b^{-1})$ (`update_global_slopes!`), with
$$P_b=V_g^{-1}+\sum_iH^{g\prime}_i\Sigma_{c_i}^{-1}H^g_i,\qquad \mathbf f_b=V_g^{-1}\boldsymbol\mu_g+\sum_iH^{g\prime}_i\Sigma_{c_i}^{-1}\big(\mathbf z_i-H^c_i\beta^c_{c_i}\big),$$
  accumulated per cluster with the identity of §3.1;
- $\Sigma_j\sim IW\big(\rho+n_j,\ \rho R+\sum_{i\in S_j}\mathbf e_i\mathbf e_i'\big)$ restricted to $\sigma_{11}=1$, where $\mathbf e_i=\mathbf z_i-H^c_i\beta^c_j-H^g_ib$ and $R$ holds the current $\mathbf r$ (`update_marginal_sigmas!`).

### 3.5 Collapsed $\sigma_{23}$ step (R3), an option

With `sigma23_step = true`, after the $\Sigma$ step each cluster's $\sigma_{23}$ is drawn with $y_{\text{miss}}$ integrated out. The likelihood of $(d^*,y_{\text{obs}})$ then does not involve $\sigma_{23}$, so its full conditional is the prior conditional

$$p(\sigma_{23,j}\mid\cdot)\propto|\Sigma_j|^{-(\rho+4)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\rho R\,\Sigma_j^{-1})\big)\quad\text{on}\quad\big|\sigma_{23}-\sigma_{12}\sigma_{13}\big|<\sqrt{(\sigma_{22}-\sigma_{12}^2)(\sigma_{33}-\sigma_{13}^2)},$$

the interval where $\Sigma_j\succ0$. It is drawn exactly by slice sampling with shrinkage from the full interval (Neal 2003), and then every member's $y_{\text{miss}}$ is redrawn from §3.6. This is a valid partially collapsed update: nothing after it conditions on the old $y_{\text{miss}}$.

*Provenance.* R3 (Phase 4c, `bench/phase4c.md`) is valid but did not improve mixing, so it is off by default.

### 3.6 Latent data given parameters

Write $\boldsymbol\xi_i=(\xi_{d,i},\xi_{1,i},\xi_{0,i})'=H_i\beta$ for the unit's mean under its cluster's coefficients plus the global part. Each member's missing outcome is drawn first (`update_latent!`). For a treated unit ($y_{0i}$ missing):

$$y_{0i}\mid d_i^*,y_{1i}\sim N\big(\xi_{0,i}+c_{0d}(d_i^*-\xi_{d,i})+c_{0y}(y_{1i}-\xi_{1,i}),\ \omega_0\big),$$

$$c_{0d}=\frac{\sigma_{22}\sigma_{13}-\sigma_{23}\sigma_{12}}{\sigma_{22}-\sigma_{12}^2},\quad c_{0y}=\frac{\sigma_{23}-\sigma_{13}\sigma_{12}}{\sigma_{22}-\sigma_{12}^2},\quad \omega_0=\sigma_{33}-\frac{\sigma_{13}^2\sigma_{22}-2\sigma_{12}\sigma_{13}\sigma_{23}+\sigma_{23}^2}{\sigma_{22}-\sigma_{12}^2}.$$

Controls are symmetric: swap the indices $2\leftrightarrow3$ and the arms $1\leftrightarrow0$. The selection index is then drawn from

$$d_i^*\mid y_{1i},y_{0i}\sim N\big(\xi_{d,i}+c_{d1}(y_{1i}-\xi_{1,i})+c_{d0}(y_{0i}-\xi_{0,i}),\ \omega_d\big),$$

truncated to $(0,\infty)$ if $d_i=1$ and to $(-\infty,0]$ otherwise, where

$$c_{d1}=\frac{\sigma_{33}\sigma_{12}-\sigma_{23}\sigma_{13}}{D},\quad c_{d0}=\frac{\sigma_{22}\sigma_{13}-\sigma_{23}\sigma_{12}}{D},\quad \omega_d=1-\frac{\sigma_{12}^2\sigma_{33}-2\sigma_{12}\sigma_{13}\sigma_{23}+\sigma_{13}^2\sigma_{22}}{D},\quad D=\sigma_{22}\sigma_{33}-\sigma_{23}^2.$$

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

With `ridge_block = true`, the $\Sigma$ step of §3.4 is replaced, per cluster, by a joint draw in the $(\boldsymbol\delta,\Omega)$ form of §2.3. Given the latent data, $(y_{1i},y_{0i})\mid d_i^*$ is bivariate normal with mean $(\xi_{1,i},\xi_{0,i})+\boldsymbol\delta v_i$, $v_i=d_i^*-\xi_{d,i}$, and covariance $\Omega$, while $d_i^*$ involves neither. So:

1. the outcome coefficients $B$ and $\boldsymbol\delta$ are drawn jointly given $\Omega$, a Gaussian two-equation regression on $(\mathbf x_i,v_i)$ with the cluster prior of $B$ (given the selection coefficients) and $\boldsymbol\delta\mid\Omega\sim N(\mathbf c,\Omega/\Psi_{11})$;
2. then $\Omega\mid B,\boldsymbol\delta\sim IW_2\big(\rho+n_j+1,\ \Psi_{22\cdot1}+E'E+\Psi_{11}(\boldsymbol\delta-\mathbf c)(\boldsymbol\delta-\mathbf c)'\big)$, with $E$ the $n_j\times2$ residuals.

Both are Gibbs steps. In `gaussian`, $\beta\mid\Sigma$ is drawn first and the ridge block follows.

*Provenance.* The ridge block (Phase 4f, `bench/phase4f.md`) is valid but gave no mixing gain, so it is off by default.

### 3.10 The collapsed observed-data move

`collapsed_move` (default `:all` in `marginal` and `gaussian`) updates each cluster's intercepts and $\boldsymbol\delta$ with the latent data integrated out, then redraws the latent data.

**Block and target.** For each occupied cluster $j$ the move updates $\theta_j=(a_{1,j},a_{0,j},\boldsymbol\delta_j)$ under `:outcome`, or $\theta_j=(a_{d,j},a_{1,j},a_{0,j},\boldsymbol\delta_j)$ under `:all`, the $a$'s being the intercept entries of the cluster's coefficients. Everything else, including $\Omega_j$ and the slopes, is held fixed, and the members' latent data are integrated out. The target is

$$\log\pi(\theta_j)=\log N\big(\mathbf a^{\text{blk}}_j\mid\boldsymbol\mu_I,V_I\big)+\log N_2\big(\boldsymbol\delta_j\mid\mathbf c,\Omega_j/\Psi_{11}\big)+\sum_{i\in S_j}\ell_i(\theta_j)+\text{const},$$

where $N(\boldsymbol\mu_I,V_I)$ is the conditional of the block's intercepts given the cluster's other coefficients under the current prior of $\beta^c$ (with the hierarchy, independent $N(m_l,\tau_l^2)$; in `gaussian`, the fixed prior), $\boldsymbol\delta\mid\Omega$ is the factor of §2.3 with the current $\mathbf r$, and $\ell_i$ is the observed-data (Heckman 1979) log-likelihood with $q_i=\mathbf w_i'\gamma_j$ on the full coefficient vector:

$$\ell_i=\begin{cases}\log N(y_i\mid\xi_{1,i},\sigma_{22})+\log\Phi\Big(\dfrac{q_i+(\sigma_{12}/\sigma_{22})(y_i-\xi_{1,i})}{\sqrt{1-\sigma_{12}^2/\sigma_{22}}}\Big),&d_i=1,\\[2ex]\log N(y_i\mid\xi_{0,i},\sigma_{33})+\log\Phi\Big(-\dfrac{q_i+(\sigma_{13}/\sigma_{33})(y_i-\xi_{0,i})}{\sqrt{1-\sigma_{13}^2/\sigma_{33}}}\Big),&d_i=0.\end{cases}$$

Here $\sigma_{kk}=\Omega_{kk}+\delta_k^2$ and $\sigma_{23}=\Omega_{12}+\delta_1\delta_2$ move with $\boldsymbol\delta$. With $\Omega_j$ fixed, its IW$_2$ factor is a constant, and no Jacobian enters.

**Steps.** For each occupied cluster:

1. Propose $\theta'=\theta+\lambda U^{-1}\mathbf e$, $\mathbf e\sim N(\mathbf 0,I)$, where $U'U=n_jC^{-1}+P_{\text{prior},j}$ and $P_{\text{prior},j}=\mathrm{blockdiag}(V_I^{-1},\ \Psi_{11}\Omega_j^{-1})$. The proposal covariance is $S_j=\lambda^2(n_jC^{-1}+P_{\text{prior},j})^{-1}$, where $C^{-1}$ is a per-unit information matrix shared by all clusters.
2. Accept with probability $\min\{1,\pi(\theta')/\pi(\theta)\}$. $S_j$ depends only on what the move holds fixed and on $(C^{-1},\lambda)$, so the proposal is symmetric.
3. Repeat steps 1–2 `collapsed_steps` times (default 1).
4. Accepted or not, redraw every member's $(d^*_i,y_{\text{miss},i})$ jointly given $(y_i,d_i,\theta_j,\Sigma_j)$, as in step 4 of §3.3 with the unit's full mean and no shift.

**Validity.** Write $L$ for the members' latent data and $\pi(\theta,L)=\pi(\theta)\,p(L\mid\theta)$ for the conditional of $(\theta_j,L)$ given everything else; $\pi(\theta)$ above is its $\theta$-marginal. The MH steps leave $\pi(\theta)$ invariant, and the exact redraw $L\sim p(L\mid\theta)$ then restores $\pi(\theta,L)$ whatever $L$ was, so several MH steps followed by one redraw are valid. This is a partially collapsed step: the redraw overwrites all of $L$, and nothing after the move conditions on the old latent data.

**Adaptation.** $C^{-1}$ starts at $I$ and $\lambda$ at 1. During sweeps $1,\dots,A$ of the chain, with $A$ = `collapsed_adapt` (default 1000) counted over `dpm!` calls:

- after each MH step, $\log\lambda\leftarrow\log\lambda+t^{-0.6}\big(\min(1,\pi(\theta')/\pi(\theta))-0.30\big)$, a Robbins–Monro recursion (Robbins & Monro 1951) toward acceptance 0.30, with $t$ the number of adaptive steps so far;
- on every 10th adaptive sweep, before proposing, for each cluster with $n_j\ge10$, the Hessian $H$ of $\sum_{i\in S_j}\ell_i$ at the current $\theta_j$ is computed by central differences (step $10^{-3}$); if $-H/n_j$ is finite and positive definite, it is averaged into $C^{-1}$ (a running mean over the accepted Hessians).

From sweep $A+1$ on, $(C^{-1},\lambda)$ are frozen and the kernel is the fixed one above. The adaptive sweeps use the current state to set the proposal, so they do not leave $\pi$ invariant (Andrieu & Thoms 2008; Roberts & Rosenthal 2009). They are burn-in: discard at least the first $A$ sweeps. `dpm!` warns while the chain is within its first $A$ sweeps, and `effects` and `rand_ppd` warn when their `burn` keeps a draw from them.

The move needs an intercept in both formulas, and `dpm_init` throws otherwise; without intercepts pass `collapsed_move = :none`.

*Provenance.* The move is Phase 4g (`bench/phase4g.md`); Phase 6d made it the `marginal` default after it cut the stuck rate by 13 points and gave 1.6–2.3× ESS on the gaussian cells (`bench/phase6d.md`), 6e confirmed it on weak-instrument data, and 6f made it the `gaussian` default.

### 3.11 The burn-in hold

`burnin_hold` holds $b$ and $(\mathbf m,T)$ fixed at the start of the chain. Its default `:auto` gives $H=500$ held sweeps for `model = "marginal"` with `slopes = :common` and `hierarchical = true`, and $H=0$ otherwise (`hold_sweeps`). An integer sets $H$ directly; an integer above 0 outside that scope is an error.

Before the chain's first sweep, the sampler copies the state, puts every unit in one cluster with $\theta$ drawn from the prior (§3.12), and runs 300 sweeps without the label step, numbered 1 to 300 so that its own collapsed move adapts. The fit is the average of $b$, $\mathbf m$ and $\tau^2$ over sweeps 101–300, computed with `Xoshiro(rand(rng, UInt64))`, which takes one draw from the chain's generator. The chain's $b$ (in every cluster), $\mathbf m$ and $\tau^2$ are set to the fit. During sweeps $1,\dots,H$ the steps that update $b$ (§3.4) and $(\mathbf m,T)$ (§3.8) are skipped; every other step runs as usual.

The held sweeps are burn-in. From sweep $H+1$ on, every sweep is the standard kernel, so the hold changes only where the chain starts.

With the defaults, discard the first $\max(A,H)=\max(1000,500)=1000$ sweeps. `dpm!` warns while the chain is within its first $\max(A,H)$ sweeps, and `effects` and `rand_ppd` warn when their `burn` keeps a draw from them. If $H\ge A>0$ with the move on, `dpm_init` warns (`warn_hold_adapt`) that the move then adapts only to the held state; the chain is still valid. If the chain has already started, or its first call used `test = true`, no fit is computed and the sweeps up to $H$ hold the current values.

*Provenance.* The hold (Phase 7, `bench/phase7_confirm.md`) removed almost all early traps on mixture data at $n=2000$, for 1–2% more time per chain.

### 3.12 Initial state

`dpm_init(raw, priors, params; rng)` draws the labels uniformly on $\{1,\dots,J\}$ ($J$ = `priors.prior_dp.J`, 20 by default; renumbered $1,\dots,k$ for `marginal` and `dpm`) and each cluster's $(\beta_j,\Sigma_j)$ from the prior with the priors' $R$; in `marginal`, $b$ is cluster 1's draw of the slopes. It sets $(\mathbf m,T)=(\boldsymbol\mu_m,V_m)$, $\mathbf r=(R_{22},R_{33})$ under `sigma_scale = :hier`, $\alpha$ = `alpha`, $C^{-1}=I$ and $\lambda=1$; $d_i^*$ is drawn from $N(0,1)$ truncated to agree with $d_i$, and $y_{1i}=y_{0i}=y_i$. The hold's fit (§3.11) is computed at the first `dpm!` call.

### 3.13 One sweep

Each `marginal` sweep (`marginal_sweep!`) starts by setting the intercept block of the $\beta^c$ prior to the current $(\mathbf m,T)$, then runs:

| Step | Update | Status | Section |
|---|---|---|---|
| 1 | Labels with $\beta^c$ integrated out: R2, jointly with $d^*$ and $y_{\text{miss}}$ | default; `label_step = :augmented` option | 3.3 |
| 2 | $\beta^c_j$ for every occupied cluster | always | 3.4 |
| 3 | Shared slopes $b$ | `:common`; skipped during the hold | 3.4, 3.11 |
| 4 | $\Sigma_j$ | default; replaced by the ridge block with `ridge_block = true` | 3.4, 3.9 |
| 5 | Collapsed move and latent redraw, per cluster | default `:all`; adapts in sweeps $1..A$ | 3.10 |
| 6 | $\sigma_{23,j}$ with $y_{\text{miss}}$ integrated out, then $y_{\text{miss}}$ (R3) | option `sigma23_step = true` | 3.5 |
| 7 | Latent refresh: $y_{\text{miss}}$, then $d^*$, per cluster | always | 3.6 |
| 8 | $\alpha$ | unless `alpha_shape = 0` | 3.7 |
| 9 | $\mathbf m$, then $\tau^2$ | `hierarchical = true`; skipped during the hold | 3.8 |
| 10 | $\mathbf r$ | `sigma_scale = :hier` (default) | 2.2 |

`gaussian` ($k=1$, `update_gaussian_params!`) has no labels, no $\alpha$ and no hierarchy. Its sweep is: $\Sigma\mid\beta$ then $\beta\mid\Sigma$ (or $\beta\mid\Sigma$ then the ridge block); the collapsed move; R3 if on; the latent refresh; $\mathbf r$ if `:hier`.

### 3.14 Other samplers in the package

- `gaussian`: the $k=1$ benchmark with the fixed prior $\beta\sim N(\boldsymbol\mu,V_0)$ (§3.13). `dpm_init` resets $J$ to 1, with a warning.
- `blocked`: truncated stick-breaking (Ishwaran & James 2001) with $J=20$, $v_j\sim\mathrm{Beta}(1+n_j,\ \alpha+\sum_{l>j}n_l)$, $v_J=1$, and $\alpha\mid v\sim\mathrm{Gamma}\big(a+J-1,\ b-\sum_{j<J}\log(1-v_j)\big)$, on the augmented data with the fixed prior and `sigma_scale = :fixed`. Its chains disagree on $k$ (R-hat 1.32–1.48, `bench/phase4a.md`), so it is a cross-check for treatment effects only.
- `dpm`: the original Pólya-urn sampler, superseded. Its new-cluster weight uses $(\beta^*,\Sigma^*)$ drawn from the posterior given $\mathbf z_i$ alone instead of the prior predictive, so it does not target the posterior (`docs/sampler_review.md`).
- `fmn`: a legacy finite mixture with $J$ components and $\mathrm{Dir}(\alpha/J,\dots,\alpha/J)$ weights integrated out: label weights $(n_{-i,j}+\alpha/J)\,N_3(\mathbf z_i\mid H_i\beta_j,\Sigma_j)$, with $\alpha$ fixed at `alpha`; `dpm_init` warns when `alpha_shape` is not 0.

---

## 4. Estimands

### 4.1 Per-draw treatment effects

`effects(out, input; burn, n_g0 = 20, weights = :dirichlet, target = :conditional)` computes, for each saved draw $t$ after `burn`, a mixture $\sum_j\pi_jN_3(H\beta_j,\Sigma_j)$ and three effects from it.

**Weights.** For `marginal` and `dpm`, $(\pi_1,\dots,\pi_k,\pi_0)\sim\mathrm{Dir}(n_1,\dots,n_k,\alpha)$ (`weights = :mean` uses its mean), and $\pi_0$, the mass off the occupied clusters, is split equally over $n_{g0}$ fresh draws from $G_0$. With `n_g0 = 0` there is no $\pi_0$, and the weights are $\mathrm{Dir}(n_1,\dots,n_k)$. In `marginal`, a $G_0$ draw takes $\beta^c\sim N(\boldsymbol\mu_c,V_c)$ with the draw's $(\mathbf m,T)$, the draw's $b$, and $\Sigma\sim IW(\rho,\rho R^{(t)})$ with the draw's $\mathbf r$. In `dpm`, it takes $\beta\sim N(\boldsymbol\mu,V_0)$ and the priors' $R$. `blocked` uses the stick weights, `fmn` uses $n_j/n$, and `gaussian` uses $\pi_1=1$.

**Effects.** Let $\Delta_j(\mathbf x)=\mathbf x'(\beta_{1j}-\beta_{0j})$ and $q_j=\mathbf w'\gamma_j$. With $\sigma_{11}=1$, $E[u_k\mid v>-q]=\sigma_{1k}\phi(q)/\Phi(q)$ and $E[u_k\mid v<-q]=-\sigma_{1k}\phi(q)/(1-\Phi(q))$, so the mixture's effects on the treated and untreated at $(\mathbf x,\mathbf w)$ are

$$\mathrm{TT}(\mathbf x,\mathbf w)=\frac{\sum_j\pi_j\Phi(q_j)\big[\Delta_j(\mathbf x)+(\sigma_{12,j}-\sigma_{13,j})\phi(q_j)/\Phi(q_j)\big]}{\sum_j\pi_j\Phi(q_j)},$$

$$\mathrm{TUT}(\mathbf x,\mathbf w)=\frac{\sum_j\pi_j\big(1-\Phi(q_j)\big)\big[\Delta_j(\mathbf x)-(\sigma_{12,j}-\sigma_{13,j})\phi(q_j)/(1-\Phi(q_j))\big]}{\sum_j\pi_j\big(1-\Phi(q_j)\big)}.$$

The per-draw estimands, on the original $y$ scale, are

$$\mathrm{PATE}^{(t)}=s_y\sum_j\pi_j\,\bar{\mathbf x}'(\beta_{1j}-\beta_{0j}),\qquad \mathrm{PATT}^{(t)}=\frac{s_y}{n_1}\sum_{i:d_i=1}\mathrm{TT}(\mathbf x_i,\mathbf w_i),\qquad \mathrm{PATU}^{(t)}=\frac{s_y}{n_0}\sum_{i:d_i=0}\mathrm{TUT}(\mathbf x_i,\mathbf w_i),$$

with $\bar{\mathbf x}=\frac1n\sum_i\mathbf x_i$ and $n_1,n_0$ the numbers of treated and untreated units. "Population" means units drawn from the fitted mixture with covariates distributed as in the sample: PATE is $\frac1n\sum_iE[y_1-y_0\mid\mathbf x_i]$ under the mixture, and PATT and PATU average over the treated and untreated units' own $(\mathbf x_i,\mathbf w_i)$. The mass off the occupied clusters is $\pi_0G'$ with $G'\sim\mathrm{DP}(\alpha,G_0)$; the code replaces $G'$ by an equal-weight empirical measure of $n_{g0}$ draws from $G_0$. That approximates $G_0$, not a draw of $G'$, so the per-draw estimands slightly understate the variance that comes from $G'$. Under `:common`, $\Delta_j(\mathbf x)=(a_{1,j}-a_{0,j})+\tilde{\mathbf x}'(\tilde\beta_1-\tilde\beta_0)$. The effects are label-invariant.

**Target.** The formulas above are the default, `target = :conditional`. Every unit has the same weight in every draw, so the intervals hold the sample's covariates fixed. With `target = :population`, each draw takes one vector of unit weights $\boldsymbol\zeta\sim\mathrm{Dir}(1,\dots,1)$ over the $n$ units, the Bayesian bootstrap (Rubin 1981), and

$$\mathrm{PATE}^{(t)}=s_y\sum_{i=1}^n\zeta_i\sum_j\pi_j\Delta_j(\mathbf x_i),\qquad \mathrm{PATT}^{(t)}=s_y\,\frac{\sum_{i:d_i=1}\zeta_i\,\mathrm{TT}(\mathbf x_i,\mathbf w_i)}{\sum_{i:d_i=1}\zeta_i},\qquad \mathrm{PATU}^{(t)}=s_y\,\frac{\sum_{i:d_i=0}\zeta_i\,\mathrm{TUT}(\mathbf x_i,\mathbf w_i)}{\sum_{i:d_i=0}\zeta_i}.$$

Given the parameters, each has its `:conditional` value as its mean. Its variance is that of the unit effects in its group (all, treated or untreated units; divisor $m$, the group's size) divided by $m+1$. So the posterior means stay the same, and the intervals add the sampling variation of the covariates. The weights assume units drawn independently from the population. Survey weights and clustered samples are not handled.

PATT and PATU keep the realized $d_i$. The model's own posterior for PATT would weight unit $i$ by $\zeta_i\Pr(d=1\mid\mathbf x_i,\mathbf w_i)$ over all $n$ units. Keeping $d_i$ is an approximation: $d$ enters both the posterior of the parameters and the weights, as if the two were independent. It leaves the posterior mean unchanged and does not use the fitted propensity a second time. As a consequence, $\mathrm{PATE}=\Pr(d=1)\,\mathrm{PATT}+\Pr(d=0)\,\mathrm{PATU}$ does not hold draw by draw.

The weights are independent across draws, so under `:population` R-hat falls and the ESS rises although the chain mixes no better. Judge convergence with `:conditional`. The weights come from their own generator, seeded from `rng`, so the mixture draws are the same under both targets.

With saved latent draws (`latent_thin > 0`), `effects` also returns the sample effects SATT and SATU: $s_y$ times the mean of $y_{1i}-y_{0i}$ over the treated and over the untreated units, with the observed outcome against the imputed counterfactual. They are the same under both targets.

`effects_summary` pools the draws over chains and reports the mean, sd, quantiles (credible intervals), bulk ESS and R-hat (§4.4). All chains must have the same target.

### 4.2 Predictive distribution of individual gains

`rand_ppd(out, input, xnew, wnew; burn)` draws, for each saved draw $t$ after the first `burn`, the latent triple of a new unit. In `marginal` it picks an occupied cluster with probability $\propto n_j$ or a new one, drawn from $G_0$ as in §4.1, with probability $\propto\alpha$, and draws $\mathbf z_{\text{new}}\sim N_3(H_{\text{new}}\beta,\Sigma)$. `dpm_ate` returns $s_y(y_{1,\text{new}}-y_{0,\text{new}})$ for every draw and, as `tt`, for the draws with $d^*_{\text{new}}>0$. Their spread includes the unit's own errors and depends on $\sigma_{23}$ (§1.3): it is a predictive distribution for one individual, not a credible interval for an average effect.

### 4.3 Share who benefit: sensitivity and bounds [planned]

**Sensitivity [planned].** Report $\Pr(y_1>y_0)$ under several priors for $\sigma_{23}$: $\rho_{10}=0$, uniform on the positive-definite interval of §3.5, and its endpoints. R3's slice sampler can redraw $\sigma_{23}$ on the saved draws.

**Bounds [planned].** The distribution of $\Delta=y_1-y_0$ is not identified, but its cdf is bounded by functionals of the identified marginals $F_1$ and $F_0$. For every $y$, $\{y_1\le y\}\cap\{y_0>y-\delta\}\subset\{\Delta\le\delta\}$ and $\{\Delta\le\delta\}\subset\{y_1\le y\}\cup\{y_0>y-\delta\}$. Taking probabilities and optimizing over $y$ gives

$$\max\Big(\sup_y\{F_1(y)-F_0(y-\delta)\},\,0\Big)\le F_\Delta(\delta)\le1+\min\Big(\inf_y\{F_1(y)-F_0(y-\delta)\},\,0\Big),$$

with no continuity condition on $F_0$. These are the Makarov (1982) bounds, which are pointwise sharp (Williamson & Downs 1990; Fan & Park 2010). The share who benefit, $1-F_\Delta(0)$, lies between one minus the upper bound and one minus the lower bound at $\delta=0$. In the model, $F_k$ is the per-draw mixture cdf of $y_k$ averaged over the sample's covariates.

### 4.4 Diagnostics

- The separated share is, at each saved draw, the share of units in clusters with fewer than 5% or more than 95% treated members (`out.out_sep`). For `marginal`, `dpm!` warns when its posterior mean exceeds 0.05.
- $k_{\ge5\%}$, the number of clusters holding at least 5% of the units, is reported by the bench (`bench/coverage.jl`) because raw $k$ is inflated by tiny clusters from the DP tail.
- `rhat(chains)` is the larger of the split R-hats $\sqrt{\hat V^+/W}$ of the rank-normalized draws, $\Phi^{-1}\big((r-0.375)/(S+0.25)\big)$, and of the folded draws $\lvert x-\mathrm{median}\rvert$ (Vehtari et al. 2021).
- `ess_bulk` is the multi-chain ESS of the rank-normalized split chains, with $\hat\rho_t=1-(W-\overline{\text{acov}}_t)/\hat V^+$ summed by Geyer's (1992) initial monotone sequence; `ess_mean` uses the raw split chains.
- `partition_summary(out)` needs saved labels. It returns the posterior similarity matrix $\hat p_{ii'}=\Pr(c_i=c_{i'})$, and as point partition the saved partition minimizing the Binder (1978) loss with equal costs, $\sum_{i<i'}\lvert\mathbf 1(c_i=c_{i'})-\hat p_{ii'}\rvert$, searched over up to 500 evenly spaced saved partitions as in Dahl (2006), and the posterior of $k$.

---

## 5. Validation

### 5.1 Geweke tests

The harness (`test/GewekeHarness.jl`, run by `bench/geweke.jl`) compares the forward simulator `prior_draw`, which draws $(\alpha,c,\theta,\mathbf z)$ from the prior without the samplers' own prior code, with a successive-conditional simulator that alternates "simulate $\mathbf z$ given $(c,\theta)$" with one sweep (Geweke 2004). Both use $n=20$ units of `generate_hedonic_data` and C3 priors. The main runs use 500k sweeps against 500k forward draws, several variants 200k, and the planted-bug runs 50k. The statistics are label-invariant functions of $\theta$, the partition and the latent residuals, and their squares; the z-scores use the sweep chain's ESS.

The harness moves the latent steps (R3 and the latent refresh) to the front of the sweep, so that the statistics see their output. This changes the order of the steps, and is valid because each step of §3.13 is $\pi$-invariant on its own once two pairs are kept intact: the label step with the $\beta^c$ draw that follows it (adjacent in both orders), and the collapsed move with its own latent redraw. The reordering cuts the sweep between the move and R3, and any order of $\pi$-invariant blocks leaves $\pi$ invariant.

The runs cover `marginal` in both slope modes with each option, `gaussian` and `blocked`. Every run passed the pre-stated rule: max |z| < 3.5 passes, and 3.5–4.5 needs seeds 2 and 3 below 3.5 (`bench/geweke_4g_long.md`). The largest values were 3.52 (`marginal :cluster :outcome`, seed 1; seeds 2 and 3 gave 2.37 and 1.99), 3.43 (the move-off control) and 3.01 (`:cluster :all`, 500k).

Planted bugs fail, with max |z| from 4.9 to 370: $\Sigma_j$ with $\rho+n_j+1$ degrees of freedom, the predictive without $HQ^{-1}H'$, Escobar–West without the random indicator, R2 without the shift $g_d$ (62 under `:common`) or without the $\Phi$ term, the $\mathbf r$ update with shape $a_r+k\rho$, auxiliary draws at C3's $r$, the move without its prior, and the move holding $\Sigma_{uu}$ instead of $\Omega$ (`bench/phase4a.md`, `bench/phase4b.md`, `bench/phase6a_prime.md`, `bench/geweke_4g_long.md`). The move's "no redraw" bug is invalid but only weakly visible to this harness.

The hold is not Geweke-tested; unit tests check that sweeps after $H$, and chains with $H=0$, run the standard kernel bit for bit.

### 5.2 Gold standard

For $k=1$, `obsdata_sampler` samples the observed-data posterior directly, with no data augmentation: random-walk Metropolis on $(\beta,\boldsymbol\delta,\text{log-Cholesky of }\Omega)$ with the Heckman likelihood, a proposal adapted during burn-in (Haario et al. 2001) and then frozen. The data-augmentation chains match it to the third decimal from every initialization (`bench/phase5b.md`).

### 5.3 Coverage

Tier 1 (`bench/phase6b.md`) ran `simulate_selection` scenarios `:gaussian` and `:mixture` at $n\in\{500,2000\}$ and $R^2\in\{0.5,0.95\}$, 100 replications per cell, and led to the learned scale. Phase 6d (`bench/phase6d.md`) crossed `sd_intercept_d` $\in\{0.5,1\}$ with the move off and `:all` over six cells (40–150 replications) and led to the move as default.

Tiers 2–4 (`bench/coverage_tiers.md`) ran the defaults as the README gives them ($M=12000$, thin 6, 4 chains) at $n=2000$, 50–100 replications per cell. Under misspecification (`:skewed`, `:roy`, $R^2\in\{0.5,0.95\}$), PATE and PATU covered 0.93–1.00 with $|\text{bias}|\le 0.006$. PATT covered 0.95–0.97 at $R^2=0.5$ and 0.78–0.83 at $R^2=0.95$ (§5.5). In realistic mode (`r2 = 0.7`) coverage was 0.88–0.98. With a weak instrument (median first-stage F 6–24), coverage was 0.97–1.00, with intervals about three times as wide as tier 1's runs at iv $=1$ ($M=6000$) and 21–51 of 60 replications with max R-hat below 1.05. On tier 1's mixture cell at $n=2000$, $R^2=0.95$, the same 100 datasets gave 7 replications with PATE or PATU R-hat > 1.1 against 72 in tier 1 ($M=6000$, no move or hold), with unchanged coverage (PATE / PATT / PATU 1.00 / 0.94 / 0.99).

### 5.4 Mixing

The mixing studies (`bench/phase4g.md`, `bench/phase6e.md`, `bench/phase6f.md`, `bench/phase7_diag.md`, `bench/phase7_confirm.md`, `bench/phase7_stage6.md`) report ESS per 1000 draws and the share of replications with R-hat > 1.1. Phase 7 found that the remaining stuck chains at $n=2000$ mix slowly through the partition. With the hold and twice the sweeps, 4 of the 28 reps still stuck under the hold alone stay stuck; those 28 were selected because they were stuck, so part of the drop is regression to the mean.

### 5.5 Known limitations

- On mixture data at $n=500$, PATT is biased by about $-0.2$ and covers 0.83–0.85 with the defaults (0.85 at $R^2=0.5$, bias $-0.21$; `bench/phase7_confirm_summary.md`). The cause is the selection-intercept prior pulling cluster propensities together (6c). The hold does not change it.
- On mixture data at $n=2000$ and $R^2=0.5$, PATT covers only 0.78–0.82 although its bias is small, $-0.05$ to $-0.06$ (40 replications; `bench/phase6d.md`, `bench/phase7_confirm_summary.md`).
- PATT averages $TT(x,w)$ over the sample's treated units, and by default its interval holds their covariates fixed. At $R^2=0.95$ the interval is narrow enough that the sample-to-population variation of those covariates matters: PATT covered the population truth 0.78 (`:roy`) and 0.83 (`:skewed`) with bias below 0.002, and the sample truth (the mean of $y_1-y_0$ over the sample's treated units) 0.97 and 0.95 (`bench/coverage_tiers.md`). On Gaussian data it was 0.91 at $M=6000$ (`bench/phase6b.md`). On new data at $M=12000$ it was 0.87 (`:roy`), 0.88 (`:skewed`) and 0.77 (`:gaussian`), and PATE was below nominal too, at 0.88, 0.95 and 0.85 (`bench/pop_target.md`). `target = :population` adds the missing variation (§4.1). In that second study it raised the pooled PATT coverage from 0.84 to 0.92 (180 replications, 95% Wilson interval 0.87–0.95), with PATT intervals 26% wider. That passed the rule set before the run (at least 0.918) by one replication, so a small shortfall is not ruled out. Mixture data, $n=500$ and `slopes = :cluster` have not been tested with it.
- With the defaults at $M=6000$, 28% of the mixture $n=2000$ replications still have R-hat > 1.1. Use $M=12000$ (thin 6) and at least 4 chains, and check R-hat. At $M=12000$, 7 of 100 replications of the mixture $R^2=0.95$ cell had R-hat > 1.1.
- Mixing and identification both weaken as the instrument weakens. With a median first-stage F of 6–24, coverage held at 0.97–1.00, but the intervals were about three times as wide as tier 1's runs at iv $=1$ ($M=6000$), and only 21–51 of 60 replications had max R-hat below 1.05.
- `label_step = :augmented` with the move on has no Geweke validation, because the harness cannot switch it (`bench/phase6e.md`).

---

## Appendix A. Defaults

**`InputParams(model = m)`**, generated from Julia at commit `a45e3c7`. `hold_sweeps(p)` is the resolved value of `burnin_hold`.

| Field | `marginal` | `gaussian` | `blocked` | `dpm` | `fmn` | Decided in |
|---|---|---|---|---|---|---|
| `M` | 100 | 100 | 100 | 100 | 100 | original |
| `scale_data` | (true, true) | (true, true) | (true, true) | (true, true) | (true, true) | code fixes, 2026-12 (before: (false, false)); C3 assumes (true, true) |
| `verbose` | true | true | true | true | true | original |
| `model` | — | — | — | — | — | default `"marginal"`, code fixes, 2026-12 (before: `"dpm"`) |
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
| `collapsed_move` | :all | :all | :none | :none | :none | Phase 6d for `marginal`, 6f for `gaussian` (`bench/phase6d.md`, `bench/phase6f.md`) |
| `collapsed_steps` | 1 | 1 | 1 | 1 | 1 | Phase 4g (`bench/phase4g.md`) |
| `collapsed_adapt` | 1000 | 1000 | 1000 | 1000 | 1000 | Phase 4g |
| `burnin_hold` | :auto | :auto | :auto | :auto | :auto | Phase 7 (`bench/phase7_stage6.md`) |
| `hold_sweeps(p)` | 500 | 0 | 0 | 0 | 0 | Phase 7 (`bench/phase7_confirm.md`) |

`hierarchical`, `slopes`, `label_step` and `ridge_block` affect only the samplers that implement them. The model-dependent defaults of `sigma_scale` and `collapsed_move` are set by the keyword constructor, so changing `p.model` afterwards does not update them; `burnin_hold = :auto` is resolved at each use and does follow such a change. The positional constructors give `burnin_hold = 0`, and those of 14 arguments also `collapsed_move = :none`. The 3-argument form `InputParams(M, scale_data, verbose)` gives `model = "dpm"`.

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
| auxiliary draws $M_{\text{aux}}$ | 2 | `DesignA` (`m_aux`) | Phase 4a |
| hyperprior of $\tau_l^2$ | $IG(3,2s_l^2)$ | `DesignA` | Phase 4d |
| `AUTO_HOLD` | 500 | `src/gibbsinput.jl` | Phase 7 |
| hold fit sweeps, averaging window | 300; 101–300 | `BURNIN_FIT_SWEEPS`, `BURNIN_FIT_AVG` | Phase 7 (`bench/phase7_diag.md`, arm D6) |
| move: target acceptance, RM exponent | 0.30; $t^{-0.6}$ | `collapsed_cluster!` | Phase 4g |
| move: Hessian every, min $n_j$, step | 10th adaptive sweep; 10; $10^{-3}$ | `collapsed_move!`, `num_hessian` | Phase 4g |
| move: initial $C^{-1}$, $\lambda$ | $I$; 1 | `CollapsedAdapt` | Phase 4g |
| separated thresholds; warning level | 0.05 / 0.95; 0.05 | `separated_share`, `warn_separated` | Phase 4d |
| `effects`: `n_g0`, `weights` | 20; `:dirichlet` | `effects` | Phase 5 (`bench/phase5.md`) |
| `effects`: `target` | `:conditional` | `effects` | `docs/briefs/population_target_brief.md` |
| partition candidates | 500 | `partition_summary` | Phase 5 |
| `r = :auto` clamp | $[0.01,0.5]$ | `auto_sigma_scale` | Phase 6a |
| slice sampler cap | 10,000 shrinkage steps | `slice_sigma23` | Phase 4c |

---

## Appendix B. Code map

Line numbers are for commit `afeaacb`. "Unit test" names the test set that covers the formula; "Doc check" names the test set of `docs/checks/model_doc_checks.jl` that checks this document's statement of it. The result $\nu_\Omega=\rho$ of §2.3 is confirmed by that script's Monte Carlo test, which rejects $\rho+1$, and by the Geweke forward means: $E[\sigma_{22}]=2E[\Omega_{11}]=2\rho\cdot0.153/(\rho-3)=0.437$ (`bench/geweke_4d_long.md`).

| Item | Function | File:line | Unit test | Doc check |
|---|---|---|---|---|
| §2.1 standardization | `standardize`, `dpm_init` | `src/misc_functions.jl:120`, `src/dpm_init.jl:72` | none | none |
| §2.2 default priors | `setup_default_priors` | `src/simulation_utils.jl:180` | `test_priors.jl` "Default priors are C3" | §1-2 |
| §2.2 hyperpriors of $(\mathbf m,T)$ | `DesignA` | `src/dpm_marginal.jl:86` | `test_hierarchical.jl` | §3.8 |
| §2.2 $\mathbf r$ update | `update_sigma_scale!` | `src/sampler_functions.jl:387` | `test_sigma_scale.jl` "r_k \| Omega" | §2.2 |
| §2.2 current $R$ | `sigma_R`, `draw_R` | `src/sampler_functions.jl:378`, `src/effects.jl:88` | `test_sigma_scale.jl` "option wiring" | none |
| §2.2 `r = :auto` | `auto_sigma_scale` | `src/simulation_utils.jl:237` | `test_auto_scale.jl` | none |
| §2.3 restricted IW | `NobileWishart` | `src/misc_functions.jl:30` | `test_phase1_fixes.jl` "NobileWishart matches brute-force" | §2.3 |
| §2.3 $(\boldsymbol\delta,\Omega)$ form | `sigma_delta_omega`, `RidgePrior` | `src/ridge_block.jl:38`, `:29` | `test_ridge_block.jl` "prior mapping" | §2.3 |
| §3.1 statistics | `stats_add!`, `cluster_Qr` | `src/dpm_marginal.jl:258`, `:295` | `test_designA.jl` "statistics" | none |
| §3.2 predictive | `predictive!`, `post_cache!` | `src/dpm_marginal.jl:413`, `:409` | `test_designA.jl` "collapsed predictives" | §3.2 (S1) |
| §3.3 labels | `update_marginal_labels!` | `src/dpm_marginal.jl:421` | `test_designA.jl` | none |
| §3.3 R2 score | `r2_score` | `src/dpm_marginal.jl:330` | `test_designA.jl` "R2 observed-data score" | §3.3 |
| §3.3 R2 draw | `r2_draw` | `src/dpm_marginal.jl:340` | `test_designA.jl` "R2 draws" | §3.3 (S2) |
| §3.4 $\beta^c_j$ | `update_marginal_coefs!` | `src/dpm_marginal.jl:536` | `test_designA.jl` "beta^c and b draws" | none |
| §3.4 $b$ | `update_global_slopes!` | `src/dpm_marginal.jl:550` | `test_designA.jl` "beta^c and b draws" | §3.4 (S3) |
| §3.4 $\Sigma_j$ | `update_marginal_sigmas!` | `src/dpm_marginal.jl:582` | Geweke planted bug (4a) | §3.4 (S3) |
| §3.5 R3 density, interval | `sigma23_logdens`, `sigma23_interval` | `src/sampler_functions.jl:415`, `:428` | `test_sigma23.jl` | §3.5 |
| §3.5 R3 step | `slice_sigma23`, `update_sigma23!` | `src/sampler_functions.jl:436`, `:452` | `test_sigma23.jl` | none |
| §3.6 latent conditionals | `LatentMoments` | `src/sampler_functions.jl:242` | `test_phase3_refactor.jl` "kernels" | §3.6 |
| §3.6 latent refresh | `update_latent!` | `src/sampler_functions.jl:270` | Geweke (latent-first) | none |
| §3.7 $\alpha$ | `update_alpha!` | `src/sampler_functions.jl:292` | `test_phase1_fixes.jl` "Fix 3" | §3.7 |
| §3.8 $(\mathbf m,T)$ | `update_hyper!`, `sync_hyper!` | `src/dpm_marginal.jl:200`, `:186` | `test_hierarchical.jl` "m \| a, tau2" | §3.8 |
| §3.9 ridge block | `ridge_theta_post`, `ridge_omega_post`, `ridge_draw` | `src/ridge_block.jl:53`, `:106`, `:133` | `test_ridge_block.jl` "conditionals" | none |
| §3.10 Heckman likelihood | `obs_loglik` | `src/observed_data.jl:16` | `test_observed_data.jl` "log-likelihood" | §3.10 |
| §3.10 move target | `collapsed_logtarget`, `collapsed_block`, `cond_gauss` | `src/collapsed_move.jl:137`, `:98`, `:65` | `test_collapsed_move.jl` "target = prior x" | §3.10 |
| §3.10 proposal, adaptation | `collapsed_cluster!`, `num_hessian` | `src/collapsed_move.jl:196`, `:153` | `test_collapsed_move.jl` "adaptation" | §3.10 (S4) |
| §3.10 latent redraw | `collapsed_redraw!` | `src/collapsed_move.jl:169` | `test_collapsed_move.jl` "joint latent redraw" | none |
| §3.10 per sweep | `collapsed_move!` | `src/collapsed_move.jl:241` | `test_collapsed_move.jl` "wiring" | none |
| §3.11 hold length | `hold_sweeps`, `AUTO_HOLD` | `src/gibbsinput.jl:170`, `:156` | `test_burnin_hold.jl` | none |
| §3.11 hold fit | `burnin_fit`, `set_burnin_fit!` | `src/dpm_marginal.jl:702`, `:731` | `test_burnin_hold.jl` "one-cluster fit" | none |
| §3.11 warnings | `warn_adapting`, `warn_hold_adapt`, `warn_burn_adapt` | `src/dpm_init.jl:307`, `:326`, `src/effects.jl:261` | `test_burnin_hold.jl` "warnings" | none |
| §3.12 initial state | `dpm_init` | `src/dpm_init.jl:27` | `testdpm_init.jl` | none |
| §3.13 marginal sweep | `marginal_sweep!`, `dpm_marginal!` | `src/dpm_marginal.jl:622`, `:741` | `test_burnin_hold.jl` "held during sweeps" | none |
| §3.13 gaussian sweep | `update_gaussian_params!` | `src/sampler_functions.jl:467` | `test_samplers.jl` | none |
| §3.14 blocked | `update_blocked_labels!`, `compute_v`, `update_blocked_alpha!` | `src/sampler_functions.jl:571`, `:537`, `:638` | `test_phase1_followups.jl` | none |
| §3.14 dpm, fmn | `sample_label!`, `sample_fmn_label!` | `src/sampler_functions.jl:134`, `:516` | `test_samplers.jl` (smoke) | none |
| §4.1 TT, TUT | `te_point` | `src/effects.jl:50` | `test_effects.jl` "closed-form TT and TUT" | §4.1 |
| §4.1 weights, $G_0$ draws | `draw_weights`, `draw_mixture` | `src/effects.jl:76`, `:97` | `test_effects.jl` "Dirichlet weights" | none |
| §4.1 PATE, PATT, PATU | `effects`, `effects_targets` | `src/effects.jl:180`, `:191` | `test_effects.jl` | §4.1 effects |
| §4.1 population target | `effects_targets` | `src/effects.jl:191` | `test_effects.jl` "moments with the parameters held fixed" | none |
| §4.2 predictive gains | `rand_marginal`, `dpm_ate` | `src/dpm_marginal.jl:776`, `src/dpm_ppd.jl:244` | `test_samplers.jl` "PPD and ATE" | none |
| §4.4 separated share | `separated_share` | `src/sampler_functions.jl:331` | `test_hierarchical.jl` "separated-units share" | none |
| §4.4 R-hat, ESS | `rhat`, `ess_bulk`, `ess_mean` | `src/diagnostics.jl:62`, `:103`, `:111` | `test_diagnostics.jl` | none |
| §4.4 partition | `partition_summary` | `src/effects.jl:321` | `test_effects.jl` "partition summaries" | none |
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
- Haario, H., Saksman, E. & Tamminen, J. (2001). An adaptive Metropolis algorithm. *Bernoulli* 7(2), 223–242. doi:10.2307/3318737
- Heckman, J. J. (1979). Sample selection bias as a specification error. *Econometrica* 47(1), 153–161. doi:10.2307/1912352 [verify: last page 161 or 162; RePEc lists 153–161, the Econometric Society 153–162]
- Ishwaran, H. & James, L. F. (2001). Gibbs sampling methods for stick-breaking priors. *Journal of the American Statistical Association* 96(453), 161–173. doi:10.1198/016214501750332758
- Makarov, G. D. (1982). Estimates for the distribution function of a sum of two random variables when the marginal distributions are fixed. *Theory of Probability and Its Applications* 26(4), 803–806. doi:10.1137/1126086 (Russian original 1981)
- Neal, R. M. (2000). Markov chain sampling methods for Dirichlet process mixture models. *Journal of Computational and Graphical Statistics* 9(2), 249–265. doi:10.1080/10618600.2000.10474879
- Neal, R. M. (2003). Slice sampling. *Annals of Statistics* 31(3), 705–767. doi:10.1214/aos/1056562461
- Nobile, A. (2000). Comment: Bayesian multinomial probit models with a normalization constraint. *Journal of Econometrics* 99(2), 335–345. doi:10.1016/S0304-4076(00)00035-X
- Poirier, D. J. & Tobias, J. L. (2003). On the predictive distributions of outcome gains in the presence of an unidentified parameter. *Journal of Business & Economic Statistics* 21(2), 258–268. doi:10.1198/073500103288618945
- Robbins, H. & Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics* 22(3), 400–407. doi:10.1214/aoms/1177729586
- Roberts, G. O. & Rosenthal, J. S. (2009). Examples of adaptive MCMC. *Journal of Computational and Graphical Statistics* 18(2), 349–367. doi:10.1198/jcgs.2009.06134
- Rubin, D. B. (1981). The Bayesian bootstrap. *Annals of Statistics* 9(1), 130–134. doi:10.1214/aos/1176345338
- van Dyk, D. A. & Park, T. (2008). Partially collapsed Gibbs samplers. *Journal of the American Statistical Association* 103(482), 790–796. doi:10.1198/016214508000000409
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved $\widehat R$ for assessing convergence of MCMC (with discussion). *Bayesian Analysis* 16(2), 667–718. doi:10.1214/20-BA1221
- Williamson, R. C. & Downs, T. (1990). Probabilistic arithmetic. I. Numerical methods for calculating convolutions and dependency bounds. *International Journal of Approximate Reasoning* 4(2), 89–158. doi:10.1016/0888-613X(90)90022-T

All entries were checked against Crossref (api.crossref.org) by DOI or by bibliographic query in December 2026. Fan & Park appeared online in 2009; the volume is 2010.
