# CausalMixtures.jl: Model and Posterior Computation

*Draft v0.2, November 2026 (R2 formula corrected). This is the reference for the model, priors and samplers in CausalMixtures.jl, written so it can be reused for documentation or a paper. Sections 1–3 follow the implementation plan. Items marked **[planned]** are not implemented yet, and items marked **[verify]** are claims to check before this document is final. The document will be finalized once Phase 4 (Design A, with steps R2, R3 and the hierarchical prior) passes its Geweke tests.*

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
| $\Sigma=[\sigma_{ab}]_{a,b=1}^3$ | error covariance of $(v,u_1,u_0)$, with $\sigma_{11}=1$ |
| $\sigma_{23}$ | $\mathrm{Cov}(u_1,u_0)$, called $\sigma_{10}$ in the econometrics literature |
| $c_i$ | cluster label of unit $i$ |
| $S_j=\{i:c_i=j\}$, $n_j=\lvert S_j\rvert$ | members of cluster $j$ and their number |
| $k$ | number of occupied clusters |
| $G_0$ | base measure of the Dirichlet process |
| $\alpha$ | concentration parameter |
| $N_p(\cdot\mid\mu,S)$ | $p$-variate normal density |
| $\Phi,\phi$ | standard normal cdf and pdf |
| $\lambda(t)=\phi(t)/\Phi(t)$ | inverse Mills ratio |

---

## 1. Model

### 1.1 Selection and potential outcomes

For unit $i$:

$$d_i^*=\mathbf w_i'\gamma+v_i,\qquad y_{1i}=\mathbf x_i'\beta_1+u_{1i},\qquad y_{0i}=\mathbf x_i'\beta_0+u_{0i},$$

$$d_i=\mathbf 1(d_i^*>0),\qquad y_i=d_iy_{1i}+(1-d_i)y_{0i}.$$

Stacking gives $\mathbf z_i=H_i\beta+\varepsilon_i$ with

$$H_i=\begin{pmatrix}\mathbf w_i'&0&0\\0&\mathbf x_i'&0\\0&0&\mathbf x_i'\end{pmatrix},\qquad \beta=(\gamma',\beta_1',\beta_0')',\qquad \varepsilon_i=(v_i,u_{1i},u_{0i})'\sim N_3(\mathbf 0,\Sigma),\quad\sigma_{11}=1.$$

Only $d_i$ and $y_i$ are observed. Both $d_i^*$ and the missing potential outcome $y_{\text{miss},i}=d_iy_{0i}+(1-d_i)y_{1i}$ are latent.

### 1.2 Dirichlet process mixture

The parameters may vary across units:

$$\theta_i=(\beta_i,\Sigma_i)\mid G\sim G,\qquad G\sim\mathrm{DP}(\alpha,G_0).$$

Equivalently, units carry labels $c_i$ with a Chinese-restaurant-process prior, and cluster $j$ has parameters $\theta_j\sim G_0$ drawn independently.

**Two slope structures.** Split each unit's design into a *cluster* part and a *global* part:

$$\mathbf z_i=H^c_i\,\beta^c_{c_i}+H^g_i\,b+\varepsilon_i,\qquad \varepsilon_i\sim N_3(\mathbf 0,\Sigma_{c_i}).$$

- **`slopes = :common`** (the default): $H^c_i=I_3$, so $\beta^c_j=\mathbf a_j=(a_{d,j},a_{1,j},a_{0,j})'$ holds the cluster intercepts. $H^g_i=\mathrm{blockdiag}(\tilde{\mathbf w}_i',\tilde{\mathbf x}_i',\tilde{\mathbf x}_i')$ carries slopes shared by all clusters.
- **`slopes = :cluster`**: $H^c_i=H_i$, every coefficient is cluster-specific, and the global part is empty.

**What the mixture adds.** The weights do not depend on covariates, so $E[y_k\mid\mathbf x]$ is still linear in $\mathbf x$ within each slope structure. The flexibility is in:
- the joint error distribution, which can be skewed, heavy-tailed or multimodal;
- intercept heterogeneity, plus slope heterogeneity under `:cluster`;
- heterogeneity in selection on unobservables, through cluster-specific $\Sigma_j$.

### 1.3 Identification

1. **Scale.** The latent index has no scale, so $\sigma_{11}=1$ within each cluster.
2. **Exclusion restriction.** Identification of the outcome equations under selection on unobservables needs $\mathbf w$ to contain at least one variable excluded from $\mathbf x$. Without one, identification rests on functional form. That is weak here, because the error distribution is the flexible part of the model.
3. **The cross-regime covariance $\sigma_{23}$.** A unit's observed-data likelihood involves only $(\sigma_{12},\sigma_{22})$ if treated and $(\sigma_{13},\sigma_{33})$ if not. So $\sigma_{23}$ never enters the likelihood. The data inform it only indirectly, through the constraint $\Sigma\succ0$ (Poirier & Tobias 2003). Quantities that depend on the joint law of $(y_1,y_0)$ are therefore prior-sensitive (§4.3).
4. **Treatment-separated clusters.** A cluster whose members are almost all treated, or almost all controls, carries almost no information about its missing arm. Those parameters are then determined by the prior. The hierarchical intercept prior (§2.2) makes such clusters borrow strength from the others, and every fit reports the share of units in clusters that are under 5% or over 95% treated.
5. **Label switching.** Cluster labels are exchangeable. Only label-invariant functionals, such as treatment effects, partition summaries and $\alpha$, are interpretable.

---

## 2. Priors

### 2.1 Scale

The outcome and every non-binary covariate are standardized: centered, then divided by their standard deviation. Binary columns and intercepts are left unchanged. All priors below are on this standardized scale. Treatment effects are reported on the original scale by multiplying by $\mathrm{sd}(y)$.

### 2.2 Base measure and hyperpriors (prior C3)

**Cluster intercepts (hierarchical) [planned, Phase 4d].**

$$\mathbf a_j\mid\mathbf m,T\sim N_3(\mathbf m,T),\qquad T=\mathrm{diag}(\tau_d^2,\tau_1^2,\tau_0^2),$$

$$\mathbf m\sim N_3(\mathbf 0,V_m),\qquad V_m=\mathrm{diag}(0.5^2,1,1),\qquad \tau_l^2\sim IG(3,\,2s_l^2),\quad (s_d^2,s_1^2,s_0^2)=(0.5^2,1,1).$$

The prior mean of $\tau_l^2$ is $s_l^2$. Until Phase 4d, the intercepts have the fixed prior $\mathbf a_j\sim N_3(\mathbf 0,V_m)$.

**Slopes.**
- Under `:common`: $b=(\tilde\gamma',\tilde\beta_1',\tilde\beta_0')'\sim N(\mathbf 0,V_g)$, with $V_g=\mathrm{diag}(0.5^2I,\ I,\ I)$. That is, probit slopes $N(0,0.5^2)$ and outcome slopes $N(0,1)$.
- Under `:cluster`: per-cluster slopes $N(0,0.5^2)$, independent.

**Covariance.** $\Sigma_j$ has an inverse-Wishart $IW(\rho,\rho R)$ prior restricted to $\sigma_{11}=1$, with $\rho=10$ and $R=\mathrm{diag}(0.1,\,0.153,\,0.153)$. Its density on $\{\Sigma\succ0:\sigma_{11}=1\}$ is

$$p(\Sigma)\propto|\Sigma|^{-(\rho+4)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\rho R\,\Sigma^{-1})\big).$$

**Concentration.** $\alpha\sim\mathrm{Gamma}(2,2)$ (shape, rate).

**Rationale (Phase 2; full tables in `docs/priors.md`).**
- The old defaults ($V_0=100I$, $\rho=6$, $R=\mathrm{diag}(1/6,2,2)$, $\alpha=1$) put 92% of prior propensity mass outside $(0.05,0.95)$ and implied $\mathrm{sd}(y)\approx12$ on data with $\mathrm{sd}(y)=1$.
- They also charged about 10 nats to open a new cluster, and in posterior checks they sent every unit into a treatment-separated cluster.
- C3 puts 6% of propensity mass outside $(0.05,0.95)$, implies $\mathrm{sd}(y)\approx1.1$, charges 3.4 nats for a new cluster, and gives stable ATE posteriors.

### 2.3 The restricted inverse-Wishart and its sampler

**Sampler (Nobile 2000).**
1. Reorder the coordinates so the constrained entry is last.
2. Let $L$ be the lower Cholesky factor of $S^{-1}$. Bartlett's decomposition writes $W=\Sigma^{-1}=LAA'L'$ with $A$ lower triangular, $A_{11}^2\sim\chi^2_\nu$, $A_{22}^2\sim\chi^2_{\nu-1}$ and off-diagonal entries $N(0,1)$.
3. Because $L$ and $A$ are triangular, the constrained diagonal entry of $\Sigma=W^{-1}$ equals $1/(L_{33}A_{33})^2$. It depends only on $A_{33}$, which is independent of the other entries of $A$.
4. Conditioning on $\sigma=1$ therefore means fixing $A_{33}=1/L_{33}$ and drawing the rest as usual.

The map $A_{33}\mapsto\sigma$ is one-to-one, so the conditioning is well defined, with no Borel-paradox ambiguity. The draw is exactly from $IW(\nu,S)$ conditioned on the restriction. A brute-force Monte Carlo check against unrestricted $IW$ draws with $|\sigma_{11}-1|<0.02$ matches the moments. The posterior given residuals $\mathbf e_i$ is the same restricted family with $(\nu,S)=(\rho+n_j,\ \rho R+\sum_{i\in S_j}\mathbf e_i\mathbf e_i')$.

**Structure.** Partition $\Sigma$ as $(v\mid u)$ with $\boldsymbol\delta=(\sigma_{12},\sigma_{13})'$ and $\Omega=\mathrm{Cov}(u\mid v)=\Sigma_{uu}-\boldsymbol\delta\boldsymbol\delta'$ (using $\sigma_{11}=1$). The restricted inverse-Wishart is then a normal–inverse-Wishart: $\Omega$ is inverse-Wishart, and $\boldsymbol\delta\mid\Omega$ is normal. **[verify]** Pin down the degrees-of-freedom convention of the partition result before finalizing. This means the obstacle to integrating out $\Sigma$ in closed form is the independent prior on $\beta$, not the $\sigma_{11}$ restriction.

---

## 3. Posterior computation (Design A)

Design A is a partially collapsed Gibbs sampler. It integrates out $G$ (Pólya-urn representation), integrates the cluster coefficients $\beta^c$ out of the label update, and handles new clusters with Neal's (2000) Algorithm 8, using $m$ auxiliary covariance draws (default $m=2$).

### 3.1 Cluster sufficient statistics

Let $\tilde{\mathbf z}_i=\mathbf z_i-H^g_ib$. Given $\Sigma_j$, the cluster coefficients have a conjugate normal posterior. Write $(\mu_c,V_c)$ for the prior mean and covariance of $\beta^c$; with the hierarchical prior these are $(\mathbf m,T)$ for the intercept block. Then

$$Q_j=V_c^{-1}+\sum_{i\in S_j}H^{c\prime}_i\Sigma_j^{-1}H^c_i,\qquad \mathbf r_j=V_c^{-1}\mu_c+\sum_{i\in S_j}H^{c\prime}_i\Sigma_j^{-1}\tilde{\mathbf z}_i,\qquad \beta^c_j\mid\cdot\sim N(Q_j^{-1}\mathbf r_j,\ Q_j^{-1}).$$

**Block identity (`:cluster`).** Let $\mathbf h_{1i}=\mathbf w_i$ and $\mathbf h_{2i}=\mathbf h_{3i}=\mathbf x_i$. Then

$$\sum_{i\in S_j}H_i'\Sigma^{-1}H_i=\Big[(\Sigma^{-1})_{ab}\textstyle\sum_{i\in S_j}\mathbf h_{ai}\mathbf h_{bi}'\Big]_{a,b=1}^3,\qquad \sum_{i\in S_j}H_i'\Sigma^{-1}\tilde{\mathbf z}_i=\Big[\textstyle\sum_b(\Sigma^{-1})_{ab}\sum_{i\in S_j}\mathbf h_{ai}\tilde z_{bi}\Big]_{a=1}^3.$$

So each cluster needs only the covariate cross-products $\sum\mathbf w\mathbf w'$, $\sum\mathbf w\mathbf x'$, $\sum\mathbf x\mathbf x'$ and $\sum\mathbf h\tilde{\mathbf z}'$, none of which depend on $\Sigma$. Adding or removing a unit costs $O(K^2)$.

**`:common`.** Here $Q_j=V_c^{-1}+n_j\Sigma_j^{-1}$ and $\mathbf r_j=V_c^{-1}\mu_c+\Sigma_j^{-1}\sum_{i\in S_j}\tilde{\mathbf z}_i$, both 3-dimensional.

### 3.2 Collapsed predictive

Integrating $\beta^c$ against its cluster posterior, excluding unit $i$, gives

$$p(\tilde{\mathbf z}_i\mid\text{rest of }j,\Sigma_j)=N_3\big(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{ij},\ S_{ij}\big),\qquad \boldsymbol\mu_{ij}=H^c_iQ_{j,-i}^{-1}\mathbf r_{j,-i},\quad S_{ij}=\Sigma_j+H^c_iQ_{j,-i}^{-1}H^{c\prime}_i.$$

For an auxiliary cluster with $\Sigma^{\text{aux}}$ drawn from the prior, replace the cluster posterior by the prior: $\boldsymbol\mu=H^c_i\mu_c$ and $S=\Sigma^{\text{aux}}+H^c_iV_cH^{c\prime}_i$.

### 3.3 Label update

**Basic version (Phase 4a).** For each $i$:
1. Remove $i$ from its cluster. If the cluster is now empty, its $\Sigma$ becomes auxiliary slot 1, and the remaining slots are filled with prior draws.
2. Sample $c_i$ with

$$\Pr(c_i=j)\propto n_{-i,j}\,N_3(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{ij},S_{ij}),\qquad \Pr(c_i=\text{aux }l)\propto\frac{\alpha}{m}\,N_3(\tilde{\mathbf z}_i\mid\boldsymbol\mu_{il},S_{il}).$$

**Joint label–latent version (R2, Phase 4b) [in progress].** Draw $(c_i,d_i^*,y_{\text{miss},i})$ together, scoring each candidate cluster on the *observed* data only.
- Let $o=2$ if $d_i=1$ and $o=3$ otherwise, let $s_i=2d_i-1$, and let $\tilde y_i$ be the observed outcome minus its global part.
- Let $g_i=(H^g_ib)_d=\tilde{\mathbf w}_i'\tilde\gamma$ be the global part of the selection index, which is $0$ under `:cluster`. On the shifted scale $\tilde z_d=d^*-g_i$, treatment means $\tilde z_d>-g_i$.
- Marginalizing the trivariate predictive over the missing coordinate, and over $d_i^*$ subject to its sign, gives

$$p(d_i,\tilde y_i\mid j)=N\big(\tilde y_i\mid\mu_o,S_{oo}\big)\;\Phi\!\left(s_i\,\frac{\mu_d+g_i+S_{do}S_{oo}^{-1}(\tilde y_i-\mu_o)}{\sqrt{S_{dd}-S_{do}^2/S_{oo}}}\right).$$

  Here $\boldsymbol\mu$ and $S$ are $\boldsymbol\mu_{ij}$ and $S_{ij}$, with entries indexed by $d$ and $o$.
- Sample $c_i$ with the weights above. Then draw $\tilde z_{d,i}$ from its normal conditional given $\tilde y_i$, truncated at $-g_i$ (above it if $d_i=1$, below it otherwise). This is the same as drawing $d_i^*$ truncated at 0. Then draw $y_{\text{miss},i}$ from the predictive conditional given $(\tilde z_{d,i},\tilde y_i)$.
- *Correction history:* the first version of this formula omitted $g_i$. The Phase 4b Geweke test caught it under `:common` (|z| = 62 before the fix, 1.8 after).

This removes the dependence of the label move on the previously imputed $y_{\text{miss},i}$. That dependence makes labels sticky, because the imputed value carries the old cluster's $\sigma_{23}$. Some dependence on $\sigma_{23}$ remains through $Q_{j,-i}$, which is built from the other members' imputed data.

**Validity.** Algorithm 8 leaves the conditional law of $c_i$ invariant, given everything except $\beta^c$ (Neal 2000). It requires only that the cluster parameters be i.i.d. from $G_0$, and $G_0=G_{0,\beta}\times G_{0,\Sigma}$ factorizes, so $\beta^c$ can be integrated analytically while $\Sigma$ is auxiliary. The R2 step is a block Gibbs update of $(c_i,d_i^*,y_{\text{miss},i})$ under the same marginalization. Because $\beta^c$ is redrawn from its full conditional (§3.4) before anything conditions on it again, the sweep is a valid partially collapsed Gibbs sampler (van Dyk & Park 2008).

### 3.4 Cluster coefficients, shared slopes and covariances

- **Cluster coefficients.** $\beta^c_j\sim N(Q_j^{-1}\mathbf r_j,Q_j^{-1})$ for each occupied cluster.
- **Shared slopes (`:common`).** $b\sim N(P^{-1}\mathbf s,P^{-1})$ with

  $$P=V_g^{-1}+\sum_iH^{g\prime}_i\Sigma_{c_i}^{-1}H^g_i,\qquad \mathbf s=V_g^{-1}\mu_g+\sum_iH^{g\prime}_i\Sigma_{c_i}^{-1}\big(\mathbf z_i-H^c_i\beta^c_{c_i}\big).$$

  Both are accumulated per cluster with the block identity.
- **Covariances.** $\Sigma_j\sim IW\big(\rho+n_j,\ \rho R+\sum_{i\in S_j}\mathbf e_i\mathbf e_i'\big)$, restricted to $\sigma_{11}=1$, where $\mathbf e_i=\mathbf z_i-H^c_i\beta^c_j-H^g_ib$.

### 3.5 Collapsed $\sigma_{23}$ step (R3) [planned, Phase 4c]

With $y_{\text{miss}}$ integrated out, the likelihood of a cluster's $(d^*,y_{\text{obs}})$ does not involve $\sigma_{23,j}$. So

$$p(\sigma_{23,j}\mid d^*,y_{\text{obs}},\beta,\sigma_{12},\sigma_{13},\sigma_{22},\sigma_{33})\propto|\Sigma_j|^{-(\rho+4)/2}\exp\!\big(-\tfrac12\mathrm{tr}(\rho R\,\Sigma_j^{-1})\big),$$

on the interval where $\Sigma_j\succ0$:

$$\big|\sigma_{23}-\sigma_{12}\sigma_{13}\big|<\sqrt{(\sigma_{22}-\sigma_{12}^2)(\sigma_{33}-\sigma_{13}^2)}.$$

Sample $\sigma_{23,j}$ by slice sampling on this interval, then redraw $y_{\text{miss}}$ for the cluster's members from §3.6. This marginalize-then-redraw step is a valid partially collapsed update. It breaks the slow $y_{\text{miss}}\leftrightarrow\sigma_{23}$ coupling, which is the leading suspect for the low ATE effective sample sizes (about 150–200 per 16,000 draws) seen in Phase 4a, even for the single-Gaussian model.

### 3.6 Latent data given parameters

Write $m_d=\mathbf w_i'\gamma$, $m_1=\mathbf x_i'\beta_1$ and $m_0=\mathbf x_i'\beta_0$, using the cluster's coefficients plus the global part. The missing outcome comes first.

For a treated unit ($d_i=1$, so $y_{0i}$ is missing):

$$y_{0i}\mid d_i^*,y_{1i}\sim N\big(m_0+c_{0d}(d_i^*-m_d)+c_{0y}(y_{1i}-m_1),\ \omega_0\big),$$

$$c_{0d}=\frac{\sigma_{22}\sigma_{13}-\sigma_{23}\sigma_{12}}{\sigma_{22}-\sigma_{12}^2},\quad c_{0y}=\frac{\sigma_{23}-\sigma_{13}\sigma_{12}}{\sigma_{22}-\sigma_{12}^2},\quad \omega_0=\sigma_{33}-\frac{\sigma_{13}^2\sigma_{22}-2\sigma_{12}\sigma_{13}\sigma_{23}+\sigma_{23}^2}{\sigma_{22}-\sigma_{12}^2}.$$

Controls are symmetric: swap the indices $2\leftrightarrow3$ and the arms $1\leftrightarrow0$.

The selection index then has

$$d_i^*\mid y_{1i},y_{0i}\sim N\big(m_d+s_1(y_{1i}-m_1)+s_0(y_{0i}-m_0),\ \omega_d\big),$$

truncated to $(0,\infty)$ if $d_i=1$ and to $(-\infty,0]$ otherwise, where

$$s_1=\frac{\sigma_{33}\sigma_{12}-\sigma_{23}\sigma_{13}}{D},\quad s_0=\frac{\sigma_{22}\sigma_{13}-\sigma_{23}\sigma_{12}}{D},\quad \omega_d=1-\frac{\sigma_{12}^2\sigma_{33}-2\sigma_{12}\sigma_{13}\sigma_{23}+\sigma_{13}^2\sigma_{22}}{D},\quad D=\sigma_{22}\sigma_{33}-\sigma_{23}^2.$$

### 3.7 Concentration parameter

Escobar & West (1995): draw $\eta\mid\alpha,k\sim\mathrm{Beta}(\alpha+1,n)$. Then $\alpha\mid\eta,k$ is the mixture

$$\pi_\eta\,\mathrm{Gamma}(a+k,\ b-\log\eta)+(1-\pi_\eta)\,\mathrm{Gamma}(a+k-1,\ b-\log\eta),\qquad \frac{\pi_\eta}{1-\pi_\eta}=\frac{a+k-1}{n(b-\log\eta)},$$

where $(a,b)=(2,2)$ and the mixture component is chosen at random.

### 3.8 Intercept hyperparameters [planned, Phase 4d]

Given the $k$ occupied clusters' intercepts:

$$\mathbf m\sim N\big(P_m^{-1}T^{-1}\textstyle\sum_j\mathbf a_j,\ P_m^{-1}\big),\quad P_m=V_m^{-1}+kT^{-1};\qquad \tau_l^2\sim IG\big(3+\tfrac k2,\ 2s_l^2+\tfrac12\textstyle\sum_j(a_{l,j}-m_l)^2\big).$$

### 3.9 One sweep

| Step | Update | Section |
|---|---|---|
| 1 | Labels (R2: jointly with $d^*$ and $y_{\text{miss}}$), with $\beta^c$ integrated out | 3.3 |
| 2 | $\beta^c_j$ for each occupied cluster | 3.4 |
| 3 | Shared slopes $b$ (`:common`) | 3.4 |
| 4 | $\Sigma_j$ | 3.4 |
| 5 | $\sigma_{23,j}$ with $y_{\text{miss}}$ integrated out, then a redraw of $y_{\text{miss}}$ (R3) | 3.5 |
| 6 | Latent refresh of $y_{\text{miss}}$ and $d^*$ | 3.6 |
| 7 | $\alpha$ | 3.7 |
| 8 | $\mathbf m$ and $\tau^2$ | 3.8 |

Cost per sweep is $O\big(n(k+m)K_c^2\big)$ for the labels, where $K_c=\dim\beta^c$ ($3$ under `:common`), plus $O(nK^2)$ for the remaining steps.

### 3.10 Other samplers in the package

- **`blocked`:** truncated stick-breaking (Ishwaran & James 2001) with $J=20$, with $v_j\sim\mathrm{Beta}(1+n_j,\ \alpha+\sum_{l>j}n_l)$, $v_J=1$, and $\alpha\mid v\sim\mathrm{Gamma}\big(a+J-1,\ b-\sum_{j<J}\log(1-v_j)\big)$. Phase 4a found that its chains do not agree on $k$ (R-hat about 1.3), so it is a cross-check for treatment effects only.
- **`gaussian`:** the $k=1$ benchmark (Chib & Hamilton style).
- **`fmn`:** a finite mixture with $\mathrm{Dir}(\alpha/J)$ weights integrated out.
- **`dpm`:** the original Pólya-urn sampler. Its new-cluster weight is biased, and it is superseded by Design A.

---

## 4. Estimands [draft; Phase 5]

### 4.1 Per-draw treatment effects

At MCMC draw $t$, draw weights $(\pi_1,\dots,\pi_k,\pi_0)\sim\mathrm{Dir}(n_1,\dots,n_k,\alpha)$, where $\pi_0$ covers a fresh $G_0$ draw. Then:

$$\mathrm{ATE}^{(t)}=\frac1n\sum_{i=1}^n\sum_j\pi_j\,\mathbf x_i'(\beta_{1j}-\beta_{0j}),$$

$$\mathrm{TT}(\mathbf x,\mathbf w)=\frac{\sum_j\pi_j\Phi(\mathbf w'\gamma_j)\big[\mathbf x'(\beta_{1j}-\beta_{0j})+(\sigma_{12,j}-\sigma_{13,j})\lambda(\mathbf w'\gamma_j)\big]}{\sum_j\pi_j\Phi(\mathbf w'\gamma_j)},$$

$$\mathrm{TUT}(\mathbf x,\mathbf w)=\frac{\sum_j\pi_j\big(1-\Phi(\mathbf w'\gamma_j)\big)\Big[\mathbf x'(\beta_{1j}-\beta_{0j})-(\sigma_{12,j}-\sigma_{13,j})\frac{\phi(\mathbf w'\gamma_j)}{1-\Phi(\mathbf w'\gamma_j)}\Big]}{\sum_j\pi_j\big(1-\Phi(\mathbf w'\gamma_j)\big)}.$$

The ATT and ATU average TT and TUT over the treated and untreated units' own covariates. Credible intervals come from the per-draw values. Under `:common`, $\mathbf x'(\beta_{1j}-\beta_{0j})=(a_{1,j}-a_{0,j})+\tilde{\mathbf x}'(\tilde\beta_1-\tilde\beta_0)$.

### 4.2 Predictive distribution of individual gains

The predictive draw of $y_1-y_0$ for a new unit depends on $\sigma_{23}$ (§1.3). Its spread is *not* a credible interval for the ATE.

### 4.3 Share who benefit: sensitivity and bounds [planned]

- **Sensitivity.** Report $\Pr(y_1>y_0)$ under several priors for $\sigma_{23}$ (or $\rho_{10}$): $\rho_{10}=0$, uniform on the positive-definite interval, and its endpoints. With the R3 step, this only needs re-drawing $\sigma_{23}$ on the saved draws.
- **Bounds.** Report the Fréchet–Makarov bounds on the distribution of $\Delta=y_1-y_0$, which need only the identified marginals $F_1$ and $F_0$ **[verify]**:

$$\max\Big(\sup_y\{F_1(y)-F_0(y-\delta)\},0\Big)\le F_\Delta(\delta)\le1+\min\Big(\inf_y\{F_1(y)-F_0(y-\delta)\},0\Big).$$

---

## 5. Validation [draft; Phases 4 and 6]

- **Geweke (2004) test.** A successive-conditional simulator on $n\approx20$ alternates "simulate data given parameters" with one sampler sweep. It is compared with an independent forward simulator on label-invariant statistics: $\alpha$, $k$, unit 1's intercepts and $\Sigma$, the shared slopes, and mean intercept gaps. In Phase 4a, Design A passed in both slope modes (max $|z|$ 2.09 and 2.42 over 500k sweeps), and three planted bugs each produced $|z|$ of 10–38.
- **Agreement.** With $k=1$, Design A matches `gaussian`. Design A and `blocked` agree on the ATE.
- **Multi-chain diagnostics.** Rank-normalized split R-hat and bulk ESS on per-draw ATE, $k$ and $\alpha$, plus the frequency of stuck low-ATE chains.
- **Simulation study [planned].** `simulate_selection` has *diagnostic* scenarios (well-separated components) and *realistic* ones (`:gaussian`, `:mixture`, `:skewed`, `:roy`, `:weak_iv`). Truth is computed from simulated potential outcomes, and coverage is checked with 100+ replications.

---

## References

- Chib, S. (2007). Analysis of treatment response data without the joint distribution of potential outcomes. *Journal of Econometrics* 140, 401–412.
- Conley, T., Hansen, C., McCulloch, R. & Rossi, P. (2008). A semi-parametric Bayesian approach to the instrumental variable problem. *Journal of Econometrics* 144, 276–305.
- Escobar, M. & West, M. (1995). Bayesian density estimation and inference using mixtures. *JASA* 90, 577–588.
- Geweke, J. (2004). Getting it right: joint distribution tests of posterior simulators. *JASA* 99, 799–804.
- Imai, K. & van Dyk, D. (2005). A Bayesian analysis of the multinomial probit model using marginal data augmentation. *Journal of Econometrics* 124, 311–334.
- Ishwaran, H. & James, L. (2001). Gibbs sampling methods for stick-breaking priors. *JASA* 96, 161–173.
- Li, M., Poirier, D. & Tobias, J. (2004). Do dropouts suffer from dropping out? *Journal of Applied Econometrics* 19, 203–225.
- Neal, R. (2000). Markov chain sampling methods for Dirichlet process mixture models. *JCGS* 9, 249–265.
- Nobile, A. (2000). Comment: Bayesian multinomial probit models with a normalization constraint. *Journal of Econometrics* 99, 335–345.
- Poirier, D. & Tobias, J. (2003). On the predictive distributions of outcome gains in the presence of an unidentified parameter. *JBES* 21, 258–268.
- van Dyk, D. & Park, T. (2008). Partially collapsed Gibbs samplers. *JASA* 103, 790–796.

*[verify] Page numbers for Escobar & West, Geweke, Ishwaran & James and van Dyk & Park are from memory. The others were confirmed by search earlier in this project.*
