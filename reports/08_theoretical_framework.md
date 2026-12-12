# Mathematical and Theoretical Framework

Status labels: **[Proved]** elementary proof given; **[Empirical]** supported only by experiment; **[Conjecture]**.
None of the proofs is deep. Their purpose is to state exactly which conclusions are and are not licensed by a CO2 record,
so that the experiments test something well defined.

## 0. Model and units

Single well-mixed zone of volume V (m³), outdoor-air flow Q(t) (m³ h⁻¹), CO2 emission G(t) (m³ h⁻¹), outdoor
concentration C_e (ppm), indoor concentration C(t) (ppm):

    dC/dt = s(t) − λ(t) [C(t) − C_e],     s(t) = 10⁶ G(t)/V  (ppm h⁻¹),   λ(t) = Q(t)/V  (h⁻¹),   s, λ ≥ 0.

Write x(t) = C(t) − C_e. Assumptions that are *not* innocuous: perfect mixing (one concentration represents the room),
a single outdoor source of dilution air at known C_e (no air from corridors or neighbouring rooms), no sorption, and a sensor
that reports C without bias. The observed record is y_k = C(kΔ) + ε_k, Δ = 5 min.

## 1. What the record leaves undetermined

**Proposition 1 (ventilation–generation orbit). [Proved]**
Let x be absolutely continuous and positive on [0, T]. The set of pairs (s, λ) with s, λ ≥ 0 a.e. that generate x is

    O(x) = { (ẋ + λx, λ) :  λ(t) ≥ λ_min(t) := max(0, −ẋ(t)/x(t)) }.

*Proof.* Any pair generating x satisfies s = ẋ + λx; s ≥ 0 iff λ ≥ −ẋ/x. Conversely each such pair satisfies the equation. ∎

Consequences. (i) λ is bounded below by the instantaneous logarithmic decay rate and unbounded above. (ii) s is bounded below
by max(0, ẋ) and unbounded above. (iii) Any rise in C can be attributed to more emission or to less ventilation, and the
record cannot arbitrate. This is the formal content of the well-known practical rule that the CO2 method needs the occupancy.

**Proposition 2 (baseline gauge). [Proved]**
If C_e is unknown, then for every δ with C_e − δ ≥ 0 the triple (C_e − δ, s + λδ, λ) generates the same C as (C_e, s, λ).
*Proof.* s + λδ − λ(C − C_e + δ) = s − λ(C − C_e). ∎

So an error δ in the assumed outdoor level is indistinguishable from an extra source λδ, which is largest exactly when the
room is well ventilated. With λ = 6 h⁻¹ and δ = 30 ppm the phantom source is 180 ppm h⁻¹, about 10 % of an occupied
classroom (≈1,800 ppm h⁻¹ for 17 pupils and a teacher in 130 m³).

**Proposition 3 (forecast risk is constant on the orbit). [Proved]**
Let P be the joint law of the observed record (y_k). For any forecaster f and loss ℓ, the risk
R(f) = E_P ℓ(y_{k+h}, f(y_k, y_{k−1}, …)) is a functional of P alone. Two data-generating mechanisms whose (s, λ, C_e)
processes lie on the same orbit pathwise induce the same P, hence the same risk for every f and the same Bayes forecaster.
*Proof.* Immediate: both mechanisms produce the same observed paths. ∎

Corollary. No forecasting score, on any split, for any model class, can discriminate between two physical explanations on
the same orbit. Forecast accuracy is therefore not evidence about ventilation or occupancy. Evidence must come from what
breaks the orbit: side information or structural assumptions.

## 2. What breaks the orbit

**Proposition 4 (identified quantities under side information). [Proved]**
(a) *Functionals of the excess.* Any functional of x, e.g. the exposure integral ∫x dt or the rebreathed-air proxy
x/C_exhaled, is identified up to the baseline gauge and requires neither s nor λ.
(b) *Known emission-free interval.* If s = 0 on an interval I, then λ(t) = −ẋ/x on I.
(c) *Known emission.* If s(t) is known, λ(t) = (s − ẋ)/x pointwise.
(d) *Piecewise-constant parameters.* If (s, λ) are constant on an interval of length τ and x(0) ≠ s/λ, then
x(t) = s/λ + (x(0) − s/λ)e^{−λt} and both λ and s are identified from x on that interval for any τ > 0.
*Proof.* (a) by definition; (b), (c) by rearrangement; (d) the exponent identifies λ, the asymptote s/λ. ∎

(b)–(d) are the classical decay, steady-state and build-up methods. The point of listing them is that each buys
identification with an assumption *about human behaviour* (the room is empty; the head count is known; nobody touched a
window during the interval). Those assumptions are not checkable from the record.

**Remark (behavioural confounding).** In an operated room, s and λ are driven by the same people at the same moments
(occupants leave and close or open windows). The intervals where (b) holds are then a *selected* sample of λ, and (d) fails
exactly at the transitions that excite the dynamics. If λ changes by a factor κ at the moment the occupants leave, the
product "decay rate × preceding steady excess" returns κ·s instead of s (simulation: `08_sim_estimator.py`, ratio 0.50 and
1.94–2.00 for κ = 0.5 and 2).

## 3. How much information a transient carries

**Proposition 5 (information about λ vanishes as ventilation improves). [Proved under the model]**
Observe y_k = A e^{−λ t_k} + ε_k, t_k = kΔ, k = 0..n, ε_k i.i.d. N(0, σ²), A known. The Fisher information is

    I(λ) = (A²/σ²) Σ_k t_k² e^{−2λ t_k}.

For λΔ ≪ 1 and nΔ ≫ 1/λ, I(λ) ≈ A²/(4σ²λ³Δ); for λΔ ≫ 1, I(λ) ≈ (A²Δ²/σ²) e^{−2λΔ}.
If the transient starts from the occupied steady state, A = s/λ, so the Cramér–Rao bound on the relative error is

    sd(λ̂)/λ ≥ 2σ λ^{3/2} Δ^{1/2} / s      (λΔ ≪ 1),

growing as λ^{3/2}, and exponentially once λ ≳ 1/Δ.
*Proof.* ∂y/∂λ = −A t e^{−λt}; sum, and approximate the sum by ∫t²e^{−2λt}dt/Δ = 1/(4λ³Δ). ∎

With s = 1,800 ppm h⁻¹, σ = 10 ppm, Δ = 5 min: 0.9 % at λ = 2 h⁻¹, 4.7 % at 6 h⁻¹, 13 % at 12 h⁻¹. These are small. **In the
ideal model, sampling noise is not what limits knowledge of ventilation in these data.** The simulation of a single event agrees in the median (ratio
1.00–1.02 for λ ≤ 6 h⁻¹ at 10 ppm noise; 10–90 % range 0.95–1.08 at 3 h⁻¹ and 0.82–1.26 at 6 h⁻¹) and shows the estimator breaking down only at λ = 12 h⁻¹ = 1/Δ.
The limit observed in the real data (Section 5) is 2–4 times larger than any of this, which locates it in the model
assumptions, not in the noise.

## 4. Why a model trained on noise can forecast a classroom

**Proposition 6 (linear forecasters see only the autocovariance). [Proved]**
Let ŵ minimise the empirical squared error (with or without a ridge penalty) of a linear forecaster on lagged values of a
series. ŵ depends on the series only through its sample second moments. A phase-randomised surrogate has the same
periodogram and therefore the same circular sample autocovariance as the original series. Hence the forecaster fitted to the
surrogate differs from the one fitted to the original only through end effects and the handling of missing windows.
*Proof.* Normal equations (X'X + αI)w = X'y involve only lagged products; the circular autocovariance is the inverse
Fourier transform of the periodogram, which phase randomisation leaves unchanged. ∎

Proposition 6 says nothing about nonlinear learners. Whether a nonlinear model extracts something from real classrooms
that a spectrum-matched Gaussian process does not contain, and that still holds in another building, is an empirical question:

**Claim E1 [Empirical].** In these data, at horizons of 5–120 min and across schools, it does not (hypotheses C1–C2).

Phase randomisation destroys every signature of the mass balance that is not second-order: the asymmetry between fast
build-up and slow decay (time-irreversibility), positivity of the excess, the alignment with the timetable, and the
dependence of the decay rate on the state. E1 therefore says that none of these is being used.

## 5. Consistency test of the physical model itself

Under the model, for an emission-free transient that follows an occupied steady state with unchanged λ,

    g_imp := (λ_decay · x_ss + ẋ_pre) · V / (N + 1)

equals the per-person emission g, a physiological quantity known to within a factor of about 1.5 for primary-school
children at light activity (order 0.003–0.005 L s⁻¹; exact reference values to be taken from Persily & de Jonge 2017).
The test uses two estimators that rely on different parts of the record. Its outcome is reported in
`10_experimental_results.md`; in simulation the test returns 1.00 when the model holds and a deficit under imperfect
mixing or a ventilation drop at exit.

## 6. Conjecture

**Conjecture 1.** For operated, naturally ventilated rooms, the practical identifiability of λ during occupancy from CO2
alone is limited by behavioural confounding and mixing, not by sensor noise or sampling rate; consequently higher sampling
rates or more accurate sensors will not, by themselves, make occupied-period ventilation recoverable.
Testing it requires data with independently measured airflow or window state and head counts. This dataset has neither.

## 7. Where the propositions stop holding

* Proposition 1 requires x > 0; when x ≈ 0 (well-flushed room) nothing at all is constrained.
* Propositions 1–4 assume one zone. With inter-room exchange, C_e is not the outdoor value and the orbit is larger.
* Proposition 5 assumes white noise and a known asymptote; correlated disturbances or an unknown baseline make the bound loose
  (optimistic).
* Proposition 6 is exact only for circular statistics and complete windows.
