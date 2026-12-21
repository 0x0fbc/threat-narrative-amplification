# Mathematical checks for protocol 2

These are model-specific proof notes and implementation acceptance criteria. They do not establish empirical validity or priority over the literature. Progressive threshold closure and its monotonicity are applications of established cascade theory; the manuscript must attribute that background and compare the attached belief dynamics with the closest models.

## Definitions and standing assumptions

Fix a finite simple undirected graph, the seeds, agent priors and traits, message inputs, mechanism switches, and persistent thresholds. Each nonseed broadcasts at most once after exposure. A broadcast is delivered once to every neighbor, and later incoming broadcasts continue to update belief even for agents that already amplified. Nonseeds without any incoming broadcast retain their priors. All outcome denominators below exclude seeds.

Write

\[
z_i=d_iD,\qquad E=\beta_Ee+\beta_Qq,
\]

\[
x_i(D)=\operatorname{logit}(b_{i0})+
\frac{E}{1+h\kappa z_i}+
\beta_Ig_is_i(1+h\eta z_i)-h\chi z_i,
\]

where the skepticism coefficient \(\chi\) is zero except in its declared control. Then

\[
\ell_i=x_i+\beta_N f_i,\qquad
S_i=c_i(D)+wf_i,
\]

\[
c_i(D)=\alpha_0+\alpha_Bx_i(D)+a\alpha_Dz_i+\alpha_Ig_is_i,
\qquad w=\alpha_B\beta_N+\alpha_N.
\]

There is no threat-dependent multiplier on either relay term. Require \(b_{i0}\in(0,1)\), finite coefficients and scores, and positive denominators. With \(d_i,D\in[0,1]\) and \(h\in\{0,1\}\), \(\kappa>-1\) is sufficient for denominator positivity. Finite exact scores give logistic probabilities in \((0,1)\); machine saturation is a separate numerical check.

## Threshold closure and fair schedule invariance

Let \(A\) be a set of agents whose broadcasts have been delivered and let \(f_i(A)=|N(i)\cap A|/k_i\), with zero for an isolate. For \(w>0\) and \(0<u_i<1\), activation is equivalent to

\[
f_i(A)>\max\left\{0,\frac{\operatorname{logit}(u_i)-c_i(D)}{w}\right\}.
\]

The maximum with zero enforces exposure gating. A negative unconstrained threshold never creates spontaneous activation. For \(w=0\), first exposure triggers the fixed willingness condition \(c_i(D)>\operatorname{logit}(u_i)\). At \(u_i=0\) or \(1\), use extended logits \(-\infty\) and \(+\infty\); the former always passes a finite score after exposure and the latter never does.

For \(w\ge0\), define the exposure-gated map

\[
T(A)=A\cup\{i\notin S_0: f_i(A)>0,
\ u_i<\sigma(c_i(D)+wf_i(A))\}.
\]

It is inflationary and monotone. Iterating from the seeds \(S_0\) reaches its least fixed point \(A_*\) in a finite number of strict additions. Every activation in any admissible asynchronous schedule lies in \(A_*\), by induction and monotonicity. Conversely, at a quiescent terminal delivered-broadcast set \(J\), every agent enabled by its final incoming relay state must have been evaluated on the last newly delivered input and eventually broadcast. Thus \(T(J)=J\), so minimality gives \(A_*\subseteq J\). The reverse inclusion already holds. Therefore \(J=A_*\).

This requires fair delivery and reevaluation: no queued message may be abandoned, no enabled agent permanently starved, and execution must continue to quiescence. Simultaneous frontiers are one admissible schedule. The final exposure set is determined by \(A_*\); the final relay fractions are consequently the same. Final beliefs agree within each parameter specification because each exposed agent eventually receives its terminal relay update. Belief at first amplification and activation timing need not agree across schedules. Asynchronous event counts must not be interpreted as synchronous generations without a separate time definition.

Finite termination follows because each of the \(N\) agents broadcasts at most once. There can be at most \(N\) nonempty synchronous broadcast frontiers. Deliver the final frontier before computing final belief.

## Direct-only monotone reach

Set \(h=0\), hold all other inputs paired, and take \(D_H\ge D_L\). If \(a\alpha_D\ge0\), \(d_i\ge0\), and \(w\ge0\), then

\[
c_i(D_H)-c_i(D_L)=a\alpha_Dd_i(D_H-D_L)\ge0.
\]

The high-threat activation map dominates the low-threat map. Iteration from the same seeds gives \(A_L\subseteq A_H\), and the nonseed exposure sets satisfy \(\mathcal E_L\subseteq\mathcal E_H\). This is weak monotonicity: no strict reach gain is guaranteed. It is not a statement about final mean belief.

## Population belief decomposition

Under the preceding direct-only conditions and \(\beta_N\ge0\), previously exposed agents have \(f_i^H\ge f_i^L\), so \(b_i^H\ge b_i^L\). For \(n_0\) nonseeds,

\[
\Delta B=\frac{1}{n_0}\left[
\sum_{i\in\mathcal E_L}(b_i^H-b_i^L)
+\sum_{i\in\mathcal E_H\setminus\mathcal E_L}(b_i^H-b_{i0})
\right].
\]

The first sum is nonnegative. Only newly exposed agents can contribute negatively, and such a contribution is negative exactly when

\[
E+\beta_Ig_is_i+\beta_N f_i^H<0.
\]

Thus \(E+\beta_Ig_is_i\ge0\) is a sufficient individual nondecline condition. With common \(g\), \(s_i\in\{-1,+1\}\), and \(\beta_I\ge0\), \(E\ge\beta_Ig\) suffices throughout the population. More generally use \(E\ge|\beta_I|g\). The congruent-community corollary requires a sufficiently supportive cue; it must not be applied automatically in the negative-evidence sensitivity setting.

## Equal public cascades with different private beliefs

Keep all non-relay terms, \(\alpha_B\), and the paired inputs fixed. For a chosen \(w_0\), set

\[
\alpha_N'=w_0-\alpha_B\beta_N'
\]

within the allowed nonnegative coefficient range. Every sharing score \(c_i+w_0f_i\) is then identical at every common relay state. Under the same update schedule, induction over deliveries gives identical amplifier sets, delivered messages, exposure sets, relay fractions, activation times, and duration. This statement itself does not require \(w_0\ge0\) if a fixed finite schedule is specified, although the schedule-independence result above does.

For exposed agents at a common relay state,

\[
\operatorname{logit}(b_i')-\operatorname{logit}(b_i)
=(\beta_N'-\beta_N)f_i.
\]

Unexposed nonseeds retain their common priors. Belief, belief at first amplification, and the low-belief amplification outcome \(U\) therefore need not agree. These must not be included among the observables required to match.

For protocol defaults \(\alpha_B=1\), the allocations \((\beta_N,\alpha_N)=(2.5,1.5),(1,3),(0.5,3.5),(0,4)\) all give \(w_0=4\). Cascade traces alone cannot identify this allocation within the declared parameterization. Measuring belief can distinguish these particular specifications; it does not prove identification of all coefficients or all mechanism classes. Also, the threat contrast \(\Delta B\) need not be monotone in \(\beta_N\), because nonlinear logistic saturation affects differences.

## Local dissociation

At fixed exposure, define the score derivative with respect to \(z_i\):

\[
L_i=-\frac{h\kappa E}{(1+h\kappa z_i)^2}
+h\eta\beta_Ig_is_i-h\chi.
\]

Then

\[
\frac{\partial\ell_i}{\partial D}=d_iL_i,
\qquad
\frac{\partial S_i}{\partial D}=d_i(\alpha_BL_i+a\alpha_D).
\]

Because logistic is strictly increasing at finite exact scores, for \(d_i>0\), \(\alpha_B>0\), and \(a\alpha_D>0\), local belief decline with increased amplification propensity occurs iff

\[
-\frac{a\alpha_D}{\alpha_B}<L_i<0.
\]

Allow \(L_i=0\) for locally unchanged belief with increased propensity. With reweighting alone \(a=0\), the two local derivatives have the same sign if \(\alpha_B>0\). These derivatives hold exposure fixed and do not include the endogenous, discrete change in the terminal cascade.

## Numerical acceptance criteria

1. Compute the non-relay belief score once per condition, then form belief as \(x_i+\beta_Nf_i\), and sharing as \(c_i+wf_i\). Do not evaluate sharing as two separately rounded relay terms when testing exact fixed-\(w\) equivalence.
2. Prefer the exact-equivalent strict comparison \(S_i>\operatorname{logit}(u_i)\), with explicit boundary handling for \(u=0,1\). It avoids logistic underflow/rounding changing a public decision. An exact threshold fixture should use representable values such as \(S=0,u=0.5\); applying a floating logistic and then inverting it can introduce roundoff around other ties.
3. Compute logistic stably, reject nonfinite scores, and record any numerical belief saturation. Finite coefficients alone do not guarantee finite intermediate arithmetic at extreme inputs. The declared study ranges should show no saturation; do not silently clip model probabilities or beliefs to conceal it.
4. At a fixed matched allocation, require identical public arrays, relay counts, and histories rather than only similar aggregate rates. The selected default allocations give binary-exact \(w=4\). For arbitrary future coefficients, separately check the computed total \(w\), since subtracting and re-adding floating values need not recover it exactly.
5. Include a negative control: perturb \(w\), not merely its allocation, and use a hand-built threshold between the resulting scores to require a changed activation. For example, take an exposed degree-two agent with \(f=0.5\), \(c=0\), and \(u=\sigma(2.025)\). It fails at \(w=4\) and passes at \(w=4.1\). A random graph need not change when \(w\) changes slightly, so it is an inadequate negative fixture by itself.

## Pilot acceptance checklist

- Corrected positive source support, signed evidence, finite-difference derivatives, and skepticism derivative agree with the formulas.
- Zero-threat mechanism aliases and neither invariance are exact; uncached alias probes are separate verification runs.
- Hand examples verify strict thresholds, no spontaneous activation, isolates, zero seeds, anchored evidence, final delivery, and later belief updates of prior amplifiers.
- Direct-only paired reach is monotone; conditional belief nondecline and the exposure decomposition hold. Include a newly exposed incongruent-agent example with a negative belief contribution so the decomposition check is not vacuous.
- Fair asynchronous and synchronous terminal sets, relay fractions, and beliefs agree. Do not require matching first-share beliefs or schedule-specific timing.
- Fixed-\(w\) allocations have identical complete public traces and appropriately different belief; the perturbed-\(w\) hand fixture changes activation.
- Dedicated prior, sensitivity, threshold, seed, permutation, graph, and rewiring streams preserve the declared pairings. Changing prior shape cannot shift the other traits. Pilot and main stream families are disjoint.
- Every module is exercised, including negative evidence, prior/identity/size/degree variants, reversed and balanced seeds, belief-only sharing, and cue knockouts.
- The same-degree nested chain preserves every actor degree, simple-graph symmetry, and edge count; records attempted/accepted swaps, achieved mixing, target parity, and failure status. Check all planned graph targets before outcome runs; do not silently discard difficult graphs or reseed them based on cascade outcomes.
- The full design enumerates 62,560 nominal new executions under the declared aliases, and the primary analysis enumerates 792 contrasts. Counts are not claims that all parameter scenarios are globally distinct effective equations.
- Pilot records, runtime, version information, and code/manifest hashes are retained. Pilot outputs remain excluded from study estimates. Freeze any replication amendment before viewing new main outcomes.

Passing numerical checks supports faithful implementation of this model. It does not prove a mathematical statement by exhaustive testing, establish novelty, calibrate the psychology, or validate forecasts of human behavior.
