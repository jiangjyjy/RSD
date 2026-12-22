r"""Prose for the controlled synthetic study. <<MAIN>>, <<SHIFT>>, <<ABL>>, <<DEV>> are replaced by tables."""

MAIN = r"""\subsection{Controlled synthetic study}
\label{sec:synth}

The two pilots were too small to separate methods, so we repeated them as a controlled study with the protocol of \cref{sec:eval}: five seeds per configuration, larger test sets, paired comparisons, and every baseline of the plan that has a synthetic counterpart. The simulator, backbone (a three-level 3D U-Net), schedule (600 source steps, then 300 fine-tuning steps per arm from the shared checkpoint) and RSD configuration ($p_{\mathrm{id}}=0.5$, degradations narrowing the tilt range by up to $10^\circ$ plus noise inside the measured support, Klein four-group views, unweighted soft cross-entropy) are those of the second pilot and were fixed before this study. Baselines are supervised fine-tuning; Mean Teacher with cube rotations and white noise; a FixMatch-style arm in which the current model labels a weak view (an element of $V$) and voxels with confidence at least 0.95 supervise a strong view (cube rotation, noise, and an $8^3$ cutout); entropy minimization on $\mathcal{U}$ added to the supervised loss; and a TENT-style source-free arm that minimizes entropy on $\mathcal{U}$ while updating only bias parameters, since the backbone has no normalization layers. The test sets (64 volumes at the target acquisition, 32 at $\pm60^\circ$ and $\pm45^\circ$) were generated once and used only for reporting. Decisions about the method were made on a separate labeled development set of 32 target volumes (\cref{app:synth}). One seed (seed 4) was replaced by seed 5 under a rule stated before inspecting any target result: a seed is discarded if the source model, before any adaptation, has AP below 0.1 on the $\pm60^\circ$ source data. Seed 4 failed this check (its source model predicted a constant, AP 0.000) and therefore gave every arm the same unusable starting point.

<<MAIN>>

<<FINDINGS_MAIN>>

<<SHIFT>>

<<FINDINGS_SHIFT>>

<<ABL>>

<<FINDINGS_ABL>>
"""

APP = r"""\section{Additional synthetic results}
\label{app:synth}

After the main $\pm35^\circ$ runs we tried three modifications of RSD that the pilots suggested might strengthen the unlabeled term: a larger distillation weight ($\lambda=3$), applying the same tilt-axis rotation $R_\phi$ ($|\phi|\le20^\circ$) to the teacher's and the student's inputs, which keeps both realizable, and weighting each voxel of the distillation loss by the teacher's confidence $|2q-1|$, which depends only on the teacher and so leaves the minimizer of the loss at the teacher's target as \cref{prop:monotone} requires. They were compared with RSD on the development set only (\cref{tab:synth-dev}). We adopt a candidate only if it improves development AP by at least 0.01 in every seed under both inference modes; this threshold was set after seeing the first two seeds, which we report for transparency. No candidate met it. After the low-dose results we also tested extending the supervised term to degraded source volumes (\cref{tab:synth-shift}); on the development sets it raised AP under low dose by 0.13 to 0.19 but lowered it under the asymmetric range by about 0.04 in plain inference, so it fails the same rule. The main tables use RSD as originally specified.

<<DEV>>
"""

FINDINGS_MAIN = r"""\paragraph{What \cref{tab:synth} shows.}
The shift is real but moderate: the source model loses 0.058 AP between $\pm60^\circ$ and $\pm35^\circ$. Every arm that keeps the supervised term recovers most of it, and RSD has the highest mean target AP under both inference modes (0.661 plain, 0.700 $V$-averaged). The margins over the strongest baselines are small, however: $+0.011$ to $+0.022$ over supervised fine-tuning, Mean Teacher and FixMatch, with RSD ahead in three or four of five seeds and paired $t$-tests far from significance ($p$ between 0.28 and 0.58). RSD's clearest property is stability. Its target AP ranges from 0.647 to 0.678 across seeds, whereas the worst seed of Mean Teacher, supervised fine-tuning and FixMatch reaches only 0.619, 0.588 and 0.569; we note this was not a stated hypothesis. The two entropy-based arms fail in this setting. Entropy minimization on $\mathcal{U}$ fell below 0.2 AP in three of five seeds, twice to nearly zero, and the TENT-style arm, which has no labeled term, ends slightly below the source model (0.587 against 0.591). Averaging predictions over $V$ at inference raises target AP for every arm, by 0.02 to 0.05, which is consistent with \cref{prop:geometric} but is shared by all methods and so does not separate them.

The study therefore does not confirm H1. With the observed spread of paired differences against Mean Teacher (standard deviation 0.036 in $V$-averaged AP), detecting the observed mean gain of 0.013 with 80\% power would take about 60 seeds, so the synthetic setting cannot resolve a gain of this size. We keep H1 as stated and leave its test to the cross-dataset experiments, where the shift between datasets is larger than the tilt-range shift simulated here."""

FINDINGS_SHIFT = r"""\paragraph{What \cref{tab:synth-shift} shows.}
The asymmetric range reproduces the pattern of the narrow range. RSD and Mean Teacher are the two strongest arms and indistinguishable (paired difference $+0.008$ plain and $-0.004$ $V$-averaged, three seeds), and both are ahead of supervised fine-tuning and FixMatch by margins that the seed spread does not resolve. The low-dose shift is the largest of the three, cutting the source model's target AP to about 0.25. \textit{[Interim version: the low-dose column and the ablations are still running; this paragraph and \cref{tab:synth-abl} will be completed when they finish.]}"""

FINDINGS_ABL = r"""% ablation findings pending"""

FINDINGS_SHIFT = r"""\paragraph{What \cref{tab:synth-shift} shows.}
The three shifts do not behave alike. Under the narrow and the asymmetric tilt range, RSD and Mean Teacher are the two strongest arms and cannot be separated (paired differences between $-0.004$ and $+0.014$, all $p>0.3$). Under the low-dose shift the order reverses, and RSD fails. Supervised fine-tuning on the clean source makes the model worse on the noisy target in one seed (AP 0.075) and FixMatch collapses in all three, while Mean Teacher reaches 0.474. RSD reaches only 0.226, below the source model, and trails Mean Teacher in every seed ($-0.249$, $p=0.04$).

Two further rows locate the cause. Applying \cref{lem:degrade} to the labeled source as well, so that the supervised term ranges over $\Tset(a)$ and sees target-level noise, raises RSD to 0.389 under low dose; the same supervised term without $\mathcal{U}$ gives 0.392. The gain therefore comes from the supervised term, and the distillation term adds nothing in this setting. The same change costs about 0.02 AP under the two tilt shifts, so it is not a uniform improvement, and we did not adopt it (\cref{app:synth}). Our reading is that a noise shift is decided by how much target-level noise the network is trained on. Mean Teacher adds white noise to every student view at all frequencies; RSD adds noise only inside the measured support and, with $p_{\mathrm{id}}=0.5$, only in half of the views, which is too little when the target is already near the detection limit. This comparison does not test H2, since Mean Teacher and RSD differ in several components, but it shows that unrealizable views did not hurt here. We record it as a failure mode of RSD as specified: the degradation family must reach noise levels well beyond the target's own, and $p_{\mathrm{id}}$ should be set with the target's signal-to-noise ratio in mind, which the cross-dataset experiments will have to address."""

FINDINGS_ABL = r"""\paragraph{What \cref{tab:synth-abl} shows.}
Every ablation lowers mean target AP relative to RSD, under both inference modes, and the three largest drops are the ones the hypotheses single out: unrealizable cube rotations for the student ($-0.022$ plain, $-0.029$ $V$-averaged; RSD ahead in all three seeds), the reversed direction ($-0.021$ and $-0.024$), and removing $\mathcal{U}$ altogether ($-0.024$ and $-0.021$). Re-imposing the target support after a cube rotation recovers most of the first loss ($-0.007$), as \cref{prop:geometric} would predict, and the symmetric variant, the unaveraged teacher and both extreme values of $p_{\mathrm{id}}$ cost between 0.003 and 0.016. None of these differences is significant with three seeds (smallest $p=0.06$), and each is smaller than the seed-to-seed spread of the main study. The ablations are therefore consistent in sign with H2, H3 and H4 but do not establish them; at the gains seen here, the cross-dataset study will need its planned five seeds per configuration and likely more."""
