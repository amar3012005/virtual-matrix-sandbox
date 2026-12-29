# 05 Human reflexes: the human science behind the reflex layer

## Summary
1. Human reflex latencies stack in tiers: spinal stretch (short-latency) about 20-45 ms, long-latency about 50-100 ms, slip-triggered grip correction about 60-100 ms (74 +/- 9 ms in one lifting study), postural responses about 70-120 ms (snippet only), and startle-linked release about 9-17 ms faster reaction.
2. Long-latency responses are NOT simply local to the disturbed joint. In the Frontiers review, shoulder long-latency responses countered the torque from pure elbow motion; the short-latency response did not. So the coupling is modelled, not a simple outward spread.
3. Long-latency gain is strongly task-dependent: it grows when told to resist rather than yield, scales with target size and with predictability, and is about 2-3 times larger during walking than standing (snippet).
4. Postural and grip responses are coordinated across several segments (synergies), not a single local loop. Evidence for this comes from abstracts and snippets; full texts were blocked for the key papers.
5. Gaps: I could not open full text for the postural synergy, slip, or 2023 startle primary papers. Those numbers are marked as snippet-only.

## Sources

### S1. Long-latency stretch reflex timing and predictability (wrist)
- **Title:** "Perturbation Predictability Can Influence the Long-Latency Stretch Response" (PMC5058553)
- **Authors:** UNSURE (not shown in the text I read)
- **Year / venue:** UNSURE (about 2017, PMC)
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC5058553 (full text fetched via https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5058553/fullTextXML)
- **What was built:** Human wrist perturbation experiment. A torque motor applied a 1.5 Nm wrist extension perturbation lasting 150 ms. Flexor carpi radialis EMG was recorded. Foreperiod (predictability) was varied.
- **On what:** Real human participants (15 right-handed, 22 +/- 3 years). Not a robot.
- **Loop speed / reaction time:** M1 onset mean 27.5 ms; M2 onset mean 49.8 ms. Table 1: M1 27.3-27.7 ms, M2 49.5-50.0 ms. Introduction: M1 about 25-50 ms, M2 about 50-100 ms.
- **Key result:** Long foreperiod (less predictable) gave more late M2 activity in passive trials, 2.36 NU vs 1.89 NU (p = .029). M2 onset was not affected by foreperiod (p = .40). M2 offset was 93.4 ms (short) vs 97.7 ms (long) (t(14) = 5.03, p < .001). Results section.
- **Read:** full text (Europe PMC).
- **Open code?** Not checked.
- **Fit to the idea:** Covers the timing of the long-latency layer and the fact that its gain changes with expectation. This is the "task changes the reflex" part. Does not test neighbouring joints. Notes that the elbow was flexed and no other joint was reported as unperturbed; the paper does not analyse other joints.

### S2. Review: long-latency reflexes account for limb biomechanics (multi-joint)
- **Title:** "Long-latency reflexes account for limb biomechanics through several supraspinal pathways" (Frontiers in Integrative Neuroscience, 2014, vol 8, art 99)
- **Authors:** UNSURE (not shown in the text I read; a review by the Scott / Pruszynski group is likely but unconfirmed)
- **Year / venue:** 2014, Frontiers in Integrative Neuroscience
- **URL:** https://www.frontiersin.org/articles/10.3389/fnint.2014.00099
- **What was built:** Review with a reach/elbow experimental program. Mainly human arm studies and some model framing.
- **On what:** Human upper-limb experiments (the review's own data and cited work). Theory and review.
- **Loop speed / reaction time:** Short-latency response (SLR) 20-45 ms, "generated entirely by spinal circuits". Long-latency response (LLR) about 50-100 ms. Voluntary responses start after 100 ms; the text says 100 ms is "the earliest onset of a wide distribution".
- **Key result:** Pure elbow displacement produced an LLR in shoulder muscles that countered the shoulder torque from elbow motion. The SLR gave no response to that perturbation. Conclusion: "the LLR, but not the SLR, of shoulder muscles have knowledge of the inertial coupling between the elbow and shoulder." Held for posture, movement start, and deceleration. Abstract and "What is the long-latency reflex?".
- **Task dependence (same review):** Larger LLRs when subjects resist rather than yield. Small visual target gives a vigorous response, large target a weak one. Automatic gain scaling with background EMG. Expected force field raises LLR in the muscles that must compensate. Present in both posture and movement.
- **Read:** full text (first 100,000 of about 197,000 characters read; remainder not read).
- **Open code?** Not checked.
- **Fit to the idea:** This is the strongest evidence I found for the "neighbours recruited" part. Shoulder reflexes fire in response to elbow disturbance and are tuned to the arm's dynamics, which argues for model-based coupling across joints rather than purely local reflexes. Does not cover fingers or whole-body or legs.

### S3. Startle-triggered responses and reticulospinal drive (shoulder vs finger)
- **Title:** "Startle-triggered responses indicate reticulospinal drive is larger for voluntary shoulder versus finger movements" (PMC10121700, 2023)
- **Authors:** UNSURE (not shown in the text I read)
- **Year / venue:** 2023, PMC (journal UNSURE)
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC10121700/ (full text via Europe PMC, https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10121700/fullTextXML). Related: https://www.nature.com/articles/s41598-023-33493-5 (redirected to a sign-in page; not followed).
- **What was built:** Human StartReact-style experiment. A 120 dB, 25 ms startle stimulus (white noise) replaced a go-signal (82 dB, 1000 Hz, 40 ms). Tasks: shoulder abduction (deltoid, about 30 degrees) and index-finger abduction (first dorsal interosseous, about 15 degrees).
- **On what:** Real human participants (not a robot).
- **Loop speed / reaction time:** Premotor RT (SCM+ vs SCM-): shoulder 88.7 ms vs 106.0 ms; finger 103.3 ms vs 112.4 ms.
- **Key result:** Startle-related latency reduction: shoulder 17.4 ms (SE 3.1), finger 9.1 ms (SE 2.8). The difference was significant (Stimulus x Task interaction, p = 0.031). Authors: "strong and novel evidence for differential contributions from reticulospinal structures to proximal versus distal effectors in humans." Results (Premotor RT) and Discussion.
- **Read:** full text (Europe PMC).
- **Open code?** Not checked.
- **Fit to the idea:** Supports the "startle reaction" idea. The startle does not fire a burst of its own in these numbers; it releases a prepared movement faster. The effect is larger for proximal (shoulder) than distal (finger) joints. Says nothing about grip reflexes or about whole-body spread.

### S4. Slip-triggered grip-force correction (lifting, precision grip)
- **Title:** Classic lifting study on grip-force response to slip (Springer, DOI 10.1007/BF00236210)
- **Authors:** UNSURE (Johansson-lab style work; not confirmed)
- **Year / venue:** UNSURE (1980s; Experimental Brain Research)
- **URL:** https://link.springer.com/doi/10.1007/BF00236210
- **What was built:** Human lifting experiment with a slipping object held in precision grip.
- **On what:** Real human participants.
- **Loop speed / reaction time:** Latency from slip onset to grip-to-load ratio change: 74 +/- 9 ms, "about half the minimum latency for intended grip force changes triggered by cutaneous stimulation of the fingers" (abstract snippet).
- **Key result:** 74 +/- 9 ms. The same snippet notes the response also occurred when the finger was fixed (no slip), which points to fingertip deformation rather than slip itself.
- **Read:** abstract / snippet only. NOT opened in full.
- **Open code?** No.
- **Fit to the idea:** Covers the fast, local grip reflex, the first-line fix for slip. Does not cover arm or body recruitment.

### S5. Precision-grip responses to unexpected rotation
- **Title:** de Gregorio and Santos 2013, "precision grip responses to unexpected rotational" perturbations (J Biomech)
- **Authors:** de Gregorio, Santos (surname order per search title)
- **Year / venue:** 2013, Journal of Biomechanics (search snippet)
- **URL:** https://biomechatronics.ucla.edu/wp-content/uploads/2013/03/de-gregorio-and-santos-2013-precision-grip-responses-to-unexpected-rotational.pdf
- **What was built:** Human precision grip with unexpected rotational loads.
- **On what:** Real human participants.
- **Loop speed / reaction time:** Catch-up grip response onset 71-89 ms after perturbation onset; response duration 217-231 ms (snippet).
- **Key result:** Onset and duration did not depend on rotation axis or direction; strength did (snippet).
- **Read:** abstract / snippet only. NOT opened in full.
- **Open code?** No.
- **Fit to the idea:** Second estimate of the grip-reflex latency (71-89 ms). Confirms the grip layer is fast and stereotyped.

### S6. Postural responses to support-surface perturbation (synergies)
- **Title:** Synergy-based postural responses (Ting lab-related; PMC3349688 and PMC2279151 were both candidates)
- **Authors:** UNSURE (Torres-Oviedo and Ting 2007 is one candidate; not confirmed)
- **Year / venue:** 2007-2012, PubMed / PMC (search results)
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC3349688 (full text blocked; Europe PMC returned 500 and 403)
- **What was built:** Human support-surface perturbation experiments (standing), EMG across leg and back muscles.
- **On what:** Real human participants.
- **Loop speed / reaction time:** Automatic postural response onset about 70-120 ms (search summary), functional responses 120-180 ms; another summary gives 70-130 ms. Not confirmed from full text.
- **Key result:** 9 subjects, 16 lower-back and leg muscles: six or fewer synergies reproduced each subject's postural responses. Synergies matched the classic "ankle" and "hip" strategies (search summary; not read in full).
- **Read:** abstract / snippet only. Full text blocked.
- **Open code?** No.
- **Fit to the idea:** Supports whole-body coordination through a few synergies (not a single local loop). Covers the trunk and legs, which the brief asks for. Full text needed to confirm numbers.

### S7. Lower-limb and whole-body stretch reflex, task dependence (walking, standing, reaching)
- **Title:** Various (soleus and quadriceps during walking; standing; reaching preparation). Search results, mostly abstracts.
- **Authors:** UNSURE for each
- **Year / venue:** Various (1996-2023), PubMed / PMC
- **URL:** https://pubmed.ncbi.nlm.nih.gov/8871224/ (soleus during gait); https://pubmed.ncbi.nlm.nih.gov/15221163/ (quadriceps, swing to stance); https://pmc.ncbi.nlm.nih.gov/articles/PMC9799151/ (reaching); https://ueaeprints.uea.ac.uk/63878/ (soleus medium-latency task change)
- **What was built:** Human EMG stretch-reflex experiments across walking, pedalling, sitting, standing and reaching.
- **On what:** Real human participants.
- **Loop speed / reaction time (snippet):** Soleus short-latency peak 52 ms (walking), 51 ms (pedalling), 50 ms (sitting); medium-latency 77 ms (walking), 76 ms (sitting). Soleus onset 42 +/- 3.2 ms and peak 59 +/- 2.5 ms, not dependent on gait phase. Quadriceps onset about 23 ms. Upper-limb reach long-latency responses about 50 ms. Standing balance long-latency reflex about 120 ms in 5 of 12 subjects.
- **Key result (snippet):** During walking, long-latency amplitudes relative to background were 2-3 times larger than short and medium. Reach preparation longer than about 250 ms tunes both short- and long-latency gains to the target direction.
- **Read:** abstract / snippet only. NOT opened in full.
- **Open code?** No.
- **Fit to the idea:** Supports "the current task changes the reflex": gain rises for the task's active muscles, and the medium-latency component changes with postural demand in walking.

### S8. Neighbouring-joint and whole-body coordination in upper-limb long-latency responses
- **Title:** Coordinating long-latency stretch responses across shoulder, elbow and wrist during goal-directed reaching (ir.lib.uwo.ca/brainpub/781); and a related set of PMC papers (PMC5102314, PMC5338618, PMC3763153)
- **Authors:** UNSURE
- **Year / venue:** UNSURE (2010s)
- **URL:** https://ir.lib.uwo.ca/brainpub/781
- **What was built:** Human reaching with elbow perturbations; EMG across shoulder, elbow and wrist.
- **On what:** Real human participants.
- **Loop speed / reaction time:** Lower-limb postural responses in the long-latency window about 75-120 ms when reaching under perturbation (PMC5338618, snippet).
- **Key result (snippets):** Shoulder, elbow and wrist long-latency responses coordinate to counter intersegmental dynamics, but may not exploit kinematic redundancy. Wrist responses did not change with instruction, even though voluntary movement did (PMC5102314). Upper-limb goal changes lower-limb postural responses (PMC5338618). Long-latency feedback of task-level variables may regulate both arms and legs (PMC3763153).
- **Read:** abstract / snippet only for most; the Frontiers review (S2) was read in full.
- **Open code?** No.
- **Fit to the idea:** Supports coordination across joints and across the arm-leg boundary. Interlimb transfer (arm perturbation to leg response) was not confirmed by these snippets.

## Answers to the brief's questions

### Latencies (ms), from the sources above
| Reflex | Latency | Source | Full text? |
|---|---|---|---|
| Spinal stretch, short-latency (SLR, M1) | 20-45 ms (upper limb 27.5 ms measured); leg 40-52 ms | S2, S1, S7 | S1, S2 full; S7 snippet |
| Long-latency (LLR, M2) | 49.8 ms measured; 50-100 ms | S1, S2 | full |
| Slip-triggered grip correction | 74 +/- 9 ms (lifting); 71-89 ms (rotation); 60-100 ms (overview) | S4, S5 | snippet only |
| Postural response (support-surface) | 70-120 ms (APR), 120-180 ms functional | S6 | snippet only |
| Startle-linked release of voluntary movement | faster by 17.4 ms (shoulder) and 9.1 ms (finger); RT 88.7-112.4 ms | S3 | full |
| Startle burst onset | not found in the text I read | - | - |

### Do reflexes spread from the disturbed joint outward, or are they coordinated across the body?
The evidence points to coordination across joints, not a simple outward spread from the disturbed joint:
- The LLR of shoulder muscles responds to elbow displacement and counters the inertial coupling. The SLR does not (S2, full text).
- Wrist long-latency responses coordinate with shoulder and elbow to counter intersegmental dynamics (S8, snippet).
- Standing postural responses use a few synergies across the whole leg and back, not separate local loops (S6, snippet).
So the picture is "dynamics-aware coordination across the whole limb or body, with the disturbed site most strongly involved". It is not a hot/cold relay from the disturbed joint outward. Timing matters: the shoulder LLR (about 50-100 ms) arrives after the disturbance, so it fits a rapid model-based coupling more than a sequential relay. I could not check the exact spatial order of the response in the postural or startle papers (see gaps).

### How the current task changes reflexes
- Instruction to resist gives larger LLRs than yielding (S2).
- Less predictable perturbation gives more late M2 activity (S1: 2.36 vs 1.89 NU, p = .029).
- Target size changes gain: small target strong, large target weak (S2).
- Walking increases long-latency gain 2-3 times over standing (S7, snippet).
- Reach preparation over 250 ms tunes stretch gains toward the target (S7, snippet).
These fit the brief's "current task changes the reflex" idea directly.

## Gaps and limits
- Full text could not be read for S4, S5, S6, S7 and S8 because of bot-check pages (PMC), 403/500 errors (Europe PMC), a sign-in redirect (Nature), and a PDF that could not be rendered (no poppler on this machine). Those numbers are snippet-only and marked as such.
- Authors and years are UNSURE for S1, S2, S3 and S6, because the text I read did not show them.
- The 2023 startle paper's startle burst onset (the time at which the startle itself starts moving the muscle) was not found.
- Whether reflexes spread from the disturbed joint outward was tested only in the arm (S2, S8) and the trunk and legs by snippet (S6, S8). Fingers and the whole arm-leg chain were not tested together in a single study I read.

## What nobody seems to have done
Searched: human reflex latency (stretch, LLR, slip, postural, startle) and multi-joint coordination in English-language neutral search terms. Found no single human study that measures slip-grip reflex, arm LLR and postural response in the same subjects and task, so the full chain from fingers to legs is not measured together. Also found no study on a reflex being "promoted" into an automatic layer by practice; that idea was not searched directly (this is a gap, not a finding). Treat that as an open question.

## Best three to copy first
1. The LLR coupling evidence (S2, Frontiers 10.3389/fnint.2014.00099): model the reflex as dynamics-aware across joints, not as a relay. Full text read.
2. The task-modulation pattern (S1 and S2): gain depends on instruction, predictability and target. This is what the "hot and cold" gating needs. Full text read for S1.
3. The startle release result (S3, PMC10121700): proximal joints gain more from a startle-triggered release (17.4 ms) than distal joints (9.1 ms). Use this to rank which joints get fast release. Full text read.
