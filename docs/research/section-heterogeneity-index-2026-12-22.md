---
topic: section-heterogeneity-index
tags: area:engine, research
source_provenance: /research run in a cloud session against Osasuwu/music-intel-mcp#312, 2026-12-22
status: open
audit: 2026-12-22 — 36 claims: 29 SUPPORTED, 7 PARTIAL, 0 UNSUPPORTED, 0 UNCHECKABLE
---

## Question

Method question of Osasuwu/music-intel-mcp#312 (section probe): which statistic, which null and which correction for many tracks should decide that a track is heterogeneous? As asked: survey change-point and segmentation tests for within-track heterogeneity, multiple-testing control at about 2,000 tracks and permutation budgets; pick 2-3 candidate statistics; measure their miss and false-fire rates on synthetic stationary, two-half and multi-section tracks. Two older findings were to be checked: the first index misses two-half tracks, and 2,000 permutations cannot find fewer than about 20 heterogeneous tracks.

Asked for the method on the owner's tracks, answering for synthetic tracks only, because the 2,000-track store is on the owner's PC. The index has not been run on those data, so a change of method still comes before anyone has seen its result.

State of `main` on 2026-12-22 (ab0d14f): the split-point statistic replaced the segment distance in PR #323 (merged 2026-12-16), so the two-half miss is already fixed. The offline stage (PR #327) has run once: 1,284 valid tracks, which is above the 1,000 the rule needs. The report's variant metrics and H3 are not built yet.

Sub-questions: Q1 what the literature says about dependence, relevant differences and several sections; Q2 what it says about permutation p-values over many tests; Q3 how often each candidate misses and false-fires on synthetic tracks; Q4 whether criterion 4 (retention) can be passed by a window at all.

## Summary

**Recommendation.** Before `section-probe-report` computes H3, replace the index on `main` with the **section-gap test**: cut the track into sections, correct the distances between them for noise, and test directly whether the largest gap exceeds the kNN radius.

**What is wrong with the index on `main`.** On synthetic tracks it met neither bar written down before the run [C307].

- It misses sections that come back. With sections two radii apart it flags 100 % of half-against-half tracks, but 62 % of A-B-A-B, 29 % of tracks with one 30 s break and 0.2 % of tracks whose two sections take 30 s turns [C302]. One published set of annotated recordings averages 11.3 sections and 4.0 labels per annotation, so returns are ordinary [C147], [C149].
- It fires on tracks with no sections. At raw p, 27 % of such tracks are flagged over the milder settings and 86 % when neighbouring patches correlate at 0.9 [C301], [C303]. In samples of 1,300 tracks with no heterogeneous track at all it flags 40 % [C304]. Its null says "the order of the blocks does not matter", and ordinary autocorrelation already breaks that [C102], [C311].

**What the section-gap test does.** It met all three bars [C307]. In samples where 10 % of tracks are heterogeneous it finds 88 % of them, against 62 % for `main`, and 4 % of what it flags is wrong, against 85 % [C305]. It tests "the difference is at most the radius", the relevant-change form of Dette and Wied [C118], in place of a p-value plus a separate size cut-off, a combination limma's documentation warns, for fold-change cut-offs, can push the false discovery rate above its nominal level [C249].

**Its limits.** With heavy drift (correlation 0.9) it becomes cautious and misses much: it finds 80 % of half-against-half and 23 % of songs [C306]. It is not exact either: with no heterogeneous track it still flags 0 to 6 of 1,300, so H3's "at least 3 heterogeneous tracks" can be met by chance [C308]. With 13 real ones it flags 11 to 19 in all, so a bar of 10 separates the two cases on these data [C309].

**More permutations are not the cure.** The older finding on the 2,000-permutation floor holds as arithmetic [C404], but raising the budget to 26,000 changed no figure for `main` [C310]. The section-gap test uses no permutations, so the floor and the sequential methods built around it [C206] stop mattering.

**Criterion 4 cannot be passed as written by any window up to 60 s, whatever the data.** On four blocks the smallest p-value the permutation test can reach is 1/3 [C401]; C3x30 would need 57 % of all tracks at the floor and A120 16 % [C402]. So A60, B60 and C3x20 can flag no track and keep none of the full-track flags, by arithmetic, not by measurement [C405]. The section-gap index does not repair this alone, because significance needs data a short window lacks: it keeps 43 % on A120 [C403]. The question the criterion asks is whether the window still contains the difference. Judging the window by the size of the noise-corrected gap, and keeping the significance test for the full track, keeps 77 % on C3x30 and 68 % on A120, with 4 % false-fire [C406].

Nothing here was run on real embeddings. How strongly real patches are autocorrelated, and how large their noise is next to the kNN radius, is unknown; the correlation decides which block of M1 applies [C312].

## Recommendations

| # | Recommendation | State | Decided by |
|---|---|---|---|
| R1 | Replace the heterogeneity index on `main` with the section-gap test, and raise H3's "at least 3 heterogeneous tracks" to 10 per about 1,300, before the report computes H3 | needs-experiment | Run on the 1,284 stored tracks on the PC: pooled block correlation and noise-to-radius ratio, then the section-gap test on spliced halves of real tracks (Q3 lines under Open questions); a block-permuted variant of the split-point test in M1 and M2 (Q1 line) |
| R2 | In criterion 4 judge the window by the size of its noise-corrected gap (above the radius), and keep the significance test for the full track only | open | Q4 under Open questions: the share criterion 4 requires was not read into this report, and the size-only rule's best retention here is 77.4 % and 67.9 %; then the window run on the stored tracks |
| R3 | Do not spend on more permutations or sequential p-values for the index on `main` | needs-experiment | Pooled block correlation of the stored tracks: C310 was measured where 39-40 % of tracks are flagged falsely; with little autocorrelation the 2,000-permutation floor binds again (Q3 line under Open questions) |
| R4 | On the PC, print the pooled block correlation and the noise-to-radius ratio before any flag is shown, and read "few heterogeneous tracks" as low power when the block correlation is near 0.7 or above | holds | |

## Findings

### Q1 — dependence, relevant differences, several sections — answered with a gap

- **C101** [quoted] Local dependence in a multivariate sequence can lead to false change-point discoveries — "local dependence is common and could lead to false change-point discoveries" — [S1], abstract
- **C102** [quoted] A graph-based scan statistic with an ordinary permutation p-value rejects too often on an autocorrelated sequence without a change — "it rejects the null hypothesis more often than it should do" — [S1], section 3
- **C103** [quoted] In Chen's simulations circular block permutation controls type I error with and without local dependency — "controls type I error correctly for sequences with and without local dependency" — [S1], abstract
- **C108** [quoted] Kirch: the stronger the dependence, the longer the block should be; when in doubt choose the larger — "if in doubt – it is always better to choose a larger K." — [S2], section 4 (simulations), p. 13
- **C109** [quoted] Kirch's smallest sample is 80 points, and a block of 10 leaves only 8 blocks to permute — "there are only 8 blocks to permute." — [S2], section 4 (simulations), p. 11
- **C116** [inference] A 4-minute track is 22 blocks of 10 s (M6), so permuting groups of three or more blocks leaves 7 units or fewer, below the 8 at which Kirch saw many permutations give the same value of the statistic — from [C108], [C109]
- **C117** [quoted] A consistent test of "no change" detects an arbitrarily small change once the sample is large enough — "any consistent test will detect any arbitrary small change in the parameters if the sample size is sufficiently large" — [S3], section 1
- **C118** [quoted] Dette and Wied test the null of no relevant change, which the abstract writes as ‖θ1 − θ2‖ ≤ Δ — "investigates the null hypotheses of no relevant changes" — [S3], abstract
- **C130** [quoted] A single-change test of Wang, Zhu, Volgushev and Shao lost power drastically with two or three changes — "the power lost drastically when there are two or three change points" — [S4], v2, section 6.1
- **C134** [quoted] The E-divisive authors say their permutation procedure does not suit blockwise stationary observations — "the proposed procedure is not suitable for blockwise stationary observations" — [S5], section 2.4
- **C138** [quoted] Squared distances between noisy estimates are biased upward — "because the noise enters into a quadratic form, it is squared and causes a positive bias" — [S6], section 2.4
- **C147** [quoted] Large-scale SALAMI annotations average 11.3 segments and 4.0 distinct labels per annotation — "11.3 for the large-scale analyses, with half of the analyses having between 8 and 14 segments. ... On average, there were 4.0 unique large-scale labels" — [S7], section 4 (results), p. 559
- **C149** [inference] With more segments than labels, some sections return in a typical annotation — from [C147]

### Q2 — permutation p-values over many tests — answered with a gap

- **C206** [quoted] With BH the number of permutations has to cover the worst case of a single small p-value, tested at about alpha/M — "needs to be chosen in a manner that protects against the worst case in which all p-values are large except for one" — [S8], section 1
- **C247** [quoted] TREAT, a per-gene test used in genomics, puts the size threshold into the null hypothesis — "In other words, it uses an interval null hypothesis, where the interval is [-lfc,lfc]." — [S9], details
- **C249** [quoted] limma's documentation of `topTable`: a fold-change cut-off used together with a p-value cut-off can raise the false discovery rate above its nominal level when fold changes and p-values are not highly correlated — "If the fold changes and p-values are not highly correlated, then the use of a fold change cutoff can increase the false discovery rate above the nominal level." — [S10], note
- **C251** [inference] An index that flags a track on a corrected p-value for one hypothesis plus a separate size gate has the shape C249 warns about for fold-change cut-offs; that the index on `main` is built this way is not stated by any claim of this report — from [C249]

### Q3 — miss and false-fire on synthetic tracks — answered with a gap

- **C301** [measured] Over noise 0.7-1.5 radii and patch correlation up to 0.8, the index on `main` flags 26.9 % of tracks without sections, the neighbour statistic 36.2 %, the section-gap test 0.1 % — Own measurements, M1
- **C302** [measured] In the same settings with sections 2 radii apart, `main` flags 100 % of halves, 63.3 % of A-B-A, 61.7 % of A-B-A-B, 29.4 % of one 30 s break, 0.2 % of 30 s turns and 92.0 % of songs; the section-gap test 99.8 %, 99.4 %, 98.9 %, 94.1 %, 71.8 % and 80.8 % — Own measurements, M1
- **C303** [measured] At patch correlation 0.9 `main` flags 85.7 % of tracks without sections, the section-gap test 0.0 % — Own measurements, M1
- **C304** [measured] In four samples of 1,300 tracks with no heterogeneous track, after BH, `main` flags 40.1 %, the neighbour statistic 57.5 %, the section-gap test 0.2 % — Own measurements, M2
- **C305** [measured] With 10 % heterogeneous tracks `main` finds 62.1 % and 85 % of its flags are wrong; the section-gap test finds 87.5 % and 4 % are wrong — Own measurements, M2
- **C306** [measured] At patch correlation 0.9 the section-gap test finds 80.2 % of halves, 65.6 % of A-B-A-B, 45.0 % of breaks, 21.0 % of 30 s turns and 23.1 % of songs at 2 radii — Own measurements, M1
- **C307** [measured] Of the three bars written before the run, the section-gap test met all three and `main` and the neighbour statistic did not: `main` failed each of them, the neighbour statistic the false-fire bar and the wrong-among-flagged half of the third — Own measurements, M1, M2 and the criterion
- **C308** [measured] In 20 samples of 1,300 tracks with none heterogeneous the section-gap test flags 0 to 6 tracks, and 3 or more in 13 of them — Own measurements, M4
- **C309** [measured] With 13 heterogeneous tracks in 1,300 it flags 11 to 19, of which 9 to 13 are real — Own measurements, M4
- **C310** [measured] For `main`, 26,000 permutations gave the same found, false-fire and wrong-among-flagged figures as 2,000 at 0 %, 1 % and 10 % heterogeneous — Own measurements, M2
- **C311** [inference] `main` flags synthetic tracks without sections whose patches are autocorrelated, as C102 describes for a permutation p-value on a dependent sequence, and 26,000 permutations did not change the rate — from [C102], [C301], [C310]
- **C312** [inference] The rates depend strongly on patch correlation, so they carry over to real tracks only once it is known for them — from [C301], [C303], [C306]
- **C313** [measured] Changing the section penalty from 2 to 1 or 3 keeps false-fire at 0-1 % on flat tracks and songs 0.6 radii apart and moves the share of songs found at 2 radii between 58 % and 95 % — Own measurements, M5

### Q4 — can a window pass criterion 4? — answered with a gap

- **C401** [measured] On a 4-minute track A60, B60 and C3x20 give 4 blocks, on which the split-point test's smallest p-value is 1/3 — Own measurements, M6
- **C402** [measured] C3x30 gives 8 blocks (smallest p 0.029) and A120 gives 10 (0.0079); BH at 0.05 over 1,300 tracks then needs 57.1 % and 15.9 % of the tracks at that floor before it can flag one — Own measurements, M6
- **C403** [measured] In samples with 10 % heterogeneous tracks `main` flags on every window 0 % of what it flags on the full track; the section-gap test keeps 2.2 % on A60, 31.2 % on C3x30 and 43.4 % on A120 — Own measurements, M3
- **C404** [measured] On a full 4-minute track 2,000 permutations set the floor at 0.0005, so BH needs 1.0 % of 1,300 tracks at the floor — Own measurements, M6
- **C405** [inference] With the index on `main`, A60, B60 and C3x20 can flag no track after BH at 0.05, because their smallest p is 1/3; on any data in which the full track flags at least one track their retention is zero, which fails a criterion that asks for any retention — from [C401]
- **C406** [measured] Counting a window as passing when its noise-corrected gap exceeds the radius keeps 28.0 % on C3x20, 77.4 % on C3x30 and 67.9 % on A120, with 0.7 %, 3.5 % and 4.4 % false-fire — Own measurements, M3

## Disconfirming evidence

- [C102] — query: `permutation test change point serial dependence invalid level studentized block permutation asymptotically valid time series` — C103 and Kirch [S2] show block permutation does hold its level when blocks are long and many; C116 is why that does not help at 22 blocks.
- [C118] — query: `criticism relevant hypothesis equivalence test change point threshold Delta choice arbitrary conservative` — no direct criticism found; the threshold has to be fixed beforehand, which the kNN radius does here.
- [C249] — query: TREAT and double filtering — the TREAT paper itself expects a size cut-off to lower the false discovery rate by an unknown amount, seen only through a model-written fetch. Not resolved; C305 is the measurement for this case.
- [C206] — query: FDR control with few permutations — decoy procedures are reported to control the false discovery rate with one permutation per test, so the floor belongs to p-value methods only.
- [C305] — looked for settings where the section-gap test fails: heavy drift (C306), chance flags in a sample with none (C308), 30 s turns under strong correlation (M1).

## Coverage

| Channel | Read | Gap |
|---|---|---|
| Users | | not searched: the question is about a statistic |
| Specialists | [S9], [S10] | |
| Data | [S1]-[S8] | [S2], [S4] and [S7] were read by the author only through a model-written fetch; the audit read their own text |
| Adversarial | | the disconfirming searches above |

Overruns: about 31 searches and 40 page fetches for Q1 and Q2 together, against a ceiling of four and three each, because both have several parts. Paper sites refuse direct download here; the quotes from [S1], [S3], [S5], [S6] and [S8] were read in a browser on the page itself.

## Own measurements

All runs: `scripts/section_index_benchmark.py` with numpy 2.5.3 and scipy 1.18.1. Distances are in units of the median 10-NN radius between tracks. Commit 349e5eb holds the frozen method, the generator and the criterion, and was made before M1, M2, M3 and M6 ran. M4 and M5 were added after them and are exploratory.

Criterion, as written in 349e5eb: (1) at raw p and patch correlation up to 0.8, at most 5 % flagged in each of flat, song 0.6 radii apart, halves 0.6 apart; (2) in the same settings at 2 radii, at most 20 % missed in each of halves, ABA, ABAB, ABCD, break, song; (3) in samples of 1,300 with 10 % heterogeneous, after BH, at least 80 % found and at most 10 % wrong among the flagged.

The generator: patches are section means plus AR(1) noise with Student t(5) innovations in 96 dimensions, track length log-normal around 4 minutes. "Verse" is two sections in 30 s turns; "song" is 7-9 sections of uneven length over 5 labels; "ramp" is a slow build with no boundary. In samples, each track has its own patch correlation (0.3-0.85) and noise level; heterogeneous tracks differ by 1.5-3 radii, the rest are flat or songs 0.6 radii apart.

The section-gap test, as frozen: least-squares segmentation of the block means by dynamic programming, minimum section 2 blocks, penalty 2 noise units a section; one block autocorrelation for the whole sample (the median over tracks); squared gaps minus their expected noise; a one-sided normal test of "gap at most the radius" with a Bonferroni factor for pairs, once between sections and once between groups of sections closer than the radius; the smaller p doubled.

### M1 — share flagged per pattern, raw p

Command: `python scripts/section_index_benchmark.py patterns`
Output (pooled part; 2,700 tracks a row for rho <= 0.8, 900 for rho = 0.9):

```
columns: segment-distance (#321) | split-point (main) | neighbour | section gap
Pooled over sigma, rho <= 0.8: flagged share with its Wilson 95 % interval
flat    0.0 |  25.9 % [24.2, 27.5]   26.9 % [25.3, 28.6]   36.2 % [34.4, 38.1]    0.1 % [0.0, 0.3]
song    0.6 |  38.1 % [36.3, 40.0]   48.4 % [46.5, 50.3]   55.1 % [53.2, 56.9]    0.0 % [0.0, 0.1]
halves  0.6 |  42.1 % [40.3, 44.0]   62.9 % [61.0, 64.7]   63.2 % [61.3, 65.0]    0.1 % [0.0, 0.3]
halves  1.0 |  49.4 % [47.5, 51.3]  100.0 % [99.8, 100.0]  100.0 % [99.8, 100.0]    1.4 % [1.1, 2.0]
halves  2.0 |  45.3 % [43.4, 47.2]  100.0 % [99.9, 100.0]  100.0 % [99.9, 100.0]   99.8 % [99.5, 99.9]
ABA     2.0 |  42.2 % [40.4, 44.1]   63.3 % [61.4, 65.1]  100.0 % [99.9, 100.0]   99.4 % [99.0, 99.6]
ABAB    2.0 |  42.2 % [40.3, 44.1]   61.7 % [59.9, 63.5]   99.7 % [99.4, 99.8]   98.9 % [98.4, 99.2]
ABCD    2.0 |  76.7 % [75.1, 78.3]   99.7 % [99.4, 99.8]  100.0 % [99.9, 100.0]   96.0 % [95.2, 96.7]
break   2.0 |  59.1 % [57.2, 60.9]   29.4 % [27.7, 31.1]  100.0 % [99.8, 100.0]   94.1 % [93.2, 94.9]
verse   2.0 |   9.5 % [8.4, 10.6]    0.2 % [0.1, 0.5]   95.9 % [95.0, 96.5]   71.8 % [70.1, 73.5]
song    2.0 |  68.4 % [66.7, 70.2]   92.0 % [90.9, 92.9]   99.6 % [99.3, 99.8]   80.8 % [79.2, 82.2]
song    3.0 |  65.4 % [63.6, 67.1]   91.0 % [89.9, 92.0]   99.7 % [99.4, 99.8]   93.3 % [92.3, 94.2]
ramp    2.0 |  98.5 % [98.0, 98.9]  100.0 % [99.9, 100.0]  100.0 % [99.9, 100.0]   71.1 % [69.4, 72.8]
ramp    3.0 |  99.6 % [99.3, 99.8]  100.0 % [99.9, 100.0]  100.0 % [99.9, 100.0]   97.7 % [97.1, 98.2]

Pooled over sigma, rho = 0.9: flagged share with its Wilson 95 % interval
flat    0.0 |  83.3 % [80.8, 85.6]   85.7 % [83.2, 87.8]   85.8 % [83.3, 87.9]    0.0 % [0.0, 0.4]
song    0.6 |  94.4 % [92.8, 95.8]   97.2 % [95.9, 98.1]   97.2 % [95.9, 98.1]    0.1 % [0.0, 0.6]
halves  0.6 |  96.3 % [94.9, 97.4]   99.9 % [99.4, 100.0]   99.9 % [99.4, 100.0]    0.0 % [0.0, 0.4]
halves  1.0 |  96.2 % [94.8, 97.3]  100.0 % [99.6, 100.0]  100.0 % [99.6, 100.0]    0.1 % [0.0, 0.6]
halves  2.0 |  91.6 % [89.6, 93.2]  100.0 % [99.6, 100.0]  100.0 % [99.6, 100.0]   80.2 % [77.5, 82.7]
ABA     2.0 |  89.6 % [87.4, 91.4]   85.3 % [82.9, 87.5]  100.0 % [99.6, 100.0]   69.2 % [66.1, 72.2]
ABAB    2.0 |  87.7 % [85.4, 89.7]   82.3 % [79.7, 84.7]  100.0 % [99.6, 100.0]   65.6 % [62.4, 68.6]
ABCD    2.0 |  94.3 % [92.6, 95.7]   99.9 % [99.4, 100.0]  100.0 % [99.6, 100.0]   44.1 % [40.9, 47.4]
break   2.0 |  79.8 % [77.0, 82.3]   64.8 % [61.6, 67.8]  100.0 % [99.6, 100.0]   45.0 % [41.8, 48.3]
verse   2.0 |  39.2 % [36.1, 42.5]   17.9 % [15.5, 20.5]   99.9 % [99.4, 100.0]   21.0 % [18.5, 23.8]
song    2.0 |  87.3 % [85.0, 89.3]   97.3 % [96.1, 98.2]  100.0 % [99.6, 100.0]   23.1 % [20.5, 26.0]
song    3.0 |  81.3 % [78.7, 83.7]   95.1 % [93.5, 96.3]   99.9 % [99.4, 100.0]   58.2 % [55.0, 61.4]
ramp    2.0 |  99.4 % [98.7, 99.8]  100.0 % [99.6, 100.0]  100.0 % [99.6, 100.0]    4.0 % [2.9, 5.5]
ramp    3.0 |  99.9 % [99.4, 100.0]  100.0 % [99.6, 100.0]  100.0 % [99.6, 100.0]   53.1 % [49.8, 56.4]
```

### M2 — whole samples after BH

Command: `python scripts/section_index_benchmark.py population`
Output:

```
4 synthetic samples of 1300 tracks each, BH at q = 0.05

heterogeneous share 0% (0 of 5200); phi 0.24, 0.25, 0.26, 0.25
  split-point (main), 2,000   found n/a | false-fire  40.1 % [38.8, 41.5] | wrong among flagged 100%
  split-point (main), 26,000  found n/a | false-fire  40.1 % [38.8, 41.5] | wrong among flagged 100%
  neighbour, 2,000            found n/a | false-fire  57.5 % [56.1, 58.8] | wrong among flagged 100%
  section gap                 found n/a | false-fire   0.2 % [0.1, 0.3] | wrong among flagged 100%

heterogeneous share 1% (52 of 5200); phi 0.25, 0.25, 0.24, 0.25
  split-point (main), 2,000   found  65.4 % [51.8, 76.8] | false-fire  39.0 % [37.7, 40.4] | wrong among flagged 98%
  split-point (main), 26,000  found  65.4 % [51.8, 76.8] | false-fire  39.0 % [37.7, 40.4] | wrong among flagged 98%
  neighbour, 2,000            found 100.0 % [93.1, 100.0] | false-fire  57.3 % [55.9, 58.6] | wrong among flagged 98%
  section gap                 found  90.4 % [79.4, 95.8] | false-fire   0.3 % [0.1, 0.4] | wrong among flagged 22%

heterogeneous share 10% (520 of 5200); phi 0.25, 0.25, 0.24, 0.25
  split-point (main), 2,000   found  62.1 % [57.9, 66.2] | false-fire  38.9 % [37.5, 40.3] | wrong among flagged 85%
  split-point (main), 26,000  found  62.1 % [57.9, 66.2] | false-fire  38.9 % [37.5, 40.3] | wrong among flagged 85%
  neighbour, 2,000            found  99.4 % [98.3, 99.8] | false-fire  57.5 % [56.0, 58.9] | wrong among flagged 84%
  section gap                 found  87.5 % [84.4, 90.1] | false-fire   0.4 % [0.2, 0.6] | wrong among flagged 4%
```

### M3 — retention on window variants

Command: `python scripts/section_index_benchmark.py windows`
Output:

```
4 samples of 1300 tracks, 10 % heterogeneous. Retention: share of the
tracks flagged on the full track (split-point 2178, section gap 461) that
the same index flags on the window; last columns: largest corrected gap > radius
window | split-point (main) | section gap | gap size only | size only, false-fire
A30    | no index: fewer than two 20 s segments
B30    | no index: fewer than two 20 s segments
L30    | no index: fewer than two 20 s segments
A60    |   0.0 % [0.0, 0.2] |   2.2 % [1.2, 3.9] |   9.3 % [7.0, 12.3] |   0.6 % [0.4, 0.8]
B60    |   0.0 % [0.0, 0.2] |   6.1 % [4.2, 8.6] |  25.2 % [21.4, 29.3] |   0.5 % [0.4, 0.8]
C3x20  |   0.0 % [0.0, 0.2] |   2.8 % [1.7, 4.8] |  28.0 % [24.1, 32.2] |   0.7 % [0.5, 1.0]
C3x30  |   0.0 % [0.0, 0.2] |  31.2 % [27.2, 35.6] |  77.4 % [73.4, 81.0] |   3.5 % [3.0, 4.0]
A120   |   0.0 % [0.0, 0.2] |  43.4 % [38.9, 47.9] |  67.9 % [63.5, 72.0] |   4.4 % [3.9, 5.0]
```

### M4 — flagged tracks per sample

Command: `python scripts/section_index_benchmark.py counts --replicates 20 --seed 101`
Output:

```
Section gap, BH at q = 0.05, 20 samples of 1300 tracks: flagged per sample
  no heterogeneous track: [0, 0, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6]
  13 heterogeneous: in all [11, 12, 12, 12, 13, 14, 14, 14, 14, 14, 15, 16, 16, 17, 17, 17, 18, 19, 19, 19]
    real [9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 13, 13] false [1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 6, 6, 6, 7, 7, 7, 8]
```

### M5 — sensitivity to the section penalty

Command: `python scripts/section_index_benchmark.py sensitivity`
Output:

```
Section gap, sigma 1, share flagged at raw p <= 0.05, 200 tracks per cell
penalty rho  phi | flat 0, song 0.6, halves 1 | halves, ABAB, break, verse, song at 2
  1.0   0.5 0.07 | 0.00 0.01 0.12 | 1.00 0.99 0.99 0.92 0.95
  1.0   0.8 0.49 | 0.00 0.00 0.04 | 0.99 0.98 0.94 0.54 0.79
  2.0   0.5 0.18 | 0.00 0.01 0.04 | 1.00 0.99 1.00 0.83 0.86
  2.0   0.8 0.52 | 0.00 0.00 0.01 | 0.99 0.97 0.91 0.48 0.70
  3.0   0.5 0.20 | 0.00 0.01 0.01 | 1.00 0.98 0.99 0.60 0.81
  3.0   0.8 0.52 | 0.00 0.00 0.01 | 0.99 0.96 0.89 0.42 0.58
  4.0   0.5 0.21 | 0.00 0.01 0.01 | 1.00 0.96 0.96 0.50 0.75
  4.0   0.8 0.53 | 0.00 0.00 0.01 | 0.99 0.96 0.88 0.22 0.43
```

### M6 — smallest attainable p-value

Command: `python scripts/section_index_benchmark.py floor`
Output:

```
4-minute track. Floor: smallest split-point p on that many blocks. BH need:
share of the 1300 tracks that must sit at the floor before BH at q = 0.05 can flag any
  A30      14 patches,  2 blocks: no index
  B30      13 patches,  2 blocks: no index
  L30      14 patches,  2 blocks: no index
  A60      29 patches,  4 blocks: exact floor 0.33, with 2,000 permutations 0.33; BH need impossible
  B60      29 patches,  4 blocks: exact floor 0.33, with 2,000 permutations 0.33; BH need impossible
  C3x20    27 patches,  4 blocks: exact floor 0.33, with 2,000 permutations 0.33; BH need impossible
  C3x30    41 patches,  8 blocks: exact floor 0.029, with 2,000 permutations 0.029; BH need 57.1%
  A120     58 patches, 10 blocks: exact floor 0.0079, with 2,000 permutations 0.0079; BH need 15.9%
  full    117 patches, 22 blocks: exact floor 2.8e-06, with 2,000 permutations 0.0005; BH need 1.0%
```

## Open questions

- Q3 — the patch correlation, the noise level and the shape of real sections are unknown for the owner's tracks. The 1,284 stored tracks settle the first two: load the even rows of `mode__track_rms`, take block means, run `pooled_phi` and compare the residual noise with the kNN radius. It reads about 4 GB on the owner's PC and needs no new decoding.
- Q3 — the synthetic rates assume one autocorrelation model (AR(1)) and one noise shape. Splicing halves of two real stored tracks would test the index on real patches with a known answer.
- Q1 — no source validates a relevant-change test at about 22 dependent points in high dimension; the calibration here is by simulation only.
- Q4 — whether H3's third condition (at least 3 heterogeneous tracks displaced) needs a higher bar too was not measured.
- Q4 — the report does not state the share criterion 4 requires, so it does not say whether the size-only rule lets a window pass: its best retention here is 77.4 % (C3x30) and 67.9 % (A120), on synthetic tracks only. Reading the criterion's threshold in `docs/domain/multi-user-pilot.md` and running the window variants on the stored tracks settles whether R2 is enough; changing the criterion is the owner's decision.
- Q4 — no disconfirming search or run was made for C401-C406; a window run on real stored tracks is the check.
- Q3 — R3 rests on C310, measured where `main` flags 39-40 % of flat tracks; if real block correlation is low, few tracks sit at the 2,000-permutation floor and the budget matters again. The pooled block correlation of the stored tracks settles it.
- Q2 — the TREAT paper is reported (through a model-written fetch only) to expect a size cut-off to lower the false discovery rate, against C249. Reading the paper's own text settles which holds and under what condition.
- Q1 — block permutation, the remedy of C103 and of Kirch, was not among the candidates measured. Kirch reports only repeated values of the statistic at 8 blocks, not a loss of level, so C116 does not rule it out at 22 blocks. Adding a block-permuted variant of the split-point test to M1 and M2 settles it.

## Sources

- [S1] H. Chen, Change-point detection for multivariate and non-Euclidean data with local dependency — https://ar5iv.arxiv.org/html/1903.01598 — passage
- [S2] C. Kirch, Block permutation principles for the change analysis of dependent data (preprint) — https://imst1.ovgu.de/imst1_media/Publikationen/Zeitschriften/preprint_kirch07.pdf — passage (read at the audit, PDF pages 10-13)
- [S3] H. Dette, D. Wied, Detecting relevant changes in time series models — https://ar5iv.arxiv.org/html/1403.8120 — passage
- [S4] R. Wang, C. Zhu, S. Volgushev, X. Shao, Inference for change points in high-dimensional data via self-normalization — https://arxiv.org/html/1905.08446v2 — passage (read at the audit, v2)
- [S5] D. S. Matteson, N. A. James, A nonparametric approach for multiple change point analysis of multivariate data — https://ar5iv.labs.arxiv.org/html/1306.4933 — passage
- [S6] J. Diedrichsen, S. Provost, H. Zareamoghaddam, On the distribution of cross-validated Mahalanobis distances — https://ar5iv.arxiv.org/html/1607.01371 — passage
- [S7] J. B. L. Smith et al., Design and creation of a large-scale database of structural annotations (SALAMI, ISMIR 2011) — https://archives.ismir.net/ismir2011/paper/000099.pdf — passage (read at the audit, PDF page 5)
- [S8] L. Fischer, T. Barry, A. Ramdas, Multiple testing with anytime-valid Monte Carlo p-values, v4 — https://arxiv.org/html/2404.15586v4 — passage
- [S9] limma, ebayes.Rd (treat) — https://raw.githubusercontent.com/bioc/limma/HEAD/man/ebayes.Rd — passage
- [S10] limma, toptable.Rd — https://raw.githubusercontent.com/bioc/limma/HEAD/man/toptable.Rd — passage

## Audit

| Claim | Verdict | Note |
|---|---|---|
| C101 | SUPPORTED | |
| C102 | SUPPORTED | |
| C103 | SUPPORTED | |
| C108 | SUPPORTED | was `snippet`; quote found in the PDF, p. 13, read by page screenshot; label set to `quoted` |
| C109 | SUPPORTED | was `snippet`; quote found in the PDF, p. 11 (n = 80, K = 10), read by page screenshot; label set to `quoted` |
| C116 | PARTIAL | "22 blocks" comes from M6, not from C108 or C109; Kirch reports repeated values of the statistic at 8 blocks and says this "does not seem to influence the performance of the test", so "too few to permute" narrowed to the count |
| C117 | SUPPORTED | |
| C118 | PARTIAL | "a constant fixed beforehand" is not in the quote; claim narrowed to the abstract's formula. Section 1 of S3 does call Δ "a pre-specified constant" |
| C130 | SUPPORTED | was `snippet`; quote found in arXiv v2, section 6.1 (not 5.1); v1 not checked, source entry pinned to v2; label set to `quoted` |
| C134 | SUPPORTED | |
| C138 | SUPPORTED | |
| C147 | SUPPORTED | was `snippet`; both figures found in the PDF, section 4, p. 559, read by page screenshot; quote extended to the 4.0 labels, "a piece" changed to "per annotation"; label set to `quoted` |
| C149 | SUPPORTED | wording follows C147 |
| C206 | SUPPORTED | |
| C247 | SUPPORTED | |
| C249 | PARTIAL | the quote is about fold-change cut-offs in limma's `topTable`; claim had it as any size cut-off on an adjusted p-value; narrowed |
| C251 | PARTIAL | needs the premise that `main` flags on a BH discovery plus a size gate, which no claim states; rewritten as conditional. The premise holds in `docs/domain/multi-user-pilot.md` on the default branch, read at the audit |
| C301 | SUPPORTED | |
| C302 | SUPPORTED | |
| C303 | SUPPORTED | |
| C304 | SUPPORTED | |
| C305 | SUPPORTED | |
| C306 | SUPPORTED | |
| C307 | SUPPORTED | bar 2 is met by the section-gap test on "song" at 80.8 % found, interval [79.2, 82.2] |
| C308 | SUPPORTED | |
| C309 | SUPPORTED | |
| C310 | SUPPORTED | |
| C311 | PARTIAL | "because their blocks are not exchangeable" is a cause the pooled C301 does not isolate; narrowed to what the three claims show |
| C312 | PARTIAL | C301, C303 and C306 are pooled over the noise level, so they show dependence on patch correlation only; "noise level" removed |
| C313 | SUPPORTED | |
| C401 | SUPPORTED | |
| C402 | SUPPORTED | |
| C403 | SUPPORTED | |
| C404 | SUPPORTED | |
| C405 | PARTIAL | follows from C401 only as "no flag, zero retention"; what criterion 4 requires and the role of H3 are not stated by any claim; narrowed |
| C406 | SUPPORTED | |

Label verdict: open — the answer holds for synthetic tracks only: Q3 (correlation, noise and section shape of the real tracks) resolved unfavourably would change R1 and R3, and R2 is open on what criterion 4 requires.
Quote check: section-heterogeneity-index-2026-12-22.md: 14 quoted claim(s): 2 found, 0 changed, 0 NOT FOUND, 12 unfetchable, 0 no source (the 12 are refused to curl by this session's proxy; the audit read each on the page itself in a browser)

## Disposition

| Recommendation | State | Where |
|---|---|---|
| R1: replace the index on `main` with the section-gap test and raise the H3 bar | deferred | Osasuwu/music-intel-mcp#312: the method is fixed in the domain doc, so the owner decides, and the run on the stored tracks comes first |
| R2: judge the window by the size of its noise-corrected gap in criterion 4 | deferred | Osasuwu/music-intel-mcp#312: a change to the decision rule, the owner's decision |
| R3: no more permutations for the index on `main` | deferred | Osasuwu/music-intel-mcp#312: settled by the block correlation of the stored tracks |
| R4: print block correlation and noise-to-radius before any flag | deferred | Osasuwu/music-intel-mcp#312: part of building the H3 section of the report |
