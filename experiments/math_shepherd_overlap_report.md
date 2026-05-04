# Math-Shepherd training overlap report

## Val subset

- Source: GSM8K-train (subsampled by R1-Distill-Qwen-1.5B trajectory generation)
- N unique problem ids: 242
- Example ids: ['gsm8k-train-399', 'gsm8k-train-1486', 'gsm8k-train-1545', 'gsm8k-train-921', 'gsm8k-train-1986']

## PRM800K overlap
PRM800K (Lightman et al. 2024) was annotated on MATH problems. GSM8K and MATH are disjoint datasets. Direct problem overlap with our val subset is structurally zero.

Lookup result (first 1000 rows): {'n_rows_inspected': 1000, 'sources_seen': {'unknown': 1000}, 'note': 'PRM800K is built from MATH problems, not GSM8K. Our val is GSM8K-train; direct problem overlap is structurally zero.'}

## MetaMathQA overlap
MetaMathQA (Yu et al. 2024) augments GSM8K-train and MATH-train with rephrasings. Math-Shepherd (Wang et al. 2024) was trained partly on MetaMathQA-derived rollouts. Therefore the original GSM8K-train problems whose rephrasings appear in MetaMathQA are problems whose text Math-Shepherd has effectively seen (in rephrased form) at training time.

MetaMathQA has 13893 unique question texts (after dedup at first 120 chars).

## Implication for the headline comparison
Math-Shepherd has likely been exposed to *rephrased versions* of some of our 250 val problems via MetaMathQA's training augmentation, but not to the exact same problem text or the exact same trajectories. Our K9 head was trained on R1-Distill-Qwen-1.5B's GSM8K-train trajectories, and the val/train split is trajectory-disjoint. 

The +14.0pp K9 vs Math-Shepherd lift is therefore a comparison between (a) a head trained on the exact trajectory distribution it is evaluated on, and (b) a head trained on a different reasoner's trajectories from the same problems (in rephrased form). Both heads have plausibly *seen* the underlying problem space; the difference is the trajectory distribution. We treat this as a comparison of step-quality scoring on R1-1.5B trajectories rather than as a claim that K9 generalises to arbitrary trajectory distributions; the cross-reasoner experiments (Section 4.4) provide the generalisation evidence.
