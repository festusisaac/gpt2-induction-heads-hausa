# Induction Heads in GPT-2 Small: Replication and an Extension to Hausa

**Festus Isaac · December 2026**

A replication of *In-context Learning and Induction Heads* (Olsson et al., 2022) in GPT-2 small, extended to **Hausa**, a West African language spoken by tens of millions of people (mainly in northern Nigeria and Niger) that is rare in GPT-2's training data.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/festusisaac/gpt2-induction-heads-hausa/blob/main/Induction_Heads_Replication_Hausa.ipynb)

 **Full write-up:** https://medium.com/@festusisaac848/induction-heads-in-gpt-2-small-replication-and-an-extension-to-hausa-a-low-resource-african-9584fca61fa7

---

## Key findings

- **Replication.** On repeated random tokens, loss falls from **13.25 → 0.28** on the second copy. The top induction heads (**5.1, 5.5, 6.9, 7.2, 7.10**) and the previous-token head **4.11** match those commonly reported for GPT-2 small.
- **Causal evidence.** Zero-ablating the top 6 induction heads removes **42%** of in-context learning; adding head 4.11 raises this to **67%**. Six random heads remove about 2%.
- **Hausa extension.** On 10 BBC Hausa news passages and their English translations, removing the top 6 induction heads erases **65%** of in-context learning on Hausa vs **34%** on English. Hausa is higher in **10/10 pairs** (Wilcoxon p = 0.002). The same heads do the copying in both languages.
- **Why.** Mostly tokenization: Hausa is split into **1.9× more tokens per word**, and reliance on induction heads grows with context length. A smaller language effect remains at matched length (**8 points, 9/10 pairs, p = 0.006**).

![Reliance on induction heads vs. context length](figures/07_length_curve.png)

## Results at a glance

| Heads zero-ablated (random tokens) | Copy-2 loss | Share of in-context learning removed |
|---|---|---|
| None | 0.28 | 0% |
| 6 random heads (avg of 10) | 0.53 | 2% |
| Previous-token head 4.11 | 0.53 | 2% |
| Top 6 induction heads | 5.73 | 42% |
| Top 6 induction heads + 4.11 | 8.92 | 67% |

| BBC passages (mean of 10) | English | Hausa |
|---|---|---|
| Tokens per word | 1.22 | 2.37 |
| Share of in-context learning removed | 34% ± 8% | 65% ± 7% |
| … at equal token length | 34% | 44% (p = 0.0098) |

**Share of in-context learning removed** = (ablated copy-2 loss − copy-2 loss) / (copy-1 loss − copy-2 loss).

## Figures

| | |
|---|---|
| ![](figures/01_loss_curve.png) | ![](figures/02_induction_scores.png) |
| ![](figures/03_prev_token_scores.png) | ![](figures/04_ablation_effect.png) |
| ![](figures/05_pairs_english_vs_hausa.png) | ![](figures/06_mean_bar.png) |

## Repository contents

```
Induction_Heads_Replication_Hausa.ipynb   # full notebook with outputs
figures/                                  # all charts (PNG)
results/
  passage_results_bbc.csv                 # per-passage results, BBC data
  length_results_bbc.csv                  # length-curve results, BBC data
  passage_results.csv                     # pilot (synthetic passages)
  length_results.csv                      # pilot (synthetic passages)
```

## How to reproduce

1. Click **Open in Colab** above.
2. **Runtime → Change runtime type → T4 GPU.**
3. **Runtime → Run all.** Takes about 10 minutes.

Requires `transformer_lens>=3.9,<4` (version 4 removed `HookedTransformer`; the notebook pins this).

## Data

10 posts from the [BBC Hausa live news page](https://www.bbc.com/hausa/live/cqrmmw8z4mgzt), 21 December 2026 (links to each post are in the write-up's appendix). English versions via Google Translate. Article text © BBC, used here for non-commercial research.

## Limitations

One model (GPT-2 small); zero-ablation only; 10 short news passages from a single day; machine-translated English; heads selected on random tokens. See the write-up for details.

## References

- Olsson et al. (2022). [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
- Elhage et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
