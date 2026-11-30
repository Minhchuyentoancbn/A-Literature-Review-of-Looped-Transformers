# Looped Transformers: When Does Recurrence Pay Off?

**[arXiv:2611.35712](https://arxiv.org/abs/2611.35712)** · [PDF](https://arxiv.org/pdf/2611.35712) · [Reading list](READING_LIST.md) · [109 references](REFERENCES.md) · [Cite this paper](#citation)

Minh Le<sup>∗</sup>, Truong Giang Doan<sup>∗</sup>, Bao-Ngoc Dao<sup>∗</sup>, Minh Chu Xuan<sup>∗</sup>, Binh Anh Nguyen<sup>∗</sup>, Pham Chau Long<sup>∗</sup>, Huy Huu Nguyen<sup>∗</sup>, Quyen Tran, Quan Dao, Yong Liu, Dimitris N. Metaxas, Jieyang Chen, Yingyan (Celine) Lin, and Linh Ngo Van<br>
<sup>∗</sup> Equal contribution.

A looped Transformer gains depth by applying the same layer or block several times. This gives a model more computation at a fixed parameter count, but the return depends on what it must do. We examine how architecture, training, and inference affect prediction quality, and when fewer recurrent updates translate into lower latency or memory use.

<p align="center">
  <a href="https://arxiv.org/html/2611.35712v1#S3.F2"><img src="assets/parameter-sharing.png" width="660" alt="Untied layers have independent weights. Strict looping reuses the same weights at each depth. Relaxed looping adds parameters specific to each iteration."></a>
</p>

*Figure 2. Strict sharing reuses all core weights across iterations. Relaxed sharing adds iteration-specific parameters to the shared core.*

## Evidence and deployment

At the same training-token count and executed depth, a 12-layer block applied twice raises average math accuracy from **29.3% to 34.3%** over an untied 24-layer model. Validation perplexity also rises, from 7.40 to 7.90. The same architectural choice helps one objective and hurts the other. [Saunshi et al.](https://proceedings.iclr.cc/paper_files/paper/2025/file/2676109d49d1eb26d6bc584a8f556305-Paper-Conference.pdf)

<p align="center">
  <a href="https://arxiv.org/html/2611.35712v1#S5.F5"><img src="assets/accuracy-compute.png" width="830" alt="Two within-study accuracy–compute comparisons. A 12-layer core used twice gains five math accuracy points at matched depth. Routed MoR-2 gains 0.6 few-shot points at 74.5% of baseline forward FLOPs with matched training tokens."></a>
</p>

*Figure 5. Each panel compares configurations with its own untied baseline. The left panel holds training tokens fixed. On the right, MoR-2 is evaluated at matched tokens (20B) or matched forward FLOPs (27B tokens). The benchmarks and FLOP accounting differ across panels.*

| Deployment question | What the measurements show |
| --- | --- |
| What does recurrence buy on a 125M-parameter phone model? | Applying each MobileLLM layer twice raises average commonsense accuracy from 46.3% to 47.0%. Mean FP16 execution time on an iPhone 13 rises from 15.6 to 16.0 ms. [Liu et al.](https://proceedings.mlr.press/v235/liu24ce.html) |
| How many iterations does Huginn need for 64% normalized HellaSwag accuracy? | Of 8, 16, and 32 iterations, 16 is the first to qualify (64.67%). Going to 32 adds 0.54 percentage points. In a separate RTX 6000 Ada generation benchmark, throughput falls from 380 to 201 output tokens/s. [Geiping et al.](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) |

## Taxonomy

| Design choice | Questions covered in the reading list |
| --- | --- |
| <a name="architecture"></a>[Architecture](READING_LIST.md#architecture) | Which layers repeat? Which parameters are shared? What information passes between iterations? |
| <a name="training"></a>[Training](READING_LIST.md#training) | Which depths does the model see during training? Which states receive supervision, and how far do gradients propagate? |
| <a name="inference"></a>[Inference](READING_LIST.md#inference) | Which tokens or sequences receive another iteration? When does an exit save computation, and how does it affect caching and batching? |

[View the full taxonomy (PDF)](assets/taxonomy.pdf) · [Browse the annotated reading list](READING_LIST.md) · [Download the bibliography (.bib)](references.bib)

## Theoretical results

Appendix D distinguishes what a shared block can compute with constructed weights from what it can learn through optimization. It covers function approximation, iterative algorithms, and learning guarantees, with the depth, precision, and workspace assumptions for each result. [Read Appendix D](https://arxiv.org/html/2611.35712v1#A4)

## Citation

```bibtex
@misc{le2026loopedtransformersdoesrecurrence,
  title={Looped Transformers: When Does Recurrence Pay Off?},
  author={Minh Le and Truong Giang Doan and Bao-Ngoc Dao and
            Minh Chu Xuan and Binh Anh Nguyen and Pham Chau Long and
            Huy Huu Nguyen and Quyen Tran and Quan Dao and
            Yong Liu and Dimitris N. Metaxas and Jieyang Chen and
            Yingyan Celine Lin and Linh Ngo Van},
  year={2026},
  eprint={2611.35712},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2611.35712},
}
```
