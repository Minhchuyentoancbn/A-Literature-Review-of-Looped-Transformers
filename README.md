# Looped Transformers: Architecture, Training, and Inference

This literature collection accompanies our paper [*Looped Transformers: Architecture, Training, and Inference*](https://arxiv.org/abs/2611.35712).

A looped Transformer reuses a layer or block to update hidden states along network depth. We organize research on these models by **architecture**, **training**, and **inference**. The collection also covers theoretical foundations, empirical findings, and practical considerations such as memory use and inference latency.

We aim to keep the collection current as the field evolves. We welcome contributions and suggestions for additional papers through [GitHub issues](https://github.com/ngocdaobao/Awesome-Looped-Transformers/issues) and pull requests.

**Paper authors**

Minh Le, Truong Giang Doan, Bao-Ngoc Dao, Minh Chu Xuan, Binh Anh Nguyen, Pham Chau Long, Huy Huu Nguyen, Quyen Tran, Quan Dao, Yong Liu, Dimitris N. Metaxas, Jieyang Chen, Yingyan (Celine) Lin, and Linh Ngo Van. The first seven authors contributed equally.

[Cite this paper](#citation) · [All 109 cited works](REFERENCES.md) · [BibTeX](references.bib) · [Taxonomy](#taxonomy) · [Evidence and deployment](#evidence-and-deployment) · [Theory](#theoretical-results)

## Taxonomy

[![Figure 1. Design choices for looped Transformers, organized by architecture, training, and inference.](assets/taxonomy.png)](assets/taxonomy.pdf)

Each branch of Figure 1 identifies a design choice. A model can appear in several branches. The links below lead to papers on each choice and to related mechanisms discussed in the appendices.

| Design axis | Browse the reading list |
| --- | --- |
| [Architecture](#architecture) | [Recurrence structure](#recurrence-structure) · [Parameter sharing](#parameter-sharing) · [Recurrent state](#state-and-information-flow) |
| [Training](#training) | [Initialization](#parameter-initialization-and-adaptation) · [Training depth](#training-depth-exposure) · [Supervision](#supervision-and-objectives) · [Gradient flow](#gradients-and-stability) |
| [Inference](#inference) | [Depth allocation](#budgets-and-allocation) · [Stopping and readout](#stopping-and-routing) · [Caching and execution](#attention-context-and-execution) |

## Evidence and deployment

The two deployment examples in §6 illustrate how the choice of budget changes the comparison.

| Deployment question | What the reported comparison shows |
| --- | --- |
| What does recurrence buy under a 125M-parameter budget? | MobileLLM-LS applies each layer twice. Compared with untied MobileLLM at the same parameter count, average commonsense accuracy rises from 46.3% to 47.0%. On an iPhone 13, mean FP16 execution time rises from 15.6 to 16.0 ms. [Liu et al.](https://proceedings.mlr.press/v235/liu24ce.html) |
| Which Huginn depth meets a 64% normalized HellaSwag accuracy target? | Of 8, 16, and 32 iterations, 16 is the shallowest that qualifies (64.67%). At 32 iterations accuracy reaches 65.21%. In a separate generation benchmark on an RTX 6000 Ada, throughput falls from 380 to 201 output tokens/s between those two depths. [Geiping et al.](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) |

With 24 executed layers and 250B training tokens in both models, a 12-layer block applied twice improves average math accuracy from 29.3% to 34.3% over an untied model, while validation perplexity rises from 7.40 to 7.90. [Saunshi et al.](https://proceedings.iclr.cc/paper_files/paper/2025/file/2676109d49d1eb26d6bc584a8f556305-Paper-Conference.pdf)

## Theoretical results

Appendix D distinguishes parameters constructed to solve a task from parameters learned under a specified training procedure. Starting points include [Xu and Sato](https://proceedings.mlr.press/v267/xu25x.html) on fixed-length function approximation, [Giannou et al.](https://proceedings.mlr.press/v202/giannou23a.html) on programmable computation, and [Gatmiry et al.](https://proceedings.mlr.press/v235/gatmiry24b.html) on learning multi-step gradient descent in context. Each result has its own assumptions about depth, width, precision, workspace, or training data.

## Architecture

> Architecture specifies the repeated computation, its parameter-sharing scheme, and the state passed between iterations. Together, these choices determine what each recurrent update can do.

### Recurrence Structure

> The repeated unit, its placement, and its execution order define the recurrence structure. Coupled modules can update at different frequencies.

#### Repeated unit

> Each recurrence reapplies either a single Transformer layer or a block of distinct layers, so equal loop counts can represent different effective depths.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Inner Thinking Transformer: Leveraging Dynamic Depth Scaling to Foster Adaptive Internal Thinking](https://aclanthology.org/2025.acl-long.1369/) | 2025 | ACL |
| [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf) | 2025 | ICLR |
| [RingFormer: Rethinking Recurrent Transformer with Adaptive Level Signals](https://aclanthology.org/2025.findings-emnlp.1182/) | 2025 | EMNLP |
| [MoEUT: Mixture-of-Experts Universal Transformers](https://proceedings.neurips.cc/paper_files/paper/2024/file/321387ba926b8e58d3591c0aeb52ffc2-Paper-Conference.pdf) | 2024 | NeurIPS |
| [Looped Transformers as Programmable Computers](https://proceedings.mlr.press/v202/giannou23a.html) | 2023 | ICML |
| [Recurrent multiple shared layers in Depth for Neural Machine Translation](https://arxiv.org/abs/2108.10417) | 2021 | arXiv |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/pdf?id=H1eA7AEtvS) | 2020 | ICLR |
| [Recurrent stacking of layers for compact neural machine translation models](https://ojs.aaai.org/index.php/AAAI/article/view/4590) | 2019 | AAAI |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |
| [MobileLLM: optimizing sub-billion parameter language models for on-device use cases](https://proceedings.mlr.press/v235/liu24ce.html) | 2024 | ICML |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) | 2026 | arXiv |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |

#### Placement and order

> Recurrence can span most of the network or sit within an internal core; shared layers can follow sequential, cyclic, or reversed-cyclic reuse orders. Parallel loop architectures modify cross-loop dependencies to allow overlapping computation.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling](https://arxiv.org/abs/2606.18023) | 2026 | arXiv |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [Encode, Think, Decode: Scaling test-time reasoning with recursive latent thoughts](https://arxiv.org/abs/2510.07358) | 2025 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Parallel Loop Transformer for Efficient Test-Time Computation Scaling](https://arxiv.org/abs/2510.24824) | 2025 | arXiv |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Lessons on Parameter Sharing across Layers in Transformers](https://aclanthology.org/2023.sustainlp-1.5.pdf) | 2023 | SustaiNLP |
| [Subformer: Exploring Weight Sharing for Parameter Efficiency in Generative Transformers](https://aclanthology.org/2021.findings-emnlp.344.pdf) | 2021 | EMNLP |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/pdf?id=H1eA7AEtvS) | 2020 | ICLR |

#### Coupled recurrence

> Hierarchical Reasoning Model (HRM) and HRM-Text couple low-level and high-level modules with separate states, performing multiple low-level updates for each high-level update.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734) | 2026 | arXiv |
| [HRM-Text: Efficient Pretraining Beyond Scaling](https://arxiv.org/pdf/2605.20613) | 2026 | arXiv |

### Parameter Sharing

> Sharing is characterized by the components that reuse parameters and any additions specific to individual iterations or auxiliary controllers.

#### Sharing scope

> Attention parameters, feed-forward parameters, or both can be shared across recurrent applications.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [MoEUT: Mixture-of-Experts Universal Transformers](https://proceedings.neurips.cc/paper_files/paper/2024/file/321387ba926b8e58d3591c0aeb52ffc2-Paper-Conference.pdf) | 2024 | NeurIPS |
| [Subformer: Exploring Weight Sharing for Parameter Efficiency in Generative Transformers](https://aclanthology.org/2021.findings-emnlp.344.pdf) | 2021 | EMNLP |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/pdf?id=H1eA7AEtvS) | 2020 | ICLR |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |
| [MobileLLM: optimizing sub-billion parameter language models for on-device use cases](https://proceedings.mlr.press/v235/liu24ce.html) | 2024 | ICML |
| [Recurrent stacking of layers for compact neural machine translation models](https://ojs.aaai.org/index.php/AAAI/article/view/4590) | 2019 | AAAI |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |

#### Iteration-specific parameters

> A shared core can be augmented with depth-specific low-rank corrections, learned iteration signals, hyper-connections, or recursion-specific routing parameters.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) | 2026 | arXiv |
| [MeSH: Memory-as-State-Highways for Recursive Transformers](https://proceedings.iclr.cc/paper_files/paper/2026/file/ef12378d988ef4dac37b200d1906056a-Paper-Conference.pdf) | 2026 | ICLR |
| [Inner Thinking Transformer: Leveraging Dynamic Depth Scaling to Foster Adaptive Internal Thinking](https://aclanthology.org/2025.acl-long.1369/) | 2025 | ACL |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf) | 2025 | ICLR |
| [RingFormer: Rethinking Recurrent Transformer with Adaptive Level Signals](https://aclanthology.org/2025.findings-emnlp.1182/) | 2025 | EMNLP |

#### Iteration conditioning and expert selection

> Timestep or level signals, progress and step-size conditioning, and changing expert selections allow a shared core to perform different computations at successive depths.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://openreview.net/pdf?id=RzYXb5YWBs) | 2026 | ICLR |
| [On Expressive Power of Looped Transformers: Theoretical Analysis and Enhancement via Timestep Encoding](https://proceedings.mlr.press/v267/xu25x.html) | 2025 | ICML |
| [RingFormer: Rethinking Recurrent Transformer with Adaptive Level Signals](https://aclanthology.org/2025.findings-emnlp.1182/) | 2025 | EMNLP |
| [MoEUT: Mixture-of-Experts Universal Transformers](https://proceedings.neurips.cc/paper_files/paper/2024/file/321387ba926b8e58d3591c0aeb52ffc2-Paper-Conference.pdf) | 2024 | NeurIPS |
| [Sparse Universal Transformer](https://aclanthology.org/2023.emnlp-main.12/) | 2023 | EMNLP |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |

### State and Information Flow

> The recurrent transition depends on how states are initialized, how input remains available, and what information is carried between updates.

#### Input access

> Input representations can initialize the recurrent state once or remain available through persistent conditioning at every update.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Looped Transformers are Better at Learning Learning Algorithms](https://proceedings.iclr.cc/paper_files/paper/2024/file/b8402301e7f06bdc97a31bfaa653dc32-Paper-Conference.pdf) | 2024 | ICLR |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/pdf?id=H1eA7AEtvS) | 2020 | ICLR |

#### Updates and feedback

> Gates, routing weights, and constrained state mixing control recurrent updates. DiscoLoop feeds probability-weighted token embeddings into the evolving hidden state, while PonderLM accumulates them in the input representation supplied to subsequent model calls.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning](https://arxiv.org/pdf/2607.00341) | 2026 | arXiv |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [PonderLM: Pretraining Language Models to Ponder in Continuous Space](https://proceedings.iclr.cc/paper_files/paper/2026/file/94572a66c6b0710c5263f15d8ef6b463-Paper-Conference.pdf) | 2026 | ICLR |
| [Inner Thinking Transformer: Leveraging Dynamic Depth Scaling to Foster Adaptive Internal Thinking](https://aclanthology.org/2025.acl-long.1369/) | 2025 | ACL |
| [Investigating Recurrent Transformers with Dynamic Halt](https://arxiv.org/pdf/2402.00976) | 2025 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |

#### State organization

> Recurrent state can use a memory buffer, parallel residual streams, or representations at multiple sequence resolutions to carry information between updates.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) | 2026 | arXiv |
| [MeSH: Memory-as-State-Highways for Recursive Transformers](https://proceedings.iclr.cc/paper_files/paper/2026/file/ef12378d988ef4dac37b200d1906056a-Paper-Conference.pdf) | 2026 | ICLR |
| [SpiralFormer: Looped Transformers Can Learn Hierarchical Dependencies via Multi-Resolution Recursion](https://arxiv.org/pdf/2602.11698) | 2026 | arXiv |
| [From Chain-of-Thought to Loops: Non-Autoregressive Latent Reasoning via Looped Transformers](https://arxiv.org/abs/2610.11472) | 2026 | arXiv |

## Training

> Training determines how repeated computation becomes useful through initialization, depth exposure, supervision, and optimization. Forward depth, supervised iterations, and the gradient horizon are separate choices.

### Parameter Initialization and Adaptation

> Recurrent models can be trained from scratch or constructed from pretrained models, with different costs for pretraining, adaptation, and inference.

#### From scratch

> Shared recurrent computation is learned from the beginning of model training.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |

#### Retrofitting

> Pretrained layers are converted into recurrent computation, with options for further training or reuse of frozen parameters.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [Training-Free Looped Transformers](https://arxiv.org/pdf/2605.23872) | 2026 | arXiv |
| [Encode, Think, Decode: Scaling test-time reasoning with recursive latent thoughts](https://arxiv.org/abs/2510.07358) | 2025 | arXiv |
| [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf) | 2025 | ICLR |
| [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://openreview.net/pdf?id=Oq3Xblt0x1) | 2025 | NeurIPS Efficient Reasoning Workshop |

### Training-Depth Exposure

> The depths executed during training provide the reference for evaluating generalization; depth extrapolation requires exceeding the maximum depth actually encountered.

#### Forward depth

> Training can execute a fixed recurrence count, sample depths, or route tokens under depth and capacity constraints. In RL-Halting, training unrolls to a depth cap to construct a stopping distribution, while the prediction loss is evaluated at a sampled exit.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](https://arxiv.org/abs/2604.21106) | 2026 | arXiv |
| [HRM-Text: Efficient Pretraining Beyond Scaling](https://arxiv.org/pdf/2605.20613) | 2026 | arXiv |
| [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://openreview.net/pdf?id=RzYXb5YWBs) | 2026 | ICLR |
| [LoopMTP: A looped transformer guided by latent multi-token prediction](https://arxiv.org/pdf/2608.03624) | 2026 | arXiv |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Encode, Think, Decode: Scaling test-time reasoning with recursive latent thoughts](https://arxiv.org/abs/2510.07358) | 2025 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/forum?id=H1eA7AEtvS) | 2020 | ICLR |
| [MobileLLM: optimizing sub-billion parameter language models for on-device use cases](https://proceedings.mlr.press/v235/liu24ce.html) | 2024 | ICML |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) | 2026 | arXiv |
| [Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers](https://openreview.net/forum?id=8fz7WRThKL) | 2026 | COLM |

#### Depth variation

> Recurrence counts or their sampling distributions can follow a training schedule. Task-derived counts can also assign different depths to individual examples.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Enhancing Auto-regressive Chain-of-Thought through Loop-Aligned Reasoning](https://aclanthology.org/2026.eacl-long.97.pdf) | 2026 | EACL |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Looped Transformers for Length Generalization](https://proceedings.iclr.cc/paper_files/paper/2025/file/25cc3adf8c85f7c70989cb8a97a691a7-Paper-Conference.pdf) | 2025 | ICLR |
| [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://openreview.net/pdf?id=Oq3Xblt0x1) | 2025 | NeurIPS Efficient Reasoning Workshop |
| [Looped Transformers are Better at Learning Learning Algorithms](https://proceedings.iclr.cc/paper_files/paper/2024/file/b8402301e7f06bdc97a31bfaa653dc32-Paper-Conference.pdf) | 2024 | ICLR |

### Supervision and Objectives

> Training objectives specify which recurrent states receive prediction losses, what they should predict, and how computation allocation is encouraged.

#### Prediction losses

> Prediction losses can supervise the final iteration, a selected window, multiple intermediate predictions, or supervision-segment boundaries. Weights can be fixed or derived from learned exit probabilities; RL-Halting evaluates the task loss at a sampled exit.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [HRM-Text: Efficient Pretraining Beyond Scaling](https://arxiv.org/pdf/2605.20613) | 2026 | arXiv |
| [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://openreview.net/pdf?id=RzYXb5YWBs) | 2026 | ICLR |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/pdf/2510.04871) | 2025 | arXiv |
| [Looped Transformers for Length Generalization](https://proceedings.iclr.cc/paper_files/paper/2025/file/25cc3adf8c85f7c70989cb8a97a691a7-Paper-Conference.pdf) | 2025 | ICLR |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf) | 2025 | ICLR |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://openreview.net/pdf?id=Oq3Xblt0x1) | 2025 | NeurIPS Efficient Reasoning Workshop |
| [Looped Transformers are Better at Learning Learning Algorithms](https://proceedings.iclr.cc/paper_files/paper/2024/file/b8402301e7f06bdc97a31bfaa653dc32-Paper-Conference.pdf) | 2024 | ICLR |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/forum?id=H1eA7AEtvS) | 2020 | ICLR |
| [MobileLLM: optimizing sub-billion parameter language models for on-device use cases](https://proceedings.mlr.press/v235/liu24ce.html) | 2024 | ICML |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [Enhancing Auto-regressive Chain-of-Thought through Loop-Aligned Reasoning](https://aclanthology.org/2026.eacl-long.97/) | 2026 | EACL |
| [LoopMTP: A looped transformer guided by latent multi-token prediction](https://arxiv.org/abs/2608.03624) | 2026 | arXiv |

#### Target alignment

> Structured targets can align reasoning steps with recurrent iterations or with latent sequence positions after recurrence.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers](https://arxiv.org/pdf/2606.31779) | 2026 | arXiv |
| [Enhancing Auto-regressive Chain-of-Thought through Loop-Aligned Reasoning](https://aclanthology.org/2026.eacl-long.97.pdf) | 2026 | EACL |
| [LoopMTP: A looped transformer guided by latent multi-token prediction](https://arxiv.org/pdf/2608.03624) | 2026 | arXiv |

#### Loss after state aggregation

> Intermediate states or predictions can be combined before applying a main prediction loss, with auxiliary supervision of individual states in some designs.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [LoopMTP: A looped transformer guided by latent multi-token prediction](https://arxiv.org/pdf/2608.03624) | 2026 | arXiv |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |

#### Allocation objectives

> Ponder costs and exit-distribution regularization shape learned computation budgets. Routing objectives supervise causal token assignments and balance capacity across depths.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |

#### Reinforcement objectives

> Policy-gradient objectives can train stopping decisions, while reinforcement learning over recurrent latent trajectories can reward useful intermediate computation and final outputs.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Prioritize the Process, Not Just the Outcome: Rewarding Latent Thought Trajectories Improves Reasoning in Looped Language Models](https://openreview.net/forum?id=cPAgJwcn3h) | 2026 | ICML |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [LoopRPT: Reinforcement Pre-Training for Looped Language Models](https://arxiv.org/abs/2603.19714) | 2026 | arXiv |

### Gradients and Stability

> Loss placement, gradient propagation, and activation storage shape optimization in different ways, alongside the stability of recurrent states and exit gates.

#### Gradient paths

> Truncated backpropagation limits the recurrent dependencies that receive gradients. TRM-Att, the Transformer variant of Less is More, retains gradients through the final complete recursion of each supervision segment and detaches states between segments. LoopFormer also uses stop-gradient consistency targets between trajectory endpoints.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [HRM-Text: Efficient Pretraining Beyond Scaling](https://arxiv.org/pdf/2605.20613) | 2026 | arXiv |
| [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://openreview.net/pdf?id=RzYXb5YWBs) | 2026 | ICLR |
| [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/pdf/2510.04871) | 2025 | arXiv |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://openreview.net/pdf?id=Oq3Xblt0x1) | 2025 | NeurIPS Efficient Reasoning Workshop |
| [Looped Transformers are Better at Learning Learning Algorithms](https://proceedings.iclr.cc/paper_files/paper/2024/file/b8402301e7f06bdc97a31bfaa653dc32-Paper-Conference.pdf) | 2024 | ICLR |

#### Activation storage

> Activation checkpointing reduces memory use by recomputing intermediate activations while preserving gradient propagation through the retained graph.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |

#### Stability

> DeepLoop studies how gradients from repeated applications of a shared block accumulate. Fixed-Point Reasoners use damped updates and study convergence under a contraction condition. Other recipes address state norms and premature halting.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [DeepLoop: Depth Scaling for Looped Transformers](https://arxiv.org/abs/2607.13491) | 2026 | arXiv |
| [Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers](https://arxiv.org/abs/2606.18206) | 2026 | arXiv |

## Inference

> Inference determines how much recurrent computation to execute, where to allocate it, and how to support it with attention, caching, and scheduling. Selecting an early prediction saves computation only when later updates are skipped.

### Budgets and Allocation

> A budget sets the available recurrent computation, while allocation determines how that computation is distributed across sequences or tokens.

#### Specified budget

> A recurrence budget can be set globally or per request. LoopFormer conditions updates on progress and step size to adapt its trajectory to that budget; some fixed-loop studies instead train separate configurations for each loop count.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling](https://arxiv.org/abs/2606.18023) | 2026 | arXiv |
| [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://openreview.net/pdf?id=RzYXb5YWBs) | 2026 | ICLR |
| [Encode, Think, Decode: Scaling test-time reasoning with recursive latent thoughts](https://arxiv.org/abs/2510.07358) | 2025 | arXiv |
| [Looped Transformers for Length Generalization](https://proceedings.iclr.cc/paper_files/paper/2025/file/25cc3adf8c85f7c70989cb8a97a691a7-Paper-Conference.pdf) | 2025 | ICLR |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://openreview.net/forum?id=H1eA7AEtvS) | 2020 | ICLR |
| [MobileLLM: optimizing sub-billion parameter language models for on-device use cases](https://proceedings.mlr.press/v235/liu24ce.html) | 2024 | ICML |

#### Adaptive allocation

> Computation can vary across whole sequences or individual tokens according to the input and intermediate states.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Think Harder Where It Matters: Item-Level Adaptive Recursion for Sequential Recommendation](https://arxiv.org/abs/2610.30128) | 2026 | arXiv |
| [LEV: Thinking Fast and Deep with Looped Decision Models](https://arxiv.org/abs/2610.20951) | 2026 | arXiv |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Inner Thinking Transformer: Leveraging Dynamic Depth Scaling to Foster Adaptive Internal Thinking](https://aclanthology.org/2025.acl-long.1369/) | 2025 | ACL |
| [Investigating Recurrent Transformers with Dynamic Halt](https://arxiv.org/pdf/2402.00976) | 2025 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |
| [Sparse Universal Transformer](https://aclanthology.org/2023.emnlp-main.12/) | 2023 | EMNLP |

### Stopping and Routing

> Learned controllers, routing policies, and post-hoc criteria determine whether further updates are executed and which states supply predictions.

#### Learned halting

> Learned controllers can accumulate token-wise halting scores, construct exit distributions, or make sequence-level stopping decisions. PALBERT and Ouro use Q-exit to select the first iteration whose cumulative exit probability reaches a threshold. In the released Ouro implementation studied by Vendrell et al., the decoder still executes the remaining iterations. The Less is More entry refers to the TRM-Att configuration.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Think Harder Where It Matters: Item-Level Adaptive Recursion for Sequential Recommendation](https://arxiv.org/abs/2610.30128) | 2026 | arXiv |
| [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/pdf/2610.00673) | 2026 | arXiv |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Investigating Recurrent Transformers with Dynamic Halt](https://arxiv.org/pdf/2402.00976) | 2025 | arXiv |
| [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/pdf/2510.04871) | 2025 | arXiv |
| [PALBERT: Teaching ALBERT to Ponder](https://proceedings.neurips.cc/paper_files/paper/2022/file/5a9c1af5f76da0bd37903b6f23e96c74-Paper-Conference.pdf) | 2022 | NeurIPS |
| [Universal Transformers](https://openreview.net/pdf?id=HyzdRiR9Y7) | 2019 | ICLR |
| [Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models](https://arxiv.org/abs/2605.07721) | 2026 | arXiv |

#### Routing

> MoR token-choice policies assign depth in advance, while expert-choice policies select tokens for further updates at successive recurrences. ITT adaptively routes tokens for additional computation within designated layers.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Inner Thinking Transformer: Leveraging Dynamic Depth Scaling to Foster Adaptive Internal Thinking](https://aclanthology.org/2025.acl-long.1369/) | 2025 | ACL |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |

<a name="post-hoc-stopping"></a>

#### Online stopping criteria

> Huginn can stop when consecutive predictions change little. PABEE on ALBERT exits after consecutive classifiers agree for a specified number of steps. Both rules can be evaluated while the model is running.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |
| [BERT Loses Patience: Fast and Robust Inference with Early Exit](https://proceedings.neurips.cc/paper_files/paper/2020/file/d4dd111a4fd973394238aca5c05bebe3-Paper.pdf) | 2020 | NeurIPS |
| [Sparse Universal Transformer](https://aclanthology.org/2023.emnlp-main.12/) | 2023 | EMNLP |
| [Two-Scale Latent Dynamics for Recurrent-Depth Transformers](https://arxiv.org/abs/2509.23314) | 2025 | arXiv |

#### Output selection and halting diagnostics

> Confidence-based selection can choose a prediction after executing a bounded trajectory. Oracle selection across iterations helps diagnose the potential of intermediate outputs, while a learned policy can select outputs during execution. Computation savings require skipping subsequent updates.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Think Harder Where It Matters: Item-Level Adaptive Recursion for Sequential Recommendation](https://arxiv.org/abs/2610.30128) | 2026 | arXiv |
| [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://openreview.net/forum?id=xExWu1Bhuw) | 2026 | AdaptFM |
| [Looped Transformers for Length Generalization](https://proceedings.iclr.cc/paper_files/paper/2025/file/25cc3adf8c85f7c70989cb8a97a691a7-Paper-Conference.pdf) | 2025 | ICLR |

### Attention Context and Execution

> Tokens that stop updating may still provide attention context, so cache policies and execution schedules must support heterogeneous recurrence depths.

#### KV organization

> Attention can retain depth-specific key–value states or reuse cached states across recurrences; shared weights alone do not imply shared KVs.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models](https://arxiv.org/pdf/2605.07721) | 2026 | arXiv |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/pdf/2510.25741) | 2026 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf) | 2025 | NeurIPS |

#### KV transformations

> Gated aggregation and compressed representations reduce cache storage while changing how recurrent information is supplied to attention.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://arxiv.org/abs/2611.39694) | 2026 | arXiv |
| [Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers](https://arxiv.org/pdf/2607.15456) | 2026 | arXiv |
| [Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models](https://arxiv.org/pdf/2605.07721) | 2026 | arXiv |

#### Depth-wise batching

> DepthCharge groups ready applications of the shared core across recurrence indices. Its reported throughput measurements replay recorded exit decisions on an H100.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Not All Loops Cost the Same: Phase-Dependent Depth for Serving Looped Transformers](https://arxiv.org/abs/2611.07211) | 2026 | arXiv |
| [Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching](https://arxiv.org/pdf/2608.09444) | 2026 | arXiv |
| [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/file/8b08bbf8b420faa6eeb4020720582ec7-Paper-Conference.pdf) | 2025 | NeurIPS |
| [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf) | 2025 | ICLR |

#### Verified drafting

> Shallow recurrent states propose tokens that deeper computation verifies. Speculative decoding uses verification and correction to preserve the decoding distribution of the full-depth target model.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2611.24301) | 2026 | arXiv |
| [LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](https://arxiv.org/pdf/2609.17184) | 2026 | arXiv |

#### Parallel execution across loops

> Parallel Loop Transformer and LoopCoder-v2 overlap recurrent stages. Geiping et al. also study a sampler that generates a new token while refining earlier latent states.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling](https://arxiv.org/abs/2606.18023) | 2026 | arXiv |
| [Parallel Loop Transformer for Efficient Test-Time Computation Scaling](https://arxiv.org/abs/2510.24824) | 2025 | arXiv |
| [Efficient Parallel Samplers for Recurrent-Depth Models and Their Connection to Diffusion Language Models](https://arxiv.org/abs/2510.14961) | 2025 | arXiv |

## Further reading

An additional paper from the repository’s reading list examines how the choice of readout affects intermediate predictions.

| Paper Title | Year | Conference/Journal |
| --- | :---: | :---: |
| [Dense Supervision Is Not Enough: The Readout Blind Spot in Looped Language Models](https://arxiv.org/abs/2606.24898) | 2026 | arXiv |

## Citation

If you find this collection useful for your research, please consider citing our paper.

```bibtex
@article{le2026looped,
  title={Looped Transformers: Architecture, Training, and Inference},
  author={Le, Minh and Doan, Truong Giang and Dao, Bao-Ngoc and Xuan, Minh Chu and Nguyen, Binh Anh and Long, Pham Chau and Nguyen, Huy Huu and Tran, Quyen and Dao, Quan and Liu, Yong and others},
  journal={arXiv preprint arXiv:2611.35712},
  year={2026}
}
```
