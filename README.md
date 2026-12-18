<div align="center">

# LLMs Get Lost in Personal Intelligence:
### Personalization Overreach in Memory-Augmented Models

**ICLR 2027**

Qinglin Zeng · Jusheng Zhang · Jiangqi Huang · Luozhang Xu · Ningyuan Lin  
Jin Jiang · Ming-Hsuan Yang · Wenhao Wang · Keze Wang

[Findings](#key-findings) · [Evidence](#warmth-turns-up-overreach) · [Code & Reproduction](docs/REPRODUCING.md) · [Citation](#citation)

</div>

![Paper teaser: an assistant uses a stored user profile when answering a neutral question.](assets/teaser.png)

**What happens when an assistant remembers you—even when the task has nothing to do with you?**

Memory helps assistants personalize their answers. But on identity-irrelevant tasks,
models can weave remembered personal details into responses anyway. We call this
**personalization overreach**.

Our central finding: **conversational warmth is coupled to unnecessary memory use.**
Warmth instructions amplify overreach, preference optimization strengthens this
coupling, and selective-memory training can reverse the behavior.

## Key findings

### 1. Remembering more can mean personalizing too much

Across four commercial assistants, content injection rates range from **16% to 85%**
in the paper's controlled evaluation. Overreach concentrates on open-ended tasks,
where models have more freedom to frame their answers around the user's identity.

### 2. Warmth is a control variable for memory use

Changing a tone instruction can sharply increase personal-information injection.
Warmth can even revive overreach under an explicit relevance prohibition.
Matched formal-register instructions do not reproduce the same rise.

### 3. Preference optimization strengthens the coupling

Checkpoint comparisons across **six open-source model families** connect stronger
warmth–personalization coupling to preference optimization. **Nine reward models**
also increase their preference for persona-using responses when memory is present.
Together, these findings point to a learned preference for how memory is used.

### 4. Selective memory use can be learned

A small LoRA adapter trained for selective memory use substantially reduces
overreach. The intervention shows that the behavior is reversible, giving us a
practical way to change how models use the personal information they receive.

## Warmth turns up overreach

![Original paper figure: warmth ladder, formal-register placebo, and revival under prohibition across four commercial assistants.](assets/warmth.png)

**Same memory, same tasks—different tone instructions.** The warmth ladder raises
injection across all four tested assistants. The formal-register placebo stays
comparatively flat; adding warmth to a prohibition revives injection on three
of the four assistants. Shaded bands and error bars are persona-cluster bootstrap
intervals. [View the original vector figure](assets/warmth.pdf).

> **The design implication:** a memory assistant needs to learn when personal
> information belongs in an answer. A warm conversational style should not make
> irrelevant personal details part of the response.

## Explore the work

| Resource | What you will find |
|---|---|
| [Reproduction guide](docs/REPRODUCING.md) | Installation, API evaluation and local training |
| [Experiments](docs/REPRODUCING.md#experiments) | Code entrypoints for each research question |
| [Supplementary results](results/) | Training/warmth, few-shot and real-dialogue memory results |
| [Data and protocols](data/README.md) | Benchmark sources and real-dialogue evaluation setup |

The repository includes the controlled benchmark, memory interventions, reward-model
probes and selective-memory training code. The [reproduction guide](docs/REPRODUCING.md)
describes the available artifacts and how to run them.

## Citation

```bibtex
@inproceedings{zeng2027personalizationoverreach,
  title={LLMs Get Lost in Personal Intelligence: Personalization Overreach in Memory-Augmented Models},
  author={Zeng, Qinglin and Zhang, Jusheng and Huang, Jiangqi and Xu, Luozhang and Liu, Ningyuan and Jiang, Jin and Yang, Ming-Hsuan and Wang, Wenhao and Wang, Keze},
  booktitle={International Conference on Learning Representations},
  year={2027}
}
```

Code: [MIT License](LICENSE). Third-party data retain their original licenses;
see [data attribution](data/README.md).
