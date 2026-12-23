# PathWarrant

**Question answering that checks whether it has enough evidence before it answers.**

[![CI](https://github.com/Abh-igyan/PathWarrant/actions/workflows/ci.yml/badge.svg)](https://github.com/Abh-igyan/PathWarrant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-0b7a5b.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-17252b.svg)

**[Live demo](https://abh-igyan.github.io/PathWarrant/)** (replays recorded results) · **[Demo video](https://abh-igyan.github.io/PathWarrant/demo.mp4)** (82 seconds)

![PathWarrant showing an evidence graph and its answer](docs/demo.png)

## The problem

Retrieval-augmented generation (RAG) usually answers whether or not it found what it needed. Multi-step questions make this worse. To answer *"Who sings Home Alone Tonight with the singer of I Don't Want This Night to End?"* you need two facts that sit in different documents. If one is missing, a typical system still returns a confident name.

In support, risk or compliance work, a confident wrong answer can cost more than "I don't know". PathWarrant builds the chain of evidence, scores how complete it is, and abstains when a link seems to be missing.

## How it works

```mermaid
flowchart LR
    Q[Question + passages] --> R[Fine-tuned ranker]
    Q --> G[Passage-entity graph]
    R --> P[Personalised PageRank]
    G --> P
    P --> E[Evidence path: 4 linked passages]
    E --> V[Fine-tuned verifier]
    E --> A[Fine-tuned reader]
    V --> D{Confident enough?}
    D -- yes --> A2[Answer + source]
    D -- no --> N[Abstain]
    A --> A2
```

1. **Rank.** A small cross-encoder scores each passage against the question.
2. **Connect.** Passages that mention the same people, places or works are linked in a graph. PageRank then spreads relevance along those links, so a passage can be found even if it shares no words with the question.
3. **Verify.** A second cross-encoder reads the evidence path. A logistic model combines its score with ranker and graph signals into one calibrated probability.
4. **Answer or abstain.** Above the threshold, a reader copies the answer from the evidence. It cannot output text that is not in the passages.

All three models are PyTorch / Hugging Face transformers: two MiniLM models for ranking and reading, and a DeBERTa-v3-base verifier. They were trained on one Kaggle T4 GPU and run on a laptop CPU, with no API key.

## Results

Tested on 1,792 questions from the [MuSiQue](https://github.com/StonyBrookNLP/musique) dev set. Each appears twice with identical wording: once answerable, once with needed evidence removed. Reading the question alone therefore gives no hint. Brackets are 95% bootstrap intervals, resampled by question.

**Finding the evidence** (share of needed passages in the top 4 of about 20)

| Method | Recall@4 |
|---|---|
| BM25 | 0.505 [0.493, 0.518] |
| BM25 + graph | 0.560 [0.547, 0.573] |
| Pretrained ranker | 0.617 [0.605, 0.630] |
| Fine-tuned ranker | 0.818 [0.807, 0.829] |
| Fine-tuned ranker + graph | **0.820** [0.809, 0.831] |

**Deciding whether to answer** (AUROC, 0.5 is guessing)

| Signal | AUROC |
|---|---|
| Top ranker score | 0.669 [0.658, 0.679] |
| All ranker scores | 0.724 [0.712, 0.736] |
| Ranker + graph signals | 0.769 [0.757, 0.781] |
| Verifier alone | 0.856 [0.844, 0.867] |
| Verifier + ranker + graph | **0.868** [0.858, 0.879] |

At its threshold the full system answers 79.8% of answerable questions and 22.2% of unanswerable ones. It gives the answerable version of a question the higher confidence in 91.0% of pairs, and its calibration error (ECE) is 0.052.

**Final answers** (exact match, 250 sampled answerable questions)

| Reader | Exact match |
|---|---|
| Off-the-shelf | 0.208 [0.164, 0.260] |
| Fine-tuned on evidence paths | **0.436** [0.380, 0.496] |

### What more data and a bigger verifier changed

All three were scored on the same 1,792 test questions. The DeBERTa verifier was chosen over the small one by its AUROC on calibration questions.

| Trained with | Recall@4 | AUROC | Exact match |
|---|---|---|---|
| A fifth of the train file, MiniLM verifier | 0.768 | 0.777 | 0.288 |
| Full train file, MiniLM verifier | 0.820 | 0.836 | 0.436 |
| Full train file, DeBERTa verifier | 0.820 | **0.868** | 0.436 |

### What the graph adds

| Added to | Metric | Gain |
|---|---|---|
| BM25 | recall@4 | +0.055 [0.045, 0.064] |
| Fine-tuned ranker | recall@4 | +0.002 [-0.004, 0.008] |
| Ranker scores | answerability AUROC | +0.045 [0.038, 0.052] |

The graph helps a weak retriever find evidence, but not a well-trained one: with the ranker trained on a fifth of the data it still added a few points, and with the full data that gain is gone. Its signals do still help decide whether to answer when only ranker scores are available. Once the verifier is in, most of the decision comes from the verifier.

## Limitations

- **It still makes mistakes.** About one unanswerable question in five gets an answer, and one answerable question in five is refused.
- **Final answers are the weakest part.** Most are still not an exact match, and the reader sometimes copies a whole clause. The gate judges whether evidence is complete, not whether the extracted answer is right.
- **The threshold needs examples like the ones it will face.** It is set on 625 dev questions that are not in the test set. A threshold chosen on train questions let about 30% of unanswerable test questions through.
- **Those 625 questions are not fresh.** Earlier versions were scored on them while the project was being built, which is why they now only set the threshold.
- **Possible overlap in the base reader.** It was pretrained on SQuAD 2.0, one of the sources MuSiQue was composed from. This affects both readers' scores, not the retrieval or gate results.
- **Small search space.** Each question comes with about 20 candidate passages, not a full document store.
- **Simple entity linking.** Entities are capitalised phrases and titles, so aliases such as "USA" and "United States" are not merged.

## Run it

```bash
git clone https://github.com/Abh-igyan/PathWarrant && cd PathWarrant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

**Look at saved examples** (no training needed):

```bash
python -m http.server 8000 --directory web
```

**Train the models.** You need a GPU: training took about an hour on a single Kaggle T4. Install the CUDA build of PyTorch there, and use a bash shell.

```bash
mkdir -p data/raw
URL=https://huggingface.co/datasets/bdsaglam/musique/resolve/main
curl -L $URL/musique_full_v1.0_dev.jsonl -o data/raw/dev.jsonl
curl -L $URL/musique_full_v1.0_train.jsonl -o data/raw/train.jsonl

python scripts/train.py            # ranker and verifier
python scripts/evaluate.py         # choose settings and threshold, then test
python scripts/compare.py          # what each part adds
python scripts/train_reader.py
python scripts/answer_quality.py
python scripts/answer_quality.py base
python scripts/build_demo.py
```

**Run the live demo.** With the trained `models/` folder in place, a CPU is enough. On a Ryzen 3 5300U each question takes about 1.5 seconds and the models need roughly 1.5 GB of RAM. The weights are not included in this repository.

```bash
uvicorn pathwarrant.server:app     # http://127.0.0.1:8000
```

In the live demo you can remove any passage and watch the decision change.

## Avoiding leakage

- Both versions of a question always stay in the same split.
- The verifier trains on questions the ranker never saw, so it does not learn from unrealistically good scores.
- The graph setting and probability calibration are chosen on a calibration split, and the threshold on dev questions outside the test set.

## Layout

| Path | Contents |
|---|---|
| `src/pathwarrant/` | Graph, evidence selection, models, calibration, statistics, API |
| `scripts/` | Training, evaluation and demo building |
| `web/` | Demo page, plain HTML, CSS and JavaScript |
| `results/` | Saved metrics |
| `tests/` | Unit and API tests |

## Credits and licences

The code is under the [MIT License](LICENSE). The passages and questions in `web/examples.json` come from **MuSiQue** (Trivedi et al., TACL 2022), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Base models: [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) and [minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2). The graph retrieval idea follows [HippoRAG](https://arxiv.org/abs/2405.14831).
