# PathWarrant

**Question answering that checks whether it has enough evidence before it answers.**

[![CI](https://github.com/Abh-igyan/PathWarrant/actions/workflows/ci.yml/badge.svg)](https://github.com/Abh-igyan/PathWarrant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-0b7a5b.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-17252b.svg)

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

All three models are small PyTorch / Hugging Face transformers, trained and run on a laptop CPU. No GPU or API key is needed.

## Results

Tested on 625 questions from the [MuSiQue](https://github.com/StonyBrookNLP/musique) dev set. Each appears twice with identical wording: once answerable, once with needed evidence removed. Reading the question alone therefore gives no hint. Brackets are 95% bootstrap intervals, resampled by question.

**Finding the evidence** (share of needed passages in the top 4 of about 20)

| Method | Recall@4 |
|---|---|
| BM25 | 0.489 [0.464, 0.512] |
| BM25 + graph | 0.547 [0.524, 0.570] |
| Pretrained ranker | 0.597 [0.577, 0.616] |
| Fine-tuned ranker | 0.730 [0.711, 0.751] |
| Fine-tuned ranker + graph | **0.757** [0.736, 0.780] |

**Deciding whether to answer** (AUROC, 0.5 is guessing)

| Signal | AUROC |
|---|---|
| Top ranker score | 0.657 [0.638, 0.678] |
| All ranker scores | 0.700 [0.681, 0.720] |
| Ranker + graph signals | 0.732 [0.712, 0.752] |
| Verifier alone | 0.748 [0.727, 0.769] |
| Verifier + ranker + graph | **0.773** [0.754, 0.794] |

The full system gives the answerable version of a question the higher confidence in 83.4% of pairs. Its calibration error (ECE) is 0.031.

**Final answers** (exact match, 250 sampled answerable questions)

| Reader | Exact match |
|---|---|
| Off-the-shelf | 0.168 [0.124, 0.216] |
| Fine-tuned on evidence paths | **0.332** [0.276, 0.392] |

### What the graph adds

| Added to | Metric | Gain |
|---|---|---|
| BM25 | recall@4 | +0.058 [0.042, 0.075] |
| Fine-tuned ranker | recall@4 | +0.027 [0.009, 0.045] |
| Ranker scores | answerability AUROC | +0.032 [0.019, 0.042] |

Every interval excludes zero, but the gain shrinks as the ranker gets stronger: fine-tuning does most of the work in retrieval, and the graph adds a smaller, consistent improvement on top.

## Limitations

- **It still makes mistakes.** The threshold targets a 20% false-answer rate. On the test set it answered 21.8% of unanswerable questions and 59.7% of answerable ones.
- **Final answers are the weakest part.** Most are still not an exact match, and the gate judges whether evidence is complete, not whether the extracted answer is right.
- **The test set was scored more than once.** After the first run I replaced the off-the-shelf reader, which scored poorly, and fixed a bug that merged names across sentence ends. Both changes were checked on calibration questions, then everything was scored again. The two transformers behind the gate were not retrained after the bug fix.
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

**Train the models and run the live demo.** Training took about 2 hours 40 minutes on a Ryzen 3 5300U with 7 GB of RAM. Use a bash shell (Git Bash works on Windows).

```bash
mkdir -p data/raw
URL=https://huggingface.co/datasets/bdsaglam/musique/resolve/main
curl -L $URL/musique_full_v1.0_dev.jsonl -o data/raw/dev.jsonl
curl -L $URL/musique_full_v1.0_train.jsonl | python scripts/sample_stream.py 0.2 > data/raw/train_sample.jsonl

python scripts/train.py            # ranker and verifier
python scripts/evaluate.py         # choose settings, then test
python scripts/compare.py          # what each part adds
python scripts/train_reader.py
python scripts/answer_quality.py
python scripts/build_demo.py
uvicorn pathwarrant.server:app     # http://127.0.0.1:8000
```

In the live demo you can remove any passage and watch the decision change.

## Avoiding leakage

- Both versions of a question always stay in the same split.
- The verifier trains on questions the ranker never saw, so it does not learn from unrealistically good scores.
- The graph setting, probability calibration and threshold are chosen on a separate calibration split.

## Layout

| Path | Contents |
|---|---|
| `src/pathwarrant/` | Graph, evidence selection, models, calibration, statistics, API |
| `scripts/` | Training, evaluation and demo building |
| `web/` | Demo page, plain HTML, CSS and JavaScript |
| `results/` | Saved metrics |
| `tests/` | Unit and API tests |

## Credits and licences

The code is under the [MIT License](LICENSE). The passages and questions in `web/examples.json` come from **MuSiQue** (Trivedi et al., TACL 2022), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Base models: [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2). The graph retrieval idea follows [HippoRAG](https://arxiv.org/abs/2405.14831).
