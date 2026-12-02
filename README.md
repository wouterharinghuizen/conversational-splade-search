# Conversational SPLADE search

Experiments with **SPLADE for conversational search**, following
[CoSPLADE](https://arxiv.org/abs/2301.04413) (Hai et al., ECIR 2023). In a conversation, a follow-up question
such as *"why did it stop working?"* means little on its own. This project looks at how SPLADE's learned sparse
query representations change when the question is used **raw**, **rewritten automatically** or
**rewritten by a human** into a standalone query.

## What is in here

| Notebook | What it does |
|---|---|
| [`preprocessing_CANARD.ipynb`](preprocessing_CANARD.ipynb) | Prepares [CANARD](https://sites.google.com/view/qanta/projects/canard) (question-in-context rewriting) as in the CoSPLADE paper, eq. 3 and 4: the history of the conversation, the question and its rewrite |
| [`SPLADE.ipynb`](SPLADE.ipynb) | Encodes the queries of [TREC CAsT 2020](https://ir-datasets.com/trec-cast.html#trec-cast/v1/2020) with the pretrained `naver/splade-cocondenser-selfdistil` model from Hugging Face. Each utterance is encoded three ways: raw, automatically rewritten and manually rewritten |
| [`SPLADE test.ipynb`](SPLADE%20test.ipynb) | A small walkthrough of how SPLADE turns text into weighted vocabulary terms |

The output in [`SPLADE_embeddings/`](SPLADE_embeddings) holds one query per line as
`topic_turn<TAB>expanded terms`. Terms are repeated in proportion to their SPLADE weight, the "pseudo-document"
format that lets a standard inverted index (Anserini/Lucene) search with learned sparse weights. Each term is repeated
`round(weight × N)` times, with `N = 1` (`N1`, only the strongest terms survive) or `N = 100` (`N100`, close to
the full weights).

```text
81_2    it now now because work work why really working working works stop stop currently stopped stopped problem ...
```

You can see the expansion at work: besides the words of the question itself, SPLADE adds related terms such as
`problem`, `failed`, `crash`, `fix` and `error`.

## Run it

```console
pip install torch transformers ir_datasets pandas
jupyter notebook SPLADE.ipynb
```

The SPLADE runs only encode the queries; encoding the full CAsT document collection is not practical on a laptop.
For a search engine that serves this kind of learned sparse weights with Block-Max WAND, see
[sparse-search](https://github.com/wouterharinghuizen/sparse-search).

## Data

`CANARD/` is the CANARD dataset by Elgohary, Peskov and Boyd-Graber (EMNLP 2019), included for convenience under
its original CC BY-SA 4.0 license. TREC CAsT is downloaded through `ir_datasets`.
