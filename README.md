# Hesitator

[![Conference](https://img.shields.io/badge/EMNLP%20Findings-2026-blue.svg)](https://2026.emnlp.org/)
[![Paper](https://img.shields.io/badge/arXiv-2605.05250-b31b1b.svg)](https://arxiv.org/abs/2605.05250)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **"Decision-aware User Simulation Agent for Evaluating Conversational Recommender Systems"**, accepted at **EMNLP 2026 Findings**.

Hesitator is a theory-grounded user simulation framework for evaluating conversational recommender systems, modeling decision deferral under choice overload. Its modular **Decision Module** separates utility-based item selection from overload-aware commitment decisions, and can be plugged into existing user simulators. The resulting agents reproduce established behavioral patterns from psychological economics across domains, sales modes, and LLM backbones.

---

## Installation

**Requirements**

- Python >= 3.12
- [Poetry](https://python-poetry.org/) for dependency management
- Docker (Qdrant vector database)
- A CUDA GPU with [vLLM](https://docs.vllm.ai/) — only needed to build the vector DB or serve models locally

**Install**

```shell
git clone https://github.com/energybubu/Hesitator.git
cd Hesitator

# 1. Install Poetry (skip if already installed)
curl -sSL https://install.python-poetry.org | python3 -

# 2. Create and activate an environment
conda create -n agent python=3.12
conda activate agent

# 3. Install dependencies
poetry install --no-root
```

**Optional: vLLM for local model serving**

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
uv pip install vllm
```

## Configuration

The code ships with `<your-server>` placeholders that you must replace with your own endpoints. Three services are involved:

| Service | Default port | Used for |
| --- | --- | --- |
| Chat server | `8001` | Sales agent and user agent LLM (`openai/gpt-oss-20b`) |
| Embedding server | `8000` | Query embeddings for item retrieval (`Qwen/Qwen3-Embedding-0.6B`) |
| Qdrant | `6333` | Vector database holding item metadata |

The chat and embedding servers are OpenAI-compatible vLLM endpoints, both started by `./script/serve_vllm_model.sh`.

Replace `<your-server>` with a full base URL including the scheme, e.g. `http://127.0.0.1`. Placeholders appear in `src/var.py`, `src/build_vector_db/arguments.py`, `src/eval/*.py`, and the scripts under `script/`. Either edit those defaults once, or override them per run:

```shell
python -m src.main \
    --chat-api-base-url http://127.0.0.1:8001 \
    --emb-api-base-url http://127.0.0.1:8000
```

If you keep the `--api-key <your-api-key>` flags in `./script/serve_vllm_model.sh`, set the same value at `src/tool/api_calls.py:92`; otherwise the client is rejected with a 401. Removing the flag from both places also works.

## Serve the Models
Both vLLM endpoints are started by one script. Edit the model names, GPU indices, and API key at the top of it, then run:

```shell
bash script/serve_vllm_model.sh
```

This needs a CUDA GPU and is also a prerequisite for building the vector DB.

## Using Hosted APIs (Optional)
Instead of serving models yourself, the sales agent and the user agent can each call a hosted API. This is off by default — you must opt in per agent:

```shell
python -m src.main --sales-agent-use-host --user-agent-use-host
```

**The model name selects the provider**: `gemini-*` and `gemma-*` go to Google, any other hosted model goes to OpenAI. The model comes from `PRICED_CHAT_MODEL` in `src/var.py` (default `gemini-3-flash-preview`) or from `--priced-chat-model`.

| Hosted model | Provider | Key to set |
| --- | --- | --- |
| `gemini-*`, `gemma-*` | Google | `GOOGLE_API_KEY` |
| anything else (e.g. `gpt-5-mini`) | OpenAI | `OPENAI_API_KEY` |

Put the key in a `.env` file in `src/` or the repository root; both locations are picked up. If the key for the selected provider is missing, startup fails with an error instead of quietly running locally. The line printed at startup — `Using google model: …` / `Using openai model: …` / `Using local model: …` — tells you which path is active.

## Build Vector DB
`src.main` retrieves candidate items from a Qdrant collection, so the collection must exist before running any experiment. The script below starts Qdrant in Docker and embeds the item metadata into the collection, so it needs Docker and a GPU with vLLM installed.

```shell
bash script/launch_qdrant.sh
```

Item metadata is pulled from [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (`raw_meta_{domain}`) and filtered to items that have a price, title, description, and category path. The resulting collection is named `{domain}-{embedding-model}`, e.g. `Electronics-Qwen3-Embedding-0.6B`. The script is pinned to `--domain Electronics`; edit that flag to build a collection for another domain, e.g. `Video_Games` or `Movies_and_TV`.

## Start Conversations
1. Health check of the vector DB: `curl http://127.0.0.1:6333/collections`
2. Entrypoint: `python -m src.main`

## Reproducing the Paper Experiments
The runs reported in the paper are driven by the scripts in `script/official_exps/`:

| Script | Result |
| --- | --- |
| `overload_exp.sh` | Main result: each simulator with and without the decision module, under three overload levels |
| `ablation.sh` | Ablations (`no_item_selector`) |
| `as_curve.sh` | Assortment-size curve |
| `na_curve.sh` | Number-of-attributes curve |
| `info_curve.sh` | Information-load curve |

Each script hardcodes `chat_server=<your-server>` and `emb_server=<your-server>` near the top. Replace both before running. Set `domain` as well if you want a domain other than the default.

```shell
bash script/official_exps/overload_exp.sh
```

Results are written to `results/{domain}/{experiment}/{user_agent}/{condition}.json` with the run log beside them as `.log`. A run whose JSON file already exists is skipped, so an interrupted sweep can simply be restarted.

## Evaluation
Both evaluators take result files explicitly and score them with an LLM judge. The judge always runs in hosted mode and defaults to `PRICED_CHAT_MODEL` (`gemini-3-flash-preview`), which is the judge used for the numbers in the paper — so set `GOOGLE_API_KEY` in your `.env` before running either command (see [Using Hosted APIs](#using-hosted-apis-optional)). To judge with OpenAI instead, pass `--priced_chat_model <openai-model>` and set `OPENAI_API_KEY`.

```shell
# Believability of a single run
python -m src.eval.believability \
    --test_file results/Electronics/overload/vanilla_exp/hesitator/as3_tp3_na8_pfc3_pu3.json \
    --output_path results/Electronics/overload/vanilla_exp/hesitator/as3_tp3_na8_pfc3_pu3_believability.json

# Pairwise subjective comparison of two runs
python -m src.eval.subjective.main \
    --test_file_a file_a \
    --test_file_b file_b \
    --output_path result.json
```


## Key Arguments
`python -m src.main --help` lists everything; these are the flags that map onto the paper.

| Flag | Values | Meaning |
| --- | --- | --- |
| `--user-agent` | `hesitator`, `recusersim`, `usersimcrs`, `personalens` | Which user simulator to run |
| `--use-decision-module` | flag | Attach the Decision Module to the chosen simulator |
| `--ablation-mode` | `none`, `no_item_selector`, `no_hesitation` | Disable one half of the Decision Module |
| `--assortment-size` | int | Choice overload: number of items presented |
| `--num-attributes` | int | Choice overload: attributes per item |
| `--presentation-format-complexity` | int | Choice overload: how the options are formatted |
| `--preference-uncertainty` | int | Choice overload: how unsure the user is |
| `--time-pressure` | int | Choice overload: urgency of the decision |
| `--domain`, `--num-users`, `--max-turns`, `--save-path` | — | Experiment scale and output location |

The Decision Module lives in `src/user_agent/module/decision/`; the full agent is in `src/user_agent/hesitator/`. Baseline simulators sit alongside it under `src/user_agent/`, and the sales agent is in `src/sales_agent/csi/`.

## License
Released under the MIT License. See [LICENSE](LICENSE).

## Citation
```bibtex
@article{li2026decision,
  title={Decision-aware User Simulation Agent for Evaluating Conversational Recommender Systems},
  author={Li, Yuan-Chi and Chen, Li-Chi and Wu, Sung-Yi and Tsai, Yu-Che and Lin, Shou-De},
  journal={arXiv preprint arXiv:2605.05250},
  year={2026}
}
```
