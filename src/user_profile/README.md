Pre-generated profiles are already included in `data/<domain>/user_profile_100.json` and are loaded directly by the experiments — the steps below are only needed to regenerate them from scratch.

Regeneration requires your own Hugging Face dataset: `HF_REPO_ID` in `gen_attribute.py` is a `<your-hf-repo>` placeholder, and the repo must provide `<CATEGORY>_user_profile.json` in which each user carries an `all_reviews` list ordered by timestamp.

## Generate user profile
1. Launch vLLM-based server
```shell
./script/gen_profile_vllm.sh
```
2. Generate user profile by LLM

`python -m src.user_profile.gen_attribute --max_users 100`

## Retrieve user profile by user_id
`python -m src.user_profile.get_user_profile`
