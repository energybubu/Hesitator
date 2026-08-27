#!/bin/bash

trap 'kill $(jobs -p) 2>/dev/null' SIGINT SIGTERM

emb_port=8000
chat_port=8001
max_workers=20   # Maximum number of workers for each python script
domain="Electronics"
max_turns=20
num_users=40
chat_server=<your-server>
emb_server=<your-server>

run() {
    local as=$1 tp=$2 na=$3 pfc=$4 pu=$5 ua=$6 name=$7 dir_name=$8 ablation=$9

    # Skip existing results
    local dir="results/${domain}/${name}/${dir_name}"
    [ ! -d "$dir" ] && mkdir -p "$dir"
    local exp_name="as${as}_tp${tp}_na${na}_pfc${pfc}_pu${pu}_${ua}"
    # Append ablation mode to exp_name if not "none"
    [ "$ablation" != "none" ] && exp_name="${exp_name}_${ablation}"
    local path="${dir}/${exp_name}.json"
    [ -f "$path" ] && echo "Skip: $exp_name" && return

    echo "Run: $exp_name (ablation=$ablation) on server $chat_server"
    
    python -m src.main \
        --emb-model-name="Qwen/Qwen3-Embedding-0.6B" \
        --chat-api-base-url="$chat_server:$chat_port" \
        --emb-api-base-url="$emb_server:$emb_port" \
        --max-workers=$max_workers \
        --domain="$domain" \
        --max-turns=$max_turns \
        --num-users=$num_users \
        --save-path="$path" \
        --synthesize-persona \
        --user-agent="$ua" \
        --assortment-size=$as \
        --num-attributes=$na \
        --presentation-format-complexity=$pfc \
        --time-pressure=$tp \
        --preference-uncertainty=$pu \
        --ablation-mode="$ablation" > ${dir}/${exp_name}.log || echo "Failed: $exp_name"
}

df_ua="hesitator" df_as=5 df_tp=2 df_na=5 df_pfc=1 df_pu=2

# Num Attributes Independent experiments
for na in 1 2 3 4 5 6 7 8; do
    exp_name="ablation/no_item_selector"
    dir_name="vary_na"
    echo "=== Launching num_attributes independent experiments ==="
    run $df_as $df_tp $na $df_pfc $df_pu $df_ua $exp_name $dir_name "no_item_selector"
done
