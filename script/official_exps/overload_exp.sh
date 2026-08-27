#!/bin/bash

trap 'kill $(jobs -p) 2>/dev/null' SIGINT SIGTERM

emb_port=8000
chat_port=8001
max_workers=20
# domain="Electronics"
domain="Video_Games"
# domain="Movies_and_TV"
max_turns=20
num_users=40
chat_server=<your-server>
emb_server=<your-server>

run() {
    local as=$1 tp=$2 na=$3 pfc=$4 pu=$5 ua=$6 name=$7
    shift 7
    local extra_flags="$@"
    # Skip existing results
    local dir="results/${domain}/overload/${name}/${ua}"
    [ ! -d "$dir" ] && mkdir -p "$dir"
    local exp_name="as${as}_tp${tp}_na${na}_pfc${pfc}_pu${pu}"
    local path="${dir}/${exp_name}.json"
    [ -f "$path" ] && echo "Skip: $exp_name" && return
    
    echo "Run: $path on server $chat_server"
    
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
        --preference-uncertainty=$pu $extra_flags > "${dir}/${exp_name}.log" || exit 1
}


for ua in recusersim usersimcrs personalens; do
    echo "=== Running overload experiments with decision module for user agent: $ua ==="
    run 3 3 8 3 3 $ua dm_exp --use-decision-module
    run 3 2 8 1 2 $ua dm_exp --use-decision-module
    run 3 1 8 1 1 $ua dm_exp --use-decision-module
done

for ua in hesitator recusersim usersimcrs personalens; do
    echo "=== Running overload experiments for user agent: $ua ==="
    run 3 3 8 3 3 $ua vanilla_exp
    run 3 2 8 1 2 $ua vanilla_exp
    run 3 1 8 1 1 $ua vanilla_exp
done



echo "=== All experiments completed ==="
