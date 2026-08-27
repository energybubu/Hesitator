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
    local as=$1 tp=$2 na=$3 pfc=$4 pu=$5 ua=$6 name=$7 dir_name=$8

    # Skip existing results
    local dir="results/${domain}/${name}/${dir_name}"
    [ ! -d "$dir" ] && mkdir -p "$dir"
    local exp_name="as${as}_tp${tp}_na${na}_pfc${pfc}_pu${pu}_${ua}"
    local path="${dir}/${exp_name}.json"
    [ -f "$path" ] && echo "Skip: $exp_name" && return

    echo "Run: $exp_name on server $chat_server"
    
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
        --preference-uncertainty=$pu > "${dir}/${exp_name}.log" || echo "Failed: $name"
}


# Fixed moderate values for other parameters
tp=2
pfc=1

ua="hesitator"
# Assortment Size X Num Attributes inverted-u experiments
for pu in 2 1 3; do
    as=3
    for na in 2 3 4 5 6 7; do
        exp_name="inverted_u_combined"
        dir_name="pu${pu}"
        echo "=== Launching fix assortment_size inverted-u experiments ==="
        run $as $tp $na $pfc $pu $ua $exp_name $dir_name
    done
    na=7
    for as in 5 10; do
        exp_name="inverted_u_combined"
        dir_name="pu${pu}"
        echo "=== Launching fix num_attribute inverted-u experiments ==="
        run $as $tp $na $pfc $pu $ua $exp_name $dir_name
    done
done


wait
echo "=== All experiments completed ==="
