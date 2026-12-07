#!/bin/bash
# Run both bench sets against one server. usage: bench/run.sh NAME BASE_URL MODEL
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
mkdir -p bench/results
for set in boolq300 mmlu300; do
  ./target/release/mildly-sure-jev bench --base "$2" --model "$3" --data "bench/$set.jsonl" --out "bench/results/$1-$set.json" \
    > "bench/results/$1-$set.summary.json" 2> "bench/results/$1-$set.log" || { echo "FAIL $1 $set"; tail -3 "bench/results/$1-$set.log"; exit 1; }
  echo "done $1 $set"
done
