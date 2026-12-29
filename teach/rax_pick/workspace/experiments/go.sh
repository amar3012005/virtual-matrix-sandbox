S=$1; shift; cd "$(dirname "$0")/.."; P=../../../.venv/bin/python
$P experiments/$S "$@" | tee output/last.txt
n=$(grep closed output/last.txt | grep -o '0[0-9]*\.png' | sed 's/\.png//'); n=$((10#$n)); $P experiments/mont.py output/m.png $((n-11)) $((n-8)) $((n-6)) $((n-4)) $((n-2)) $n $((n+2)) $((n+5)) $((n+10))
