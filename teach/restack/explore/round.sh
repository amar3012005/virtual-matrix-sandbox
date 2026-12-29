#!/bin/zsh
# one round of exploring by the coding agent:  round.sh ALLOWED_ATTEMPTS MAX_USD.   It sees only workspace/, its only command is ./robot
cd "$(dirname "$0")/workspace"; O=../../../out/restack/explore; ROOT=../../../..; N=$1
(cd $ROOT && PYTHONPATH=. .venv/bin/python -c "
from teach.restack.explore import arena as A
b = A.book(); b['allowed'] = $N; A.keep(b)")
if [ -f $O/session_id ]; then WHO=(--resume $(cat $O/session_id)); SAY="A new round: you may now use $N attempts in total. Same way of working. Start with what your table in NOTES.md says loses the most."
else uuidgen | tr A-Z a-z > $O/session_id; WHO=(--session-id $(cat $O/session_id)); SAY="You are the G1. Read GUIDE.md, then skill/setdown.py and skill/putdown.py, and do what the guide says, as yourself. This round you may use $N attempts. Do not overthink: try, look, correct. Say in one short line what you do before each action."; fi
claude -p "$SAY" $WHO --model claude-opus-5-6 --setting-sources project --strict-mcp-config --disable-slash-commands --tools Bash,Read,Edit,Write,Glob,Grep --allowedTools "Bash(./robot:*)" "Read(./**)" "Edit(./skill/**)" "Write(./skill/**)" --output-format stream-json --verbose --max-budget-usd ${2:-8} | (cd $ROOT && PYTHONPATH=. .venv/bin/python -m teach.restack.agent_show)
