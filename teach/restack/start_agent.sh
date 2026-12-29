#!/bin/zsh
# starts the coding agent in this terminal; it may only use the robot tool and write in agent/skill
cd "$(dirname "$0")/agent"
claude -p "You are the G1. Read BODY.md, TASK.md, TOOLS.md and LESSONS.md in this folder, then do the task as yourself. Do not overthink: try, look, correct, on the go. Say in one short line what you are doing before each action. ${1}" --model claude-opus-5-6 --output-format stream-json --verbose --strict-mcp-config --max-budget-usd 15 --allowedTools "Bash(./robot:*)" "Edit(./skill/**)" "Write(./skill/**)" --disallowedTools "Agent" "WebSearch" "WebFetch" | (cd ../../.. && PYTHONPATH=. .venv/bin/python -m teach.restack.agent_show)
