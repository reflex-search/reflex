#!/bin/sh
# SubagentStart hook of the reflex plugin. SessionStart text reaches the main agent
# only: in a 2026-12-06 test, an Explore subagent searched with Grep unless the main
# agent's prompt named rfx. This gives every subagent the same routing rules.
# Claude Code drops plain text from this event, so routing.md goes out as JSON
# (`additionalContext`). Silent without rfx on PATH, like session-start.sh.
command -v rfx >/dev/null 2>&1 || exit 0
awk '
BEGIN { printf "{\"hookSpecificOutput\":{\"hookEventName\":\"SubagentStart\",\"additionalContext\":\"" }
{
  out = ""
  for (i = 1; i <= length($0); i++) {
    c = substr($0, i, 1)
    if (c == "\\") c = "\\\\"
    else if (c == "\"") c = "\\\""
    else if (c == "\t") c = "\\t"
    else if (c == "\r") c = ""
    out = out c
  }
  printf "%s\\n", out
}
END { printf "\"}}\n" }
' "$(dirname "$0")/routing.md"
