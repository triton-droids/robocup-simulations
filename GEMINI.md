# Instructions for every coding agent

**Before you start**, read the newest `AGENT_PLS_READ.md` (who is doing what, on which branch):
`git fetch origin && git show origin/docs/agent-pls-read:AGENT_PLS_READ.md`. **Every push updates
it**, signed with your GitHub username, agent and model; the file says how.

The rules of this repo are in [`CLAUDE.md`](CLAUDE.md). Read it too: despite its name it applies to
every agent, whatever tool or model you are.

**Robot and Jetson:** on your own, run only read-only commands there. Anything that runs a program,
moves the robot or changes it needs a person's explicit yes first; one yes covers one command.
