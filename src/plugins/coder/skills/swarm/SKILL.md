---
name: swarm
description: One task done as a swarm - cheap workers search and check its independent pieces side by side, the agent judges their answers and writes.
argument-hint: "the task"
disable-model-invocation: true
---

# Swarm

The user wants the task below done as a swarm: many small jobs for sub-agents
on the cheap `worker` tier, side by side, and you on top. This holds for this
task only. For the next one you work as usual, unless they type `/swarm`
again.

Without a task below, ask for one. Without a tool to start sub-agents
(`..._manage_sub_agent`), say so and do the task alone.

## 1. Does it fit?

A swarm pays off when the task has several pieces that do not need each
other's answer: areas to search, files or packages to check, angles to review
from. A small change, or one where every step needs the one before, is slower
and worse as a swarm. Then say so in one sentence and work alone.

## 2. Cut it up

Read enough yourself to cut it well. A worker starts with none of this
conversation, so each job carries:

- the goal, as one question or one check with an end,
- the files or folders it covers, with paths, and no overlap with another job,
- what you already know or have ruled out,
- the form of the answer: short, with `path:line` for every claim.

As many jobs as there are pieces, not more. Every answer lands in your
context.

## 3. Start them together

Create each with `model_tier="worker"` and `blocking=false`, reviewers too,
then one `wait_all` over all of them. If more are started than may run at
once, the rest wait their turn; that is no failure.

## 4. Check what comes back

A worker's answer is a claim, and a cheap model's claim. Open the code for
everything your decision rests on. Where two answers contradict each other,
read it yourself. For a finding that stays hard to judge, start one reviewer
with `model_tier="normal"`, or `"advanced"` if it is worth the price.

A job that failed or came back empty is a gap: `continue` it with a sharper
question (it stays a worker), do it yourself, or name the gap.

## 5. Put it together

Workers read and check. You alone change files, then run the tests as after
any change of yours. Report the result first, then in a few lines: how many
workers ran, on which models (`ran_on` in their answers), what failed, and
what nobody looked at.
