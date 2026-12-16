"""Distilling kevinz917/superhuman-polytopia-bot's published bots (Apache-2.0) into our combat policy.

generate.py plays games on their engine (tools/kevinz_bot) and records, at every decision, our observation and
legal actions together with their policy's distribution over those actions and its value; train.py fits our
network to them. See docs/distillation.md. The strength a distilled checkpoint starts with comes from their models.
"""
