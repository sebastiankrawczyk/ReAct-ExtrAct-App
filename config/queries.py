"""Default extraction queries for CLI runs. Set QUERIES_PATH to a JSON list of
{"topic": ..., "possible_options": ...} to override."""

import json
import os

QUERIES = [
    {
        "topic": "What study design was used?",
        "possible_options": "RCT, Cohort, Case-control, Cross-sectional, Case series",
    },
    {
        "topic": "What was the total sample size?",
        "possible_options": "None",
    },
    {
        "topic": "What was the primary outcome measured?",
        "possible_options": "None",
    },
]

if os.getenv("QUERIES_PATH"):
    with open(os.environ["QUERIES_PATH"], encoding="utf-8") as _f:
        QUERIES = json.load(_f)
