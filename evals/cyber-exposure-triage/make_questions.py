#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write the agent-visible questions file (ids and texts only) from this kit's tasks.json.

  python3.12 evals/cyber-exposure-triage/make_questions.py

Rewrites examples/cyber-exposure-triage/questions.json; a test keeps the two files in step. The generator copies
questions.json into OUT/ unchanged. Standard library only.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / 'evals' / 'cyber-exposure-triage' / 'tasks.json'
QUESTIONS = ROOT / 'examples' / 'cyber-exposure-triage' / 'questions.json'
NOTE = ('The questions the agent answers (ids and texts only). The as-of time and the answer format are in PROMPT.md; '
        'the grading lives in the eval kit, which the agent never sees.')


def questions():
    tasks = json.loads(TASKS.read_text())['tasks']
    return {'note': NOTE, 'questions': [{'id': t['id'], 'question': t['question']} for t in tasks]}


if __name__ == '__main__':
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    QUESTIONS.write_text(json.dumps(questions(), indent=2) + '\n')
    print(QUESTIONS, len(questions()['questions']), 'questions')
