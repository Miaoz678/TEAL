"""Shared dependency graph for the six manuscript conditions.

Each item owns its clients; calls within an item are sequential. This makes
per-call usage deltas safe without serializing unrelated items.
"""
from __future__ import annotations
import copy
import hashlib
import json
import random
import re
import time
from pathlib import Path

import conditions as legacy
import seven_prompts as p
from hotpot_eval import exact_match_score, extract_answer, f1_score

CONDITIONS = ('TEAL', '−M2', '−M3', '−M1 −M2', '−M1 −M2 −M3', '−QR')
COMPARISONS = tuple(('TEAL', c) for c in CONDITIONS[1:])
PROTOCOL = 'teal-six-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


class Recorder:
    def __init__(self, teacher, student, checkpoint=None, identity=None):
        self.clients = {'teacher': teacher, 'student': student}
        self.path = Path(checkpoint) if checkpoint else None
        self.identity = identity
        self.calls = {}
        if self.path and self.path.exists():
            saved = json.loads(self.path.read_text(encoding='utf-8'))
            if saved['identity'] != identity:
                raise ValueError('Checkpoint identity mismatch')
            self.calls = saved['calls']

    async def call(self, key, messages, max_tokens, role='teacher'):
        client = self.clients[role]
        request = dict(messages=copy.deepcopy(messages), max_tokens=max_tokens,
                       temperature=0.0, role=role, model=client.model)
        if key in self.calls:
            if self.calls[key]['request'] != request:
                raise ValueError(f'Cached request changed: {key}')
            return self.calls[key]['output']
        before = (client.usage.prompt_tokens, client.usage.completion_tokens, client.usage.calls)
        start = time.monotonic()
        output = await client.chat(messages, temperature=0.0, max_tokens=max_tokens)
        after = (client.usage.prompt_tokens, client.usage.completion_tokens, client.usage.calls)
        self.calls[key] = dict(request=request, output=output,
                               usage=dict(zip(('prompt_tokens', 'completion_tokens', 'calls'),
                                              (a-b for a, b in zip(after, before)))),
                               seconds=time.monotonic()-start, empty=not bool(output.strip()))
        if self.path:
            atomic_json(self.path, dict(identity=self.identity, calls=self.calls))
        return output


def parse_questions(raw):
    # Same line parser and cap as historical L4f. Keep shortfalls visible.
    return [re.sub(r'^\s*[\d一二三四五六七八九]+[.、)]?\s*', '', q).strip()
            for q in raw.splitlines() if q.strip()][:4]


def usage_for(calls, keys):
    return {field: sum(calls[k]['usage'][field] for k in set(keys))
            for field in ('prompt_tokens', 'completion_tokens', 'calls')}


async def study_seven(item, rec, seed=42):
    mp = p.MATERIAL_PREFIX.format(question=item['question'], material=item['material'])
    memo = {}

    async def lecture():
        if 'lecture' not in memo:
            conv = [{'role': 'user', 'content': p.L3_TEACH.format(material_prefix=mp)}]
            text = await rec.call('lecture', conv, 3584)
            memo['lecture'] = (conv + [{'role': 'assistant', 'content': text}], ['lecture'])
        return copy.deepcopy(memo['lecture'])

    async def questions():
        key = 'fact_questions'
        if key not in memo:
            conv, keys = await lecture()
            raw = await rec.call(key, [{'role': 'system', 'content': p.STUDENT_FACT_SYSTEM},
                                      {'role': 'user', 'content': p.STUDENT_FACT_ASK.format(lecture=conv[-1]['content'], n=4)}],
                                 1024, role='student')
            memo[key] = (parse_questions(raw), keys + [key])
        return copy.deepcopy(memo[key])

    async def qa(branch):
        key = f'qa_{branch}'
        if key not in memo:
            conv, _ = await lecture()
            qs, keys = await questions()
            template = p.NO_QR_ANSWER if branch == 'no_quote' else p.TEACHER_FACT_ANSWER
            pairs = []
            for i, question in enumerate(qs):
                call_key = f'{key}_{i}'
                conv.append({'role': 'user', 'content': template.format(student_question=question)})
                answer = await rec.call(call_key, conv, 2560)
                conv.append({'role': 'assistant', 'content': answer})
                keys.append(call_key)
                pairs.append({'q': question, 'a': answer})
            memo[key] = (conv, keys, pairs)
        return copy.deepcopy(memo[key])

    order = list(CONDITIONS)
    random.Random(f'{seed}:{item["id"]}:study').shuffle(order)
    result = {}
    for condition in order:
        pairs, keys = [], []
        if condition == '−M1 −M2 −M3':
            conv = [{'role': 'user', 'content': p.B1_NOTE.format(material_prefix=mp)}]
        elif condition == '−M1 −M2':
            conv = [{'role': 'user', 'content': mp + '\n\n' + p.NO_QA_FINALIZE}]
        else:
            if condition == '−M2':
                conv, keys = await lecture()
                final = p.NO_QA_FINALIZE
            else:
                branch = 'no_quote' if condition == '−QR' else 'anchored'
                conv, keys, pairs = await qa(branch)
                final = p.A3_FINALIZE if condition == '−M3' else p.L4F_FINALIZE
            conv.append({'role': 'user', 'content': final})
        key = f'final_{condition}'
        draft = await rec.call(key, conv, 3072)
        notebook, truncated = legacy.truncate_tokens(draft, 512)
        keys.append(key)
        result[condition] = dict(notebook=notebook, draft=draft, truncated=truncated,
                                 notebook_tokens=legacy._count(notebook), qa_pairs=pairs,
                                 question_count=len(pairs), call_keys=keys,
                                 attributed_study_usage=usage_for(rec.calls, keys),
                                 empty_study_calls=[k for k in keys if rec.calls[k]['empty']])
    return result, order


def score(raw, references):
    pred = extract_answer(raw)
    return dict(raw=raw, pred=pred, parse_fail=pred is None,
                em=bool(pred is not None and any(exact_match_score(pred, g) for g in references)),
                f1=max((f1_score(pred, g)[0] for g in references), default=0) if pred is not None else 0)


async def run_item(item, rec, seed=42):
    studied, order = await study_seven(item, rec, seed)
    exam_order = list(CONDITIONS)
    random.Random(f'{seed}:{item["id"]}:exam').shuffle(exam_order)
    for c in exam_order:
        nb = studied[c]['notebook']
        section = p.NOTEBOOK_SECTION.format(notebook=nb) if nb else '（你没有携带任何笔记）'
        tests = [dict(q=item['question'], references=item['references']), *item['transfer']]
        outputs, keys = [], []
        for i, test in enumerate(tests):
            messages = [{'role': 'system', 'content': p.EXAM_SYSTEM},
                        {'role': 'user', 'content': p.EXAM_USER.format(notebook_section=section, question=test['q'])}]
            key = f'exam_{c}_{i}'
            raw = await rec.call(key, messages, 2560)
            keys.append(key)
            if not raw:
                raw = await rec.call(key + '_empty_retry', messages, 6144)
                keys.append(key + '_empty_retry')
            outputs.append({**test, **score(raw, test['references'])})
        studied[c].update(retention=outputs[0], transfer=outputs[1:], exam_call_keys=keys,
                          exam_usage=usage_for(rec.calls, keys))
    return dict(id=item['id'], dataset=item['dataset'], cluster_id=item['cluster_id'],
                item_hash=digest(item), study_order=order, exam_order=exam_order,
                conditions=studied, calls=rec.calls, actual_usage=usage_for(rec.calls, list(rec.calls)))
