"""Run the six-condition protocol on frozen canonical JSONL samples."""
from __future__ import annotations
import argparse
import asyncio
import json
import os
from pathlib import Path

import conditions
from llm_client import LLMClient, MockLLMClient
from seven_conditions import PROTOCOL, Recorder, atomic_json, digest, run_item


def load_items(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty sample file')
    seen = set()
    for item in rows:
        for key in ('id', 'dataset', 'cluster_id', 'question', 'material'):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f'Missing/non-string {key}')
        identity = (item['dataset'], item['id'])
        if identity in seen:
            raise ValueError(f'Duplicate item {identity}')
        seen.add(identity)
        if not isinstance(item.get('transfer'), list):
            raise ValueError('transfer must be a list (may be empty)')
        for test in [item, *item['transfer']]:
            refs = test.get('references')
            if not isinstance(refs, list) or not refs or not all(isinstance(g, str) and g.strip() for g in refs):
                raise ValueError('references must contain complete alternative answers, not individual list members')
        for test in item['transfer']:
            if not isinstance(test.get('q'), str) or not test['q'].strip():
                raise ValueError('Missing transfer question')
    return rows


def source_hashes():
    root = Path(__file__).parent
    return {name: digest((root / name).read_text(encoding='utf-8')) for name in
            ('seven_conditions.py', 'seven_prompts.py', 'prompts.py', 'conditions.py',
             'llm_client.py', 'hotpot_eval.py', 'run_seven.py')}


class SevenMock(MockLLMClient):
    async def chat(self, messages, temperature=0.0, max_tokens=2048):
        # Exercise all four QA calls. Outputs are unmistakably synthetic.
        if messages[0]['role'] == 'system' and '学生' in messages[0]['content']:
            self.usage.add(None)
            return '\n'.join(f'{i}. MOCK fact question {i}?' for i in range(1, 5))
        return await super().chat(messages, temperature, max_tokens)


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True, help='New dedicated run directory')
    ap.add_argument('--teacher', default='MiniMax-M3')
    ap.add_argument('--student', default='MiniMax-M3')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--concurrency', type=int, default=2, help='Concurrent items; calls within each item are sequential')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if args.repeats < 1 or args.concurrency < 1:
        ap.error('repeats and concurrency must be positive')
    items = load_items(args.items)
    if not args.mock and conditions._ENC is None:
        raise RuntimeError('Real runs require cached tiktoken cl100k_base; fallback estimates are disabled')
    config = dict(protocol=PROTOCOL, mock=args.mock, teacher=args.teacher, student=args.student,
                  seed=args.seed, repeats=args.repeats, samples_hash=digest(items), sources=source_hashes(),
                  tokenizer='cl100k_base' if conditions._ENC else 'estimate_MOCK_ONLY', budget=512,
                  scoring='project_normalized_string_em_f1_v1_NOT_native_DROP',
                  base_url=os.environ.get('LLM_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'))
    manifest = args.output / 'manifest.json'
    if manifest.exists():
        if not args.resume:
            raise ValueError('Run exists; use --resume or a new output directory')
        if json.loads(manifest.read_text(encoding='utf-8')) != config:
            raise ValueError('Run configuration, samples or sources changed; use a new output directory')
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError('Output directory must be empty for a new run')
        atomic_json(manifest, config)
        atomic_json(args.output / 'samples.json', items)
    # Exclusive lock prevents two writers consuming API budget for the same run.
    lock_path = args.output / 'RUNNING.lock'
    with lock_path.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    try:
        semaphore = asyncio.Semaphore(args.concurrency)
        done = 0
        async def execute(item, repetition):
            nonlocal done
            identity = dict(config_hash=digest(config), item_hash=digest(item), repetition=repetition)
            key = digest([item['dataset'], item['id'], repetition])
            target = args.output / 'items' / f'{key}.json'
            async with semaphore:
                if target.exists():
                    row = json.loads(target.read_text(encoding='utf-8'))
                    if row['identity'] != identity:
                        raise ValueError('Completed item identity mismatch')
                else:
                    factory = SevenMock if args.mock else LLMClient
                    teacher = factory(args.teacher, concurrency=1)
                    student = teacher if args.teacher == args.student else factory(args.student, concurrency=1)
                    try:
                        rec = Recorder(teacher, student, args.output / 'checkpoints' / f'{key}.json', identity)
                        row = await run_item(item, rec, args.seed + repetition)
                        row.update(identity=identity, repetition=repetition, mock=args.mock)
                        atomic_json(target, row)
                    finally:
                        for client in {id(teacher): teacher, id(student): student}.values():
                            if not args.mock:
                                await client.client.close()
                done += 1
                print(f'[{done}/{len(items)*args.repeats}] {item["dataset"]}/{item["id"]} repeat={repetition}', flush=True)
        results = await asyncio.gather(*(execute(item, r) for item in items for r in range(args.repeats)),
                                       return_exceptions=True)
        errors = [str(r) for r in results if isinstance(r, BaseException)]
        if errors:
            raise RuntimeError(f'{len(errors)} items incomplete; successful calls checkpointed. First failure: {errors[0]}')
    finally:
        lock_path.unlink()
    print(f'Completed {"MOCK" if args.mock else "REAL"} run: {args.output}')


if __name__ == '__main__':
    asyncio.run(main())
