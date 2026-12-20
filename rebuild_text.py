"""Generate t0/t1 features from a local, unmodified Qwen2.5-1.5B-Instruct checkpoint."""
import argparse
from pathlib import Path
import numpy as np
from dataset import Data, ROOT
from hybrid import case_index
from qwen_score import PMIScorer


def run(model, verify_only):
    cases, _ = case_index(Data())
    scorer = PMIScorer(model)
    for t in (0, 1):
        path = ROOT / 'qwen' / f'llm_logp_t{t}.npy'
        path.parent.mkdir(exist_ok=True)
        if verify_only:
            scores = np.load(path)
            for i in [0, len(cases)//2, len(cases)-1]:
                row = scorer.score_prompt(scorer.prompt_ids(cases[i], t))
                print(t, i, 'max_abs_error', float(np.max(abs(row-scores[i]))), flush=True)
                np.testing.assert_allclose(row, scores[i], atol=1e-4, rtol=1e-5)
            continue
        part = path.with_suffix('.partial.npy')
        table = np.full((len(cases),805), np.nan, np.float32)
        if part.exists():
            table = np.load(part)
        for i, symptoms in enumerate(cases):
            if not np.isfinite(table[i]).all():
                table[i] = scorer.score_prompt(scorer.prompt_ids(symptoms, t))
            if (i+1)%50 == 0:
                np.save(part, table)
                print(t, i+1, '/', len(cases), flush=True)
        if not np.isfinite(table).all():
            raise ValueError('Incomplete scores')
        np.save(part, table)
        part.replace(path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path, help='Local Qwen2.5-1.5B-Instruct directory')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    run(args.model, args.verify_only)
