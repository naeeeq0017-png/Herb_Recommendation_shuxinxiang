"""Import only the seven checked course inputs from the official ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def prepare(path):
    checks = json.loads((ROOT / 'course_hashes.json').read_text(encoding='utf-8'))
    ready = {}
    with ZipFile(path) as source:
        for relative, expected in checks.items():
            payload = source.read('Herb_Recommendation_2026/' + relative)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f'Course input differs: {relative}')
            output = ROOT / ('data/' + relative if relative.startswith('features/') else relative)
            if output.exists() and output.read_bytes() != payload:
                raise FileExistsError(f'Existing data differ: {output}')
            ready[output] = payload
    for output, payload in ready.items():
        output.parent.mkdir(exist_ok=True, parents=True)
        if not output.exists():
            output.write_bytes(payload)
    print('Verified', len(ready), 'course inputs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zipfile', type=Path)
    prepare(parser.parse_args().zipfile)
