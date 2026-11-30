"""Remove machine identity from distributable trace packages and snapshots."""
import gzip
import json
import re
from pathlib import Path

LOCAL_PATH = re.compile(r'''(?<![\w:])(?:[A-Za-z]:[\\/]|/(?:home|root|Users|mnt|tmp|opt|usr|var|srv|workspace|workspaces|__w|build|pytorch|private|data)/)[^\s"'<>\[\](),;]+''')

def scrub_text(value):
    def replace(match):
        path = match[0].replace('\\', '/')
        for marker in ('/aten/', '/c10/', '/torch/', '/torchgen/', '/trace/', '/scripts/'):
            if marker in path:
                return '[source]' + path[path.index(marker):]
        return '[local-path]'
    return LOCAL_PATH.sub(replace, value)

def scrub(value):
    if isinstance(value, str): return scrub_text(value)
    if isinstance(value, list): return [scrub(v) for v in value]
    if isinstance(value, dict): return {k: scrub(v) for k, v in value.items()}
    return value

def public_package(package):
    package = scrub(package)
    package['metadata']['privacy'] = 'No raw registry, Python stack, build configuration, absolute local paths or process identifiers'
    for case in package['cases']:
        for key in ('registry', 'registry_id', 'torch_config'):
            case.pop(key, None)
        if case.get('error'):
            case['error'] = {'type': case['error']['type'], 'message': case['error']['message'].split('\n', 1)[0].split(' This could be', 1)[0]}
        threads = {}
        for event in case['events']:
            event.pop('pid', None)
            key = event.get('thread', 'unknown')
            event['thread'] = threads.setdefault(key, f'thread-{len(threads) + 1}')
    return package

def sanitize_directory(directory):
    for path in Path(directory).rglob('*'):
        if path.suffix != '.json' and not path.name.endswith('.json.gz'): continue
        compressed = path.name.endswith('.gz')
        data = json.loads(gzip.decompress(path.read_bytes()) if compressed else path.read_bytes())
        data = public_package(data) if isinstance(data, dict) and data.get('format') == 'dispatch-atlas-trace' else scrub(data)
        encoded = (json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
        path.write_bytes(gzip.compress(encoded, mtime=0) if compressed else encoded)

if __name__ == '__main__':
    sanitize_directory(Path(__file__).resolve().parents[1] / 'public/data')
