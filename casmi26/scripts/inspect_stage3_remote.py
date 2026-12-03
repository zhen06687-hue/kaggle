#!/usr/bin/env python3
"""Record real remote prerequisites; never launch training or infer a shutdown.

Connection details come from environment variables. This inspection intentionally
does not power off an instance; Stage 3's execution guard must own that lifecycle.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.utils.autodl_remote import AutoDLRemote, RemoteConfig
from src.utils.runtime import redact_sensitive

INSPECT = """import json,shutil,subprocess
from pathlib import Path
r={'persistent_root_exists':Path('/root/autodl-tmp').is_dir()}
try:
 p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
 r['gpu']={'returncode':p.returncode,'hardware':p.stdout.strip()}
except FileNotFoundError:r['gpu']={'binary_missing':True}
root=Path('/root/autodl-tmp/casmi26')
r['storage_root_exists']=root.is_dir()
if root.is_dir():r['top_level_names']=sorted(p.name for p in root.iterdir())[:100]
if r['persistent_root_exists']:r['persistent_disk_free_bytes']=shutil.disk_usage('/root/autodl-tmp').free
print(json.dumps(r))
"""


def inspect(output: Path, *, connect=AutoDLRemote.connect):
    import shlex
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'STAGE3_REMOTE_UNAVAILABLE',
        'configured': {key: bool(os.getenv(key)) for key in (
            'AUTODL_SSH_HOST', 'AUTODL_SSH_PORT', 'AUTODL_SSH_PASSWORD',
            'AUTODL_SSH_KEY', 'AUTODL_JUPYTER_URL', 'KAGGLE_API_TOKEN')},
        'remote_inspected': False,
        'training_started': False,
        'kaggle_submission_started': False,
        'autodl_shutdown_command_sent': False,
        'autodl_shutdown_verified': False,
        'shutdown_verification_scope': 'No shutdown is inferred from an initial connection failure.',
    }
    try:
        config = RemoteConfig.from_env()
        with connect(config) as remote:
            report['backend'] = remote.backend
            result = remote.run('python3 -c ' + shlex.quote(INSPECT), timeout=30, check=True)
            report['remote'] = json.loads(result.stdout)
            report['remote_inspected'] = True
            report['status'] = 'STAGE3_REMOTE_INSPECTED_DATA_NOT_YET_VERIFIED'
    except Exception as exc:
        report['error'] = redact_sensitive(str(exc))
        report['error_type'] = type(exc).__name__
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(redact_sensitive(json.dumps(report, indent=2, ensure_ascii=False)) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.output)
    print(json.dumps({'status': report['status'], 'report': str(args.output)}))
    raise SystemExit(0 if report['remote_inspected'] else 2)
