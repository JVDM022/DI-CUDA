"""Smoke-test the bundled Windows Python service on a Windows build runner."""
import json
from pathlib import Path
import subprocess
import sys
import threading
import urllib.request


def main():
    payload = Path(sys.argv[1]).resolve() / 'resources' / 'app' / 'payload'
    process = subprocess.Popen([str(payload / 'python' / 'python.exe'), '-I',
                                str(payload / 'desktop' / 'kamiak_web.py'), '--desktop'],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        lines = []
        reader = threading.Thread(target=lambda: lines.append(process.stdout.readline()), daemon=True)
        reader.start()
        reader.join(timeout=30)
        if reader.is_alive() or not lines or not lines[0]:
            raise RuntimeError('Bundled Windows service did not announce readiness')
        info = json.loads(lines[0])
        origin = 'http://127.0.0.1:' + str(info['port'])
        headers = {'X-Kamiak-Token': info['token'], 'Content-Type': 'application/json'}
        with urllib.request.urlopen(urllib.request.Request(origin+'/api/state', headers=headers), timeout=5) as response:
            if json.load(response)['product'] != 'Kamiak DI React':
                raise RuntimeError('Unexpected service response')
        with urllib.request.urlopen(origin+'/', timeout=5) as response:
            if b'<html' not in response.read():
                raise RuntimeError('Bundled React interface is missing')
        with urllib.request.urlopen(urllib.request.Request(origin+'/api/shutdown', headers=headers, data=b'{}'), timeout=5):
            pass
        if process.wait(timeout=10) != 0:
            raise RuntimeError('Bundled service failed to stop cleanly')
        print('Packaged Windows service and React assets passed smoke checks.')
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)


if __name__ == '__main__':
    main()
