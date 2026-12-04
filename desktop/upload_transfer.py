"""Stream files over authenticated OpenSSH and report bytes sent."""
import shlex
import subprocess
import tempfile
import time


def upload_file(source, remote, destination, progress):
    """Caller verifies remote size before declaring upload complete."""
    with tempfile.TemporaryFile() as errors:
        command = [*remote, 'umask 077; cat > ' + shlex.quote(destination)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              stderr=errors, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            sent = 0
            last = 0
            pipe_closed = False
            try:
                with source.open('rb') as stream:
                    while chunk := stream.read(1024 * 1024):
                        process.stdin.write(chunk)
                        sent += len(chunk)
                        now = time.monotonic()
                        if now - last >= .1:
                            progress(sent)
                            last = now
            except BrokenPipeError:
                pipe_closed = True
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pipe_closed = True
                try:
                    status = process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise RuntimeError(f'SSH timed out while finishing the upload to {destination}.')
            if status or pipe_closed:
                errors.seek(0)
                detail = errors.read().decode('utf-8', errors='replace').strip()
                if not detail:
                    detail = f'SSH closed the upload stream (exit code {status}).'
                raise RuntimeError(f'Upload to {destination} failed. No jobs were submitted.\n{detail}')
            progress(sent)
