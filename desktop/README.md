# Kamiak DI — native React desktop app

Double-click **Kamiak DI.app** in this folder on macOS. It opens a native Electron desktop window containing the React GUI,
without a browser tab or Terminal. Keep this source app in `desktop/` so it
can find the Python service and bundled interface. GPU indexing runs on Kamiak.

The built Apple-silicon Mac app is in
`dist/native/Kamiak DI-darwin-arm64/Kamiak DI.app`. It bundles Electron, Python,
Tk, the interface and SHT database, and can be copied to Applications. OpenSSH
and your Kamiak authentication/configuration are still required. No Node or
separate Python installation is needed to run this packaged app.

The small source-checkout app in `desktop/` forwards to this build when present.
Otherwise it can use an installed development Electron runtime. Windows users can use the portable x64 package described below. Source
launching still requires a suitable Python runtime and shell dependencies.

## Connect and select inputs

1. Click **Log in to Kamiak** in the connection card (or Setup & help). The app
   runs `opkssh login kamiak` without opening Terminal. Complete the sign-in in
   the browser that opkssh opens, then return to the app. opkssh must already be
   installed and configured with the `kamiak` provider. The button waits up to
   five minutes, reports missing tools, failed sign-ins and timeouts, and never
   writes authentication output or credentials into the activity log.
2. Enter your Kamiak username and choose **Check connection**. The app verifies
   SSH, Slurm, the remote environment at `~/kikuchipyCUDA/KikuchiPyCUDA` and the installed source folder under `~/kikuchipyCUDA/dictionary-indexing-cuda`.
   It also loads `StdEnv`, Miniconda, GCC and CUDA, activates the indexing
   environment and checks its imports. The same check is repeated before upload.
   Every run uploads the app’s corrected Slurm launcher into its own scan folder
   and submits that copy, so an outdated cluster launcher is not reused. The
   installed scientific backend is not replaced. See the [HPC guide](../docs/HPC_GUIDE.md).
3. Browse for ANG and UP1 inputs. Native desktop file choosers open in front of
   Kamiak DI as independent, movable windows rather than fixed sheets. You can also paste full local paths. Use
   **Read phases from ANG header** after entering an ANG path manually.
4. Assign the first ANG phase and its phase- and voltage-matched SHT master.
   **Phase 2 is optional:** leave its master empty to run one phase, or choose a
   second, different SHT master and distinct ANG phase to compare two phases.
   Clear the second master using its × button to switch back to one phase.

A one-phase run can use a multiphase source ANG. The app uploads a temporary ANG
copy retaining calibration and coordinates but containing only the selected
phase, with every scan row assigned that phase. All patterns are indexed against
the selected master. The source file stays unchanged. This avoids the remote
export's automatic majority-phase label. Two-phase runs upload the original ANG
and merge per-phase matches using the selected original phase IDs.

## Resources and submission

Review the automatic RAM estimate, or set **RAM per phase** manually
(16–512 GB of system RAM; manual default 128 GB),
then **Sampling angle** (0.1–30°), **GPUs per phase** (1 or 2), and **Time limit**
(1–168 whole hours per phase). Defaults are 1°, one GPU and two hours. Smaller
angles create denser dictionaries; they are not a guarantee of angular accuracy.
Kamiak partition/allocation limits can reject requests. Two-phase runs request
these resources separately for each phase job. The dependent CPU merge job
retains its own 30-minute limit.

Review NPA: averaging neighboring patterns may improve signal quality while
reducing spatial resolution. **Review & submit** validates the selected inputs,
then shows the phase assignments and resource request for confirmation. Accepting
**Upload & submit** transfers the inputs and queues full-scan jobs. Keep the app
open through upload. Accepted job IDs remain visible even if a later step fails;
check them before retrying to avoid duplicate jobs.

## Jobs, receipts and results

- **Jobs & results → Refresh status** displays Slurm states, elapsed time and exit
  codes. Updates arrive through a continuous authenticated live feed while the app is
  open. Use **Live job monitoring** to pause remote checks, or **Check now** for
  an immediate check. The backend checks Slurm at most once every two seconds
  after the preceding check finishes, with backoff on errors. Refresh waits
  during uploads, downloads and other actions, and stops once all jobs are terminal.
  The run bar counts successfully completed jobs. Each phase also shows a
  matching progress bar from the total pattern count and latest cumulative
  counter per GPU in its Slurm log. Counts update at worker chunk boundaries;
  they include processed invalid patterns, and 100% matching still requires
  export and successful scheduler completion. Merge jobs have no pattern counter. The last
  successful check time is shown; refresh errors leave previous states visible.
- **Save receipt** downloads a JSON file containing the run folder, job IDs and
  resource settings, without credentials. **Open receipt** restores a run; saved
  completion states are not trusted.
- Choose a local folder and **Download results** after every recorded phase and
  merge job succeeds. The app rechecks remote completion before downloading.
  Results go into a new run folder; existing folders are never overwritten.
- Partial downloads remain on disk on failure. Choose a fresh destination to retry.
- **Activity log → Save log** exports troubleshooting details.
- Close the native window or use **Quit app** to stop the local service. The
  window refuses to close during transfers. Submitted cluster jobs continue
  independently. Opening the native app again focuses the existing window.

## Startup and development

The native package includes a pinned standalone Python runtime instead of using
Apple's old system Python. Startup logs are written to `$TMPDIR/Kamiak-DI-launch.log`.
A per-user temporary session file (permissions 0600 on macOS) supports reopening.
The local service listens on a random port on `127.0.0.1`; authenticated requests
use a per-session token and foreign web origins are rejected. Assets are bundled
and load without internet; an SSH connection is required for HPC operations.

For developers, from the repository root:

```bash
cd desktop/web
npm ci
npm run build
cd ../..
python3 desktop/kamiak_web.py
```

For the native shell, install its dependencies and run it in development:

```bash
npm ci --prefix desktop/shell
desktop/shell/node_modules/.bin/electron desktop/shell/main.cjs
```

Build the Apple-silicon native Mac package with the project's checksum-pinned
CPython archive:

```bash
node desktop/build_desktop.mjs /path/to/di-aarch64-apple-darwin.tar.gz
```

This packages the desktop shell, Python backend/runtime, compiled React interface,
merge helper and SHT database. `build_desktop.mjs` is the maintained native
React desktop packager.

React source is in `desktop/web/`; compiled `desktop/web-assets/` must be committed
alongside source changes. The previous Tk interface remains available as a
fallback with `python3 desktop/kamiak_di.py`.

The native source-checkout Mac launcher is built with:

```bash
cc -O2 -arch arm64 -arch x86_64 desktop/macos_launcher.c -o 'desktop/Kamiak DI.app/Contents/MacOS/KamiakDI'
```

The current native React desktop package is under `dist/native/`. Obsolete Tk
packages and their unused packaging/setup scripts have been removed from the
active project. Native launcher changes require re-signing the
source app locally. Development checks cover mocked SSH/Slurm commands, local
API access checks, phase selection and exports. Live Kamiak jobs and Windows
execution still need validation on their respective systems.

## Windows portable app

Build target: Windows x64 (Windows 10/11). Extract all of
`Kamiak-DI-Windows-x64.zip`, open the extracted `Kamiak DI-win32-x64` folder,
and double-click **Kamiak DI.exe**. Keep the entire folder together. Python,
Electron, the React interface and SHT database are bundled; Python and Node do
not need to be installed. OpenSSH (including scp) and your configured Kamiak
opkssh login are still required. This is an unsigned portable app, not an installer.
GPU indexing continues to run on Kamiak.

To reproduce the package, install the dependencies and build the UI:

```sh
npm ci --prefix desktop/web
npm run build --prefix desktop/web
npm ci --prefix desktop/shell
```

Download the Windows Python archive from
[python-build-standalone release 20261124](https://github.com/astral-sh/python-build-standalone/releases/tag/20261124):
`cpython-3.12.16+20261124-x86_64-pc-windows-msvc-install_only_stripped.tar.gz`.
The packager verifies its SHA-256 against the release's `SHA256SUMS`:
`96694b50dcfde13d56e40346ddaa552a9cd650290e9b933cecf83c1d82226960`.

```sh
node desktop/build_desktop.mjs --windows /path/to/windows-python.tar.gz
```

Output: `dist/native/Kamiak-DI-Windows-x64.zip`. Packaging works on Linux or
Windows with Python, Node 24 and tar available. On a managed Linux machine,
use a writable `XDG_CACHE_HOME` and `NODE_USE_ENV_PROXY=1` if its network requires
the environment proxy. Windows packaging does not require Wine.
The **Windows desktop app** GitHub Actions workflow builds the same zip and
smoke-tests the bundled Python service and React assets on Windows. Run it via
Actions → Windows desktop app → Run workflow. Native window interactions and
live cluster access still require a Windows user test.

## Out-of-memory jobs

`OUT_OF_MEMORY` is a failed system-RAM allocation, separate from GPU VRAM.
The React interface now sends an explicit `--mem` request for each phase and
records it in the run receipt. Increasing RAM can reduce available nodes or
increase queue time; 128 GB is not a guarantee for every scan.

These settings affect newly submitted jobs. Updating source does not update an
already installed native app or jobs already queued on Kamiak: rebuild/install
the app and update queued jobs separately. Older receipts remain readable.

Do not submit an entire two-phase run again just to replace one failed phase.
Keep the other phase, submit a replacement for the failed phase, and create a
replacement merge using both the updated dependency and updated result path.
See [recovery instructions](../docs/OOM_RECOVERY.md). Matching shards are retained,
but the current pipeline does not support automatic resume.

## Automatic memory management

New React submissions estimate system RAM from UP1 dimensions, float working
arrays, NPA/result buffers, a scratch margin, and a dictionary reserve. This is
an estimate, not a guarantee or a measurement of dictionary size. Review the
request, retry count and ceiling before submitting; if the estimate exceeds the
ceiling, submission is blocked. You can disable estimation and enter RAM manually.
Defaults: estimation enabled, one OOM retry, 256 GB per-phase ceiling. These are
submission limits, not a promise that the cluster can schedule those resources.

Jobs & results shows cgroup current/peak/limit bytes sampled every five seconds
inside the GPU job's Slurm step. Samples older than 20 seconds are labeled as
last samples. A missing cgroup reading is shown as unavailable; the optional
Slurm per-task MaxRSS fallback is labeled separately and is not total job RAM.
The high-usage warning starts at 85%. A running job's allocation is not resized.

Keep the app open with live job monitoring enabled for automatic recovery. On a confirmed
`OUT_OF_MEMORY`, only the affected phase restarts. Its request doubles up to the
ceiling and respects the retry limit. Its old shards remain; retries recompute,
not resume. Other failure types do not trigger memory retries. The merge is
replaced with both the new input paths and dependencies. Old blocked merges are
cancelled only after the replacement has been accepted.

Managed runs write a locked, atomic submission journal under their remote scan
folder. The app saves current receipts (including replacement IDs and history)
to `~/.kamiak-di/runs/`. Reopen that receipt to reconnect after a restart. Remote
state is authoritative; a restored receipt does not submit a duplicate initial
run. If an sbatch outcome is uncertain, automatic submission pauses permanently
for that pending journal entry. Check its timestamp, recorded command and unique
Slurm comment with a cluster administrator before reconciling it; never clear
it and retry without checking whether the job was accepted.

This applies to newly submitted managed runs. Existing queued jobs and old
receipts do not gain recovery or telemetry automatically. Install the rebuilt
app to use it; each managed submission uploads its controller, telemetry wrapper,
and launcher, so an installed scientific backend update is not required. Live
Kamiak cgroup paths, scheduling policies and end-to-end OOM recovery still need
a cluster acceptance test. Tests here use fake Slurm commands and synthetic
cgroups, never real submissions.

## Upload progress and live feed

Uploads show aggregate bytes sent, average transfer speed, an approximate ETA,
and the current input file. Input bytes are streamed through OpenSSH without
loading entire files into RAM. Percent stays below 100 until all remote file
sizes are verified. A failed transfer or failed verification prevents initial
job submission; partial remote uploads are retained for diagnosis, not resumed.
The managed controller requires a verified-upload readiness marker before it
can submit the initial jobs. Upload completion is separate from job acceptance
and scientific completion.

The browser keeps one authenticated streaming connection to `/api/events`.
Upload progress, job states, pattern counters, RAM readings and activity logs
arrive as server-sent events; the browser no longer polls `/api/state` or sends
automatic refresh actions. The session token travels in a request header, never
in the event URL. Disconnections show a reconnecting indicator, retry with
backoff, and receive a fresh state snapshot on reconnect. Unauthorized streams
ask the user to reopen the app.

Slurm does not push job events to the desktop: one backend watcher performs
bounded checks, regardless of how many live subscribers exist. Background
checks do not continually mark the interface busy. Foreground actions and
monitoring are serialized; monitoring pauses during transfers and other actions.
Pausing live job monitoring keeps the local event feed connected for uploads
and logs. Stopping the app stops monitoring; submitted cluster jobs continue.
