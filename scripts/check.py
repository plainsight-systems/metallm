"""Local verification for metallm. Run through scripts/check.sh for LLVM 22."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HOST = ("debug", "release", "sanitize")
CPUS = os.cpu_count() or 1


def run(*command):
    print("+", *command, flush=True)
    subprocess.run(command, check=True)


def host_tests(preset, jobs, targets=(), pattern=None):
    run("cmake", "--preset", preset)
    build = ["cmake", "--build", "--preset", preset]
    if targets:
        build.extend(["--target", *targets])
    run(*build)
    tests = ["ctest", "--preset", preset, "-j", str(jobs)]
    if pattern:
        tests.extend(["-R", pattern])
    run(*tests)


def sources(preset):
    database = ROOT / "build" / preset / "compile_commands.json"
    files = set()
    for entry in json.loads(database.read_text()):
        path = (Path(entry["directory"]) / entry["file"]).resolve()
        if not path.is_relative_to(ROOT):
            continue
        relative = path.relative_to(ROOT)
        if relative.parts[0] in {"apps", "benchmarks", "src", "tests", "tools"}:
            files.add(relative)
    if not files:
        sys.exit(f"No project sources in {database}")
    return files


def lint(presets, jobs):
    # Use one host command per source. Check diagnostic-only sources and
    # instrumentation sites with the actual diagnostic definitions as well.
    host = {}
    for preset in presets:
        for path in sources(preset):
            host.setdefault(path, preset)
    work = list(host.items())
    for path in sources("diagnostic"):
        if path not in host or b"METALLM_DIAG" in path.read_bytes():
            work.append((path, "diagnostic"))

    sdk = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True
    ).strip()

    def analyze(path, preset):
        return subprocess.run(
            ["clang-tidy", "-p", f"build/{preset}", f"--extra-arg=-isysroot{sdk}", path],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    started = time.monotonic()
    failed = 0
    print(f"clang-tidy: {len(host)} host + {len(work) - len(host)} diagnostic, "
          f"{jobs} workers", flush=True)
    # Start large translation units first to avoid a long tail of test files.
    work.sort(key=lambda item: item[0].stat().st_size, reverse=True)
    with ThreadPoolExecutor(jobs) as pool:
        pending = {pool.submit(analyze, *item): item for item in work}
        for future in as_completed(pending):
            result = future.result()
            if result.returncode:
                path, preset = pending[future]
                print(f"{preset}: {path}\n{result.stdout}", file=sys.stderr)
                failed += 1
    print(f"clang-tidy: {failed} failed in {time.monotonic()-started:.1f}s")
    if failed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(prog="scripts/check.sh", description=__doc__)
    levels = parser.add_subparsers(dest="level", required=True)
    edit = levels.add_parser("edit", help="Build and test affected Debug contracts")
    edit.add_argument("--target", nargs="+", help="Test executable targets to build")
    edit.add_argument("-R", "--regex", help="CTest name pattern")
    complete = levels.add_parser("complete", help="Check a finished assignment")
    complete.add_argument("--release", action="store_true", help="Also test Release")
    complete.add_argument("--sanitize", action="store_true", help="Also test ASan/UBSan")
    complete.add_argument("--alloc", action="store_true", help="Run allocation diagnostics")
    push = levels.add_parser("pre-push", help="Full local checks, GPU and external oracle")
    push.add_argument("--oracle", required=True, nargs=argparse.REMAINDER, metavar="COMMAND",
                      help="External comparison command and arguments, supplied last")
    for level in (edit, complete, push):
        level.add_argument("-j", "--jobs", type=int, help="Host test and lint concurrency")

    # Keep existing single-preset invocations usable.
    argv = sys.argv[1:] or ["complete"]
    single = argv[0] if argv[0] in HOST else None
    args = parser.parse_args(["complete", *argv[1:]] if single else argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("jobs must be positive")
    test_jobs = args.jobs or min(8, CPUS)
    if args.level == "edit":
        if args.target and not args.regex:
            edit.error("pair --target with -R to select tests from the rebuilt targets")
        host_tests("debug", test_jobs, args.target, args.regex)
        return

    pushing = args.level == "pre-push"
    if pushing and not args.oracle:
        push.error("an external inference comparison is required: --oracle COMMAND [ARGS...]")
    presets = [single or "debug"]
    if pushing or args.release:
        presets.append("release")
    if pushing or args.sanitize:
        presets.append("sanitize")

    run("./scripts/check-mcp.sh", "--config-only")
    run("./scripts/format.sh", "--check")
    for preset in dict.fromkeys(presets):
        host_tests(preset, test_jobs)
    run("cmake", "--preset", "diagnostic")
    targets = ["run_alloc_diag"] if pushing or args.alloc else [
        "metallm_alloc_diag", "metallm_alloc_interpose"
    ]
    run("cmake", "--build", "--preset", "diagnostic", "--target", *targets)
    lint(presets, args.jobs or min(12, CPUS))
    if pushing:
        run("ctest", "--preset", "gpu-debug")
        print("+ external inference comparison", flush=True)
        subprocess.run(args.oracle, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except OSError as exc:
        sys.exit(str(exc))
