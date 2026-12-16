"""Write the task directories the gate should check, one per line.

    python select_tasks.py --glob 'tasks/*' --out tasks.txt [--changed changed-files.txt]

Without --changed: every directory matching the glob that holds a task.toml. With --changed (a
file of changed paths, one per line, e.g. from the PR files API): only the task directories those
paths fall under, and only if they still exist (a PR that deletes a task has nothing to check).
Directory names with characters outside [A-Za-z0-9_.@+=,-] are skipped with a warning.
"""

import argparse
import glob
import os

from gauntlet.gate.github import find_task_dirs, is_task_dir, safe_rel_path, task_dirs_from_files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--glob", default="tasks/*")
    ap.add_argument("--changed", help="File listing changed paths, one per line.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = os.getcwd()
    pattern = args.glob.strip().strip("/")
    if args.changed:
        with open(args.changed, encoding="utf-8") as fh:
            files = [line.strip() for line in fh if line.strip()]
        dirs = [d for d in task_dirs_from_files(files, pattern) if is_task_dir(root, d)]
    else:
        dirs = find_task_dirs(root, pattern)
    for full in glob.glob(os.path.join(root, *pattern.split("/"))):
        rel = os.path.relpath(full, root).replace(os.sep, "/")
        if os.path.isfile(os.path.join(full, "task.toml")) and not safe_rel_path(rel):
            print("::warning::Skipping {!r}: unsupported characters in the directory name.".format(rel))
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("".join(d + "\n" for d in dirs))
    print("Task directories to check ({}): {}".format(len(dirs), ", ".join(dirs) or "none"))


if __name__ == "__main__":
    main()
