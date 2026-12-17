"""Read the M(13) radius-one window ledger. Never start, pause or resume a search."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time

import run_free_13_windows as runner

w = runner.windows
ROOT = w.base.ROOT / "checkpoints"


def setup(prior, cpu):
    original = w.base.PivotProblem(675)
    excluded = w.prior_exclusions(original, prior, cpu)
    _, plan, _ = w.build_plan(original, excluded)
    return plan, runner.signature(original, excluded, plan)


def report(path, plan, stamp, cpu):
    # The writer appends a complete line and flushes it after each decision.
    # Retry a read racing a write without altering the file.
    for retry in range(3):
        try:
            done, witness = runner.read_ledger(path, stamp, plan, cpu)
            break
        except json.JSONDecodeError:
            if retry == 2:
                raise
            time.sleep(0.1)
    if witness is not None:
        return "Найдено покрытие длины не менее 675. Фазы " + " ".join(map(str, witness)), True
    counts = Counter()
    with path.open(encoding="utf-8") as file:
        for _ in range(len(done)):
            rec = json.loads(file.readline())
            counts[rec["backend"]] += 1
            counts["states"] += rec["nodes"]
    if counts["cpu"]+counts["gpu"] != len(done):
        raise ValueError("the ledger changed during a read")
    updated = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m %H:%M:%S")
    total = len(plan)
    status = (f"{updated}  {len(done):4d}/{total}  {100*len(done)/total:6.2f}%  "
              f"CPU {counts['cpu']:4d}  GPU {counts['gpu']:4d}  "
              f"Осталось {total-len(done):4d}  Узлов {counts['states']/1e9:7.2f} млрд")
    if len(done) == total:
        return status + "\nВсе окна исключены. Покрытия длины 675 нет.", True
    return status, False


def default_folder():
    fresh = ROOT/"repeat13"
    original = ROOT/"free13-windows"
    if not fresh.exists() and (original/"completed.jsonl").is_file():
        return original
    return fresh


def ledger_plan(path, prior, cpu):
    plan, stamp = setup(prior, cpu)
    # The original run used a separate ledger of 48 pivot exclusions. A
    # fresh run in the same folder can have the full plan instead.
    old = ROOT/"free13-fast/completed.jsonl"
    if prior is None and path.parent.resolve() == ROOT/"free13-windows" and old.is_file():
        with path.open(encoding="utf-8") as file:
            if json.loads(file.readline())["signature"] != stamp:
                return setup(old, cpu)
    return plan, stamp


def monitor(folder, prior, cpu, watch):
    if folder.exists() and not folder.is_dir():
        raise ValueError("--folder должен указывать на каталог с completed.jsonl")
    path = folder/"completed.jsonl"
    print(f"Журнал M(13)  {path}", flush=True)
    if watch:
        print("M(13)   Обновление каждые 5 с. Ctrl+C закрывает только просмотр.", flush=True)
        print("Время последней записи. Процент по числу окон, их сложность разная.", flush=True)
    previous = None
    plan = None
    while True:
        if plan is None and (not path.is_file() or not path.stat().st_size):
            if not watch:
                raise ValueError("Нет записей. Проверьте --folder или дождитесь первого окна.")
            status, finished = "Ожидание первой записи...", False
        else:
            if plan is None:
                plan, stamp = ledger_plan(path, prior, cpu)
            status, finished = report(path, plan, stamp, cpu)
        if (folder/"pause").exists() and not finished:
            status += "  Запрошена пауза"
        if status != previous:
            print(status, flush=True)
            previous = status
        if finished or not watch:
            break
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="directory with completed.jsonl (default: "
                        "checkpoints/repeat13, falling back to checkpoints/free13-windows)")
    parser.add_argument("--prior", type=Path, help="pivot ledger, only if used by the search")
    parser.add_argument("--cpu", type=Path, default=w.default_cpu(),
                        help="original CPU executable for checking hybrid logs")
    parser.add_argument("--watch", action="store_true", help="wait for a log and refresh every five seconds")
    args = parser.parse_args()
    try:
        monitor(args.folder or default_folder(), args.prior, args.cpu, args.watch)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Ошибка проверки журнала M(13). {error}\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
