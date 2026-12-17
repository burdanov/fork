"""Export checked runs as lists of centers and periods. No GPU or packages required."""
import argparse
from collections import Counter
from itertools import product
import json
from math import lcm
from pathlib import Path

from centers import (ROOT, assign, balanced, centers, combine, common, compact, examples,
                     group_periods, normalize, orient, passes, phase_list, prime, three_centers,
                     three_exact, two_centers)


DATA = ROOT / "data"
RULES = ("В W оба периода каждой вилки получают один центр. В C их можно разделять. "
         "Индекс задаёт предельное число центров. C без индекса означает один общий центр.")
NAMES = {
    "M": "Свободные фазы",
    "C": "Один центр",
    "W2": "До двух центров, целые вилки",
    "C2": "До двух центров, раздельные проходы",
    "W3": "До трёх центров, целые вилки",
    "C3": "До трёх центров, раздельные проходы",
    "Q": "Только проходы с простыми периодами",
    "P": "Только вилки с двумя простыми периодами",
}


def period_set(k, model):
    if model == "P":
        return {q for q, i in passes(k) if prime(6*i-1) and prime(6*i+1)}
    if model == "Q":
        return {q for q, _ in passes(k) if prime(q)}
    return {q for q, _ in passes(k)}


def verify(row, *, zero=False):
    """Check the stored coordinates directly, including both free edges."""
    start = int(row["start"])
    ts = {}
    for group in row["centers"]:
        for q in group["periods"]:
            if q in ts:
                raise ValueError(f"repeated period {q}")
            ts[q] = int(group["t"])
    groups = group_periods(ts)
    if list(groups.items()) != [(int(c["t"]), c["periods"]) for c in row["centers"]]:
        raise ValueError("centers must be ordered by their least period")
    if zero:
        if start != 0:
            raise ValueError("expected a zero-based interval")
    else:
        period = lcm(*ts)
        other = balanced(1-row["length"]-start, period)
        if not ts or ts[min(ts)] != 0 or start != balanced(start, period) or abs(other) < abs(start):
            raise ValueError("expected the first center at zero and the nearest interval start")
        if row.get("reflected"):
            reverse = [(row["length"]-1-a-2*((q+1)//6)) % q
                       for q, a in zip(sorted(ts), row["phases"])]
            if int(row["source_start"]) != other or row["source_phases"] != reverse:
                raise ValueError("incorrect reflection of the source")
    for model in row["models"]:
        if set(ts) != period_set(row["k"], model):
            raise ValueError(f"wrong period set for {model}")
        if model in ("C", "P", "Q", "W2", "C2", "W3", "C3"):
            limit = int(model[-1]) if len(model) == 2 else 1
            if len(set(ts.values())) > limit:
                raise ValueError(f"too many centers for {model}")
        if model.startswith("W"):
            for i in range(1, row["k"]+1):
                if ts[6*i-1] != ts[6*i+1]:
                    raise ValueError(f"fork {i} is split in {model}")
    length = row["length"]
    periods = sorted(ts)
    if len(row["phases"]) != len(periods):
        raise ValueError(f"wrong number of phases in {row}")
    legacy_hits = set()
    for q, a in zip(periods, row["phases"]):
        i = (q+1)//6
        if not 0 <= a < q or (a + i + start - ts[q]) % q:
            raise ValueError(f"wrong phase for period {q} in {row}")
        for residue in (a, a+2*i):
            legacy_hits.update(range((residue+1) % q - 1, length+1, q))
    if legacy_hits != set(range(length)):
        raise ValueError(f"invalid run in old notation in {row}")
    # Check independently of the phase table and CRT reconstruction.
    for x in range(-1, length+1):
        hit = any(6*(start + x - t) % q in (1, q-1) for q, t in ts.items())
        if hit != (0 <= x < length):
            raise ValueError(f"bad cell at index {x} in {row}")


def families_934(first):
    """Generate the two sets of completions described in docs/free-15.md."""
    k, length, *second = map(int, (DATA / "alternative_15.txt").read_text().split())
    if (k, length) != (15, 934):
        raise ValueError("unexpected record for family B")
    # Put the original witness first. The two clauses are the only cells
    # not covered for every choice in the Cartesian product for A.
    specs = passes(k)
    for label, base, changes in (
        ("A", first, {85: [17, 45], 37: [30, 5], 53: [51, 16], 61: [31, 11], 79: [57, 31]}),
        ("B", second, {67: [42, 64]}),
    ):
        for values in product(*changes.values()):
            a = dict(zip(changes, values))
            if label == "A" and not ((a[37] == 5 or a[79] == 57) and
                                     (a[37] == 30 or a[61] == 31)):
                continue
            phases = [a.get(q, x) for (q, _), x in zip(specs, base)]
            count = 4 if label == "A" and a[85] == 17 else 5
            if len(centers(phases, True)) != count or len(centers(phases)) != count:
                raise ValueError(f"unexpected number of centers in family {label}")
            yield "Семейство " + label + (" · 4 центра" if count == 4 else " · 5 центров"), phases


def build():
    rows = []
    counts = Counter()

    def add(models, k, length, exact, coords, label, phases=None):
        source, original = normalize(*coords)
        s, ts, reflected = orient(source, original, length)
        counts[models[0], k] += 1
        row = dict(models=list(models), k=k, length=length, exact=exact,
                   start=str(s), variant=counts[models[0], k], label=label, reflected=reflected,
                   centers=[dict(t=str(t), periods=qs) for t, qs in group_periods(ts).items()])
        source_phases = phase_list(source, original)
        if phases is not None:
            if len(phases) != 2*k or source_phases != [
                    a for (q, _), a in zip(passes(k), phases) if q in ts]:
                raise ValueError(f"wrong source phases for k={k}")
        row["phases"] = phase_list(s, ts)
        if reflected:
            row.update(source_start=str(source), source_phases=source_phases)
        verify(row)
        rows.append(row)

    pairs, bounds, split_pairs = two_centers()
    triples, split_triples = three_centers(), three_centers(True)

    def coordinates(k, source, split=False):
        length, s, ts, phases = source[k]
        assignment = {q: ts[j if split else i-1] for j, (q, i) in enumerate(passes(k))}
        return s, assignment

    for k, (length, a) in sorted(examples().items()):
        if (k, length) == (15, 934):
            for label, v in families_934(a):
                add(["M"], k, length, False, assign(v), label, v)
            continue
        # Keep the original witnesses even when changing a phase saves a center.
        direct = assign(a)
        if k in triples and triples[k][0] == length:
            main = triples[k][3]
            add(["M"], k, length, k <= 13, coordinates(k, triples), "Три центра", main)
        else:
            main = compact(length, a) if k >= 13 else a
            add(["M"], k, length, k <= 13, direct if a == main else assign(main),
                "Целые вилки", main)
        if main != a:
            add(["M"], k, length, k <= 13, direct, "Другой набор фаз", a)
        if len(centers(a, True)) < len(set(direct[1].values())):
            if k in split_triples and split_triples[k][3] == a:
                separated = coordinates(k, split_triples, True)
            else:
                separated = assign(a, True)
            add(["M"], k, length, k <= 13, separated, "Раздельные проходы", a)

    common_rows = {}
    for line in (DATA/"common_center.txt").read_text().splitlines():
        k, length, *prime_phases = map(int, line.split())
        t, _, a = common(k, prime_phases)
        common_rows[k] = length, -t, a
        add(["C"], k, length, True, (-t, dict.fromkeys(period_set(k, "C"), 0)),
            "Общий центр", a)

    extra = {}
    for line in (DATA/"two_center_variants.txt").read_text().splitlines():
        k, length, *a = map(int, line.split())
        if length != pairs[k][0] or a == pairs[k][1] or a in extra.get(k, []):
            raise ValueError(f"obsolete or duplicate variant at k={k}")
        extra.setdefault(k, []).append(a)
    for k, (length, a) in sorted(pairs.items()):
        models = ["W2"] if k in split_pairs else ["W2", "C2"]
        if k < 7:
            models += ["W3", "C3"]
        for index, v in enumerate([a] + extra.get(k, []), 1):
            label = f"Вариант {index}" if k in extra else "Целые вилки"
            add(models, k, length, k not in bounds, assign(v), label, v)
    for k, (length, a) in sorted(split_pairs.items()):
        add(["C2"], k, length, False, assign(a, True), "Раздельные проходы", a)

    for k, (length, _, _, a) in sorted(triples.items()):
        shared = a == split_triples[k][3]
        models = ["W3", "C3"] if shared else ["W3"]
        add(models, k, length, three_exact(k, length, False), coordinates(k, triples), "Целые вилки", a)
        if (k, length) == (15, 921):
            # The two independent alternatives leave every center unchanged.
            _, ts = coordinates(k, triples)
            for u, v in ((40, 32), (62, 2), (40, 2)):
                shifts = {67: u, 89: v}
                other = [shifts.get(q, x) for (q, _), x in zip(passes(k), a)]
                s, period = 0, 1
                for (q, i), x in zip(passes(k), other):
                    s, period = combine((s, period), (ts[q]-x-i, q))
                add(models, k, length, False, (balanced(s, period), ts),
                    f"Фазы 67 и 89 · {u}, {v}", other)
        if not shared:
            length, _, _, v = split_triples[k]
            # The split witness attains the unrestricted maximum at k=13.
            add(["C3"], k, length, three_exact(k, length, True), coordinates(k, split_triples, True),
                "Раздельные проходы", v)

    for k, (length, s, a) in common_rows.items():
        add(["Q"], k, length, True, (s, dict.fromkeys(period_set(k, "Q"), 0)),
            "Простые периоды", a)

    # The prime-forks table in the notebook ends at k=10.
    for k in range(1, 11):
        if k <= 4:
            length, s, _ = common_rows[min(k, 3)]
        elif k <= 6:
            length, s = 44, 720702771
        elif k <= 9:
            length, s = 59, 555455103881
        else:
            length, s = 87, 2614481291427053
        add(["P"], k, length, True, (s, dict.fromkeys(period_set(k, "P"), 0)),
            "Оба периода простые")
    return rows


def minimize(rows):
    """Apply the exact placements computed by check_center_spans.py.

    The baseline is always rebuilt from source examples. This keeps --check
    fast and the original phase vector available in either orientation.
    """
    from check_center_spans import verify as verify_span
    saved = json.loads((DATA/"center_spans.json").read_text(encoding="utf-8"))
    multi = [row for row in rows if len(row["centers"]) > 1]
    if len(multi) != len(saved):
        raise ValueError("stale center spans, run scripts/check_center_spans.py --write")
    for r, entry in zip(multi, saved):
        verify_span(r, entry)
        best = entry["minimum"]
        if best["span"] >= entry["catalog_span"]:
            continue
        source_phases = r.get("source_phases", r["phases"])
        start = int(best["start"])
        ts = {q:g["t"] for g in best["centers"] for q in g["periods"]}
        if r["reflected"]:
            start = 1-r["length"]-start
            ts = {q:-t for q,t in ts.items()}
        start, ts = normalize(start, ts)
        if phase_list(start, ts) != source_phases:
            raise ValueError("minimization changed the phase vector")
        s, coords, reflected = orient(start, ts, r["length"])
        r.pop("source_start", None)
        r.pop("source_phases", None)
        r.update(start=str(s), reflected=reflected, phases=phase_list(s,coords),
                 centers=[dict(t=str(t),periods=qs) for t,qs in group_periods(coords).items()])
        if reflected:
            r.update(source_start=str(start), source_phases=source_phases)
        verify(r)
    return rows


def catalog(rows, *, album=False):
    """Keep one M record per phase vector, plus whole-fork choices in the album."""
    from check_center_spans import split_row

    examples = {}
    for r in rows:
        if r["models"] != ["M"]:
            continue
        phases = tuple(r["phases"])
        reflected = tuple((r["length"]-1-a-2*i) % q
                          for (q, i), a in zip(passes(r["k"]), phases))
        key = r["k"], r["length"], min(phases, reflected)
        examples.setdefault(key, []).append(r)
    counts = Counter()
    extra = []
    for group in examples.values():
        r = min(group, key=lambda row: len(row["centers"]))
        k = r["k"]
        if len(centers(r["phases"], True)) != len(r["centers"]):
            raise ValueError(f"nonminimal center count for M({k})")
        counts[k] += 1
        first = dict(r, variant=counts[k])
        if album and len(group) > 1:
            whole = next(row for row in group if row is not r)
            n = len(whole["centers"])
            if (len(group) != 2 or n <= len(r["centers"]) or split_row(whole)
                    or len(centers(whole["phases"])) != n):
                raise ValueError(f"unexpected whole-fork assignment for M({k})")
            first.update(phaseSet=counts[k], scheme="C")
            extra.append(dict(whole, phaseSet=counts[k], scheme="W",
                              label="Целые вилки", reversedOrder=whole["phases"] != r["phases"]))
        yield first
    # Append alternatives so existing links to other witnesses keep their indices.
    for r in extra:
        counts[r["k"]] += 1
        yield dict(r, variant=counts[r["k"]])
    yield from (r for r in rows if r["models"] != ["M"])


def phase_lines(r):
    if r["models"][0] in ("Q", "P"):
        yield "Периоды = " + str(sorted(q for c in r["centers"] for q in c["periods"]))
    yield "Фазы = " + str(r["phases"])


def zero_text(rows):
    """A copyable list. The interval always starts at zero."""
    out = ["Центр → периоды. Покрыты клетки от 0 до L − 1.",
           "Фазы даны по возрастанию периодов от первой клетки отрезка.",
           "Группы идут по наименьшему периоду.",
           "Знак = означает точный максимум длины, ≥ даёт нижнюю границу.", RULES, ""]
    out.extend(f"{model} — {name}" for model, name in NAMES.items())
    for r in rows:
        sign = "=" if r["exact"] else "≥"
        out.extend(["", "  ".join(f"{m}({r['k']}) {sign} {r['length']}" for m in r["models"])
                    + "  ·  " + r["label"]])
        groups = []
        for c in r["centers"]:
            t = balanced(int(c["t"]) - int(r["start"]), lcm(*c["periods"]))
            groups.append(dict(t=str(t), periods=c["periods"]))
            out.append(str(t) + " → " + ", ".join(map(str, c["periods"])))
        out.extend(phase_lines(r))
        verify(dict(r, start="0", centers=groups), zero=True)
    return "\n".join(out) + "\n"


def markdown(rows):
    out = [
        "# Центры и периоды вилок",
        "",
        "[Открыть интерактивный альбом](https://burdanov.github.io/fork/) · "
        "[Автономный HTML](center_catalog.html) · "
        "[Все отрезки с началом в нуле](../data/centers_zero.txt) · "
        "[Данные JSON](../data/center_records.json) · [Метод](centers.md)",
        "",
        "В каждой записи дано начало отрезка `s`. Далее слева стоит центр `t`, "
        "справа перечислены назначенные ему периоды `q`. Покрыты все клетки от `s` "
        "до `s + L − 1` включительно. Обе соседние клетки свободны.",
        "",
        "Группы отсортированы по наименьшему периоду. У периода 5 центр всегда 0. "
        "Когда первая вилка разделена, группа периода 7 идёт второй. Для фиксированных "
        "центров сравниваем начала `s` и `1 − L − s` с точностью до НОК всех периодов "
        "и берём начало с наименьшим модулем. При отражении все центры меняют знак, "
        "а фазы переходят в `(L − 1 − a − 2i) mod q`. Если модули начал равны, сохраняем исходное направление.",
        "",
        "Период `q` при центре `t` покрывает клетку `x`, если "
        "`6(x − t) ≡ ±1 (mod q)`. Два периода одной вилки равны `6i − 1` и `6i + 1`. "
        "Для записи с началом в нуле берём `i = ⌊(q + 1)/6⌋` "
        "и фазу `a = (t − s − i) mod q`.",
        "",
        "Список фаз упорядочен по возрастанию периодов `5, 7, 11, 13, …` независимо "
        "от группировки по центрам. Фаза задаёт первый зубец, второй имеет остаток "
        "`(a + 2i) mod q`. Для Q и P показаны только оставленные периоды и их фазы.",
        "",
        "Чтобы получить отрезок с началом в нуле, вычитаем `s` из каждого центра. "
        "Для краткости каждый такой центр можно заменить ближайшим к нулю числом "
        "в том же классе по модулю НОК его периодов.",
        "",
        "Знак **=** означает доказанный максимум длины, **≥** даёт нижнюю границу. "
        "Перечислены сохранённые примеры. Другие расстановки той же длины тоже возможны. "
        "Во всех столбцах, включая Q и P, берём первые k вилок и затем применяем ограничения модели.",
        "",
        RULES + " Например, в C3(14) периоды 5 и 7 назначены разным центрам. "
        "Те же фазы можно записать для целых вилок с четырьмя центрами. "
        "В M для каждого набора фаз выбрана запись с наименьшим числом центров.",
        "",
    ]
    sections = [("M",), ("C",), ("W2", "C2"), ("W3", "C3"), ("Q",), ("P",)]
    for models in sections:
        head = " и ".join(models)
        out.append(f"- [{head}](#{'-и-'.join(models).lower()}) — "
                   + ". ".join(NAMES[m] for m in models) + ".")
    for models in sections:
        out.extend(["", "## " + " и ".join(models), ""])
        selected = sorted((r for r in rows if any(m in r["models"] for m in models)),
                          key=lambda r: (r["k"], r["variant"]))
        for r in selected:
            sign = "=" if r["exact"] else "≥"
            names = ", ".join(f"{m}({r['k']}) {sign} {r['length']}"
                              for m in models if m in r["models"])
            out.extend([f"**{names}** · {r['label']}", "", "```text", "s = " + r["start"]])
            width = max(len(c["t"]) for c in r["centers"])
            for c in r["centers"]:
                out.append(c["t"].rjust(width) + " → " + ", ".join(map(str, c["periods"])))
            out.extend(phase_lines(r))
            out.extend(["```", ""])
    return "\n".join(out)


def preview(rows):
    """Render the same 674 cells as #M-13 in a static GitHub preview."""
    row = next(r for r in rows if "M" in r["models"] and r["k"] == 13)
    colors = ("#007b6b", "#cc7026", "#576bc2")
    if len(row["centers"]) != len(colors) or row["length"] != 674:
        raise ValueError("update the album preview for the new M(13) example")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 192" role="img">',
        '<title>Покрытие 674 клеток тремя центрами для 13 вилок</title>',
        '<rect width="960" height="192" rx="14" fill="#f3f7f5"/>',
        '<g fill="#162f36" font-family="Segoe UI,Arial,sans-serif">',
        '<text x="30" y="39" font-size="24" font-weight="bold">M(13) = 674</text>',
        '<text x="930" y="38" text-anchor="end" fill="#006858" font-size="18">Открыть альбом →</text>',
    ]
    for i, c in enumerate(row["centers"]):
        x = 278 + 142*i
        svg.append(f'<circle cx="{x}" cy="32" r="6" fill="{colors[i]}"/>')
        svg.append(f'<text x="{x+14}" y="38" font-size="17">t = {c["t"]}</text>')
    paths = [[] for _ in colors]
    for offset in range(row["length"]):
        position = int(row["start"]) + offset
        hits = [i for i, c in enumerate(row["centers"]) if any(
            (6*(position-int(c["t"]))) % q in (1, q-1) for q in c["periods"])]
        if not hits:
            raise ValueError(f"uncovered cell in preview at {offset}")
        y, x = divmod(offset, 75)
        for j, i in enumerate(hits):
            left = 30 + 12*x + 10*j//len(hits)
            right = 30 + 12*x + 10*(j+1)//len(hits)
            paths[i].append(f"M{left} {60+12*y}h{right-left}v10H{left}z")
    for color, parts in zip(colors, paths):
        svg.append(f'<path fill="{color}" d="{"".join(parts)}"/>')
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the saved files without writing")
    args = parser.parse_args()
    # Source coordinates are needed only to verify the normalization.
    placements = [{key: value for key, value in row.items()
                   if key not in {"reflected", "source_start", "source_phases"}}
                  for row in minimize(build())]
    rows = list(catalog(placements))
    album = list(catalog(placements, album=True))
    template = Path(__file__).with_name("center_catalog.html.in").read_text(encoding="utf-8")
    if template.count("PLACEHOLDER_RECORDS") != 1:
        raise ValueError("the HTML template needs exactly one data placeholder")
    raw = json.dumps(rows, ensure_ascii=False, indent=2)
    embedded = json.dumps(album, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    files = {
        DATA / "center_records.json": raw + "\n",
        DATA / "centers_zero.txt": zero_text(rows),
        ROOT / "docs" / "center-records.md": markdown(rows),
        ROOT / "docs" / "album.svg": preview(rows),
        ROOT / "docs" / "center_catalog.html": template.replace("PLACEHOLDER_RECORDS", embedded),
    }
    for path, content in files.items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"stale file {path}, run scripts/export_centers.py")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    for item in json.loads((DATA / "center_records.json").read_text(encoding="utf-8")):
        verify(item)
    keys = {(m, r["k"]) for r in rows for m in r["models"]}
    print(f"Checked {len(rows)} records for {len(keys)} model/k pairs in {len(files)} files.")


if __name__ == "__main__":
    main()
