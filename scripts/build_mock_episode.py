"""
Dựng một tập "chữa đề thi thử" từ dữ liệu đề + lời giảng (cảnh vẽ ở core/episodes/_mockexam.py).

    python scripts/build_mock_episode.py <plan.json> <exams.json>

plan.json (lời giảng, giữ riêng trên máy):
  {"module": "ccarp_m1a", "exam": "mock1", "total": 70,
   "case_titles": {"x1_c09": "Stonegate Development Partners", ...},
   "intro": [{"say", "line"?, "color"?}], "closing": [{"say", "line"?, "color"?}],
   "intro_title": [big, sub], "closing_title": [big, sub],
   "questions": [{"n": 1, "case": [...], "stem": [...], "opts": str, "answer": [...], "wrong": [...], "tip": {...}}]}
exams.json: danh sách đề, mỗi đề {"id", "cases": {key: {"en"}}, "qs": [{"domain", "caseKey", "stem", "options", "answer"}]}

Ra (cả ba đều KHÔNG commit — nội dung đề có bản quyền, xem .gitignore):
  core/episodes/<module>_vi.txt          kịch bản, mỗi phần của một câu là một đoạn
  core/episodes/<module>.py              BOARD + mỗi cảnh một hàm
  core/episodes/private/<module>.json    dữ liệu đề + lời giảng mà các cảnh đọc
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.script_reader import split_script  # noqa: E402

EP_DIR = ROOT / "core" / "episodes"


def one_sentence(text: str, where: str) -> str:
    text = " ".join(str(text).split())
    pieces = split_script(text)
    if len(pieces) != 1:
        raise SystemExit(f"{where}: phải đúng một câu, đang tách thành {len(pieces)}: {text!r}")
    return text


def main():
    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    exams = {e["id"]: e for e in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))}
    exam, module, total = exams[plan["exam"]], plan["module"], plan["total"]

    paragraphs: list[list[str]] = []
    board: list[tuple[int, str]] = []
    count = 0

    def scene(name: str, groups: list[list[str]]):
        nonlocal count
        board.append((count, name))
        for g in groups:
            if g:
                paragraphs.append(g)
                count += len(g)

    scene("intro", [[one_sentence(x["say"], f"intro[{i}]") for i, x in enumerate(plan["intro"])]])
    qs_out, ps_out = [], []
    for p in plan["questions"]:
        n = p["n"]
        src = exam["qs"][n - 1]
        q = {"n": n, "domain": src["domain"], "stem": src["stem"], "options": src["options"], "answer": src["answer"],
             "case": exam["cases"][src["caseKey"]]["en"] if p.get("case") else "",
             "case_title": plan.get("case_titles", {}).get(src["caseKey"], "")}
        for w in p["wrong"]:
            if w["key"] in src["answer"]:
                raise SystemExit(f"Q{n}: {w['key']} là đáp án đúng, không phải đáp án sai")
        if sorted(w["key"] for w in p["wrong"]) != sorted(o["key"] for o in src["options"] if o["key"] not in src["answer"]):
            raise SystemExit(f"Q{n}: phần wrong phải nói đủ các lựa chọn sai")
        tag = f"Q{n}"
        groups = [
            [one_sentence(x["say"], f"{tag}.case") for x in p.get("case", [])],
            [one_sentence(x["say"], f"{tag}.stem") for x in p["stem"]],
            [one_sentence(p["opts"], f"{tag}.opts")] + [one_sentence(x["say"], f"{tag}.answer") for x in p["answer"]],
            [one_sentence(x["say"], f"{tag}.wrong") for x in p["wrong"]] + [one_sentence(p["tip"]["say"], f"{tag}.tip")],
        ]
        scene(f"q{n}", groups)
        qs_out.append(q)
        ps_out.append(p)
    scene("closing", [[one_sentence(x["say"], f"closing[{i}]") for i, x in enumerate(plan["closing"])]])

    script = "\n".join(" ".join(g) for g in paragraphs) + "\n"
    if len(split_script(script)) != count:
        raise SystemExit(f"đếm câu lệch: {len(split_script(script))} != {count}")

    (EP_DIR / "private").mkdir(exist_ok=True)
    data = {"total": total, "q": qs_out, "p": ps_out, "intro": plan["intro"], "closing": plan["closing"],
            "intro_title": plan["intro_title"], "closing_title": plan["closing_title"]}
    (EP_DIR / "private" / f"{module}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (EP_DIR / f"{module}_vi.txt").write_text(script, encoding="utf-8")

    lines = [
        f'"""Tập chữa đề {plan["exam"]} (sinh bởi scripts/build_mock_episode.py, không commit)."""',
        "import json, sys",
        "from pathlib import Path",
        "",
        "sys.path.insert(0, str(Path(__file__).resolve().parent))",
        "import _mockexam as _m  # noqa: E402",
        "",
        f'_D = json.loads((Path(__file__).resolve().parent / "private" / "{module}.json").read_text(encoding="utf-8"))',
        "",
        f"BOARD = {board!r}",
        "",
        "",
        "def _card(sc, k, title, items):",
        "    lines, at = [], 0",
        "    for x in items:",
        "        if x.get('line'):",
        "            lines.append((at, x['line'], x.get('color', 'INK')))",
        "        at += 1",
        "    _m.title_card(sc, k, title[0], title[1], lines)",
        "",
        "",
        "def intro(sc, s, k):",
        "    _card(sc, k, _D['intro_title'], _D['intro'])",
        "",
        "",
        "def closing(sc, s, k):",
        "    _card(sc, k, _D['closing_title'], _D['closing'])",
        "",
    ]
    for idx, q in enumerate(qs_out):
        lines += ["", f"def q{q['n']}(sc, s, k):", f"    _m.question(sc, s, k, _D['q'][{idx}], _D['p'][{idx}], _D['total'])", ""]
    (EP_DIR / f"{module}.py").write_text("\n".join(lines), encoding="utf-8")
    from core.explainer import estimate_timings

    t = estimate_timings([s for _, s in split_script(script)])
    gap = t[-1][1] / 81
    starts = [t[i][0] for i, _ in board]
    short = [board[j][1] for j in range(1, len(board)) if starts[j] - starts[j - 1] < max(3, gap)]
    print(f"{module}: {len(board)} cảnh, {count} câu, ~{t[-1][1] / 60:.1f} phút; khoảng cách tối thiểu {gap:.1f}s")
    if short:
        print("CẢNH QUÁ GẦN CẢNH TRƯỚC (sẽ bị gộp):", short)


if __name__ == "__main__":
    main()
