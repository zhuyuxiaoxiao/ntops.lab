"""Parse and validate the supplied NineToothed contest workbook using stdlib."""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile


EXPECTED_COMMIT = "17b1dbd602fbbc84f35a5d37849becf6d8d72532"
DEFAULT_INPUT = Path("/home/yulinlin/snap/firefox/common/赛题1-2-算子测试清单.xlsx")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
HEADERS = {
    "B": "算子编号", "C": "类别", "D": "算子", "E": "平台",
    "F": "输入形状", "G": "数据类型", "H": "布局及其他参数", "I": "验证脚本链接",
}
DTYPE_BYTES = {
    "bool": 1, "uint8": 1, "int8": 1, "int16": 2,
    "float16": 2, "bfloat16": 2, "int32": 4, "float32": 4,
    "int64": 8, "float64": 8,
}


def element_text(element):
    if element is None:
        return ""
    return "".join(item.text or "" for item in element.findall(".//m:t", NS))


def read_workbook(path):
    """Return sheet names and sparse rows, retaining physical Excel row numbers."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [element_text(item) for item in root.findall("m:si", NS)]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.get("Id"): item.get("Target") for item in relationships}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheets = {}
        for sheet in workbook.findall("m:sheets/m:sheet", NS):
            target = targets[sheet.get(REL_ID)]
            filename = (
                target.lstrip("/") if target.startswith("/")
                else posixpath.normpath(posixpath.join("xl", target))
            )
            root = ET.fromstring(archive.read(filename))
            rows = []
            for row in root.findall("m:sheetData/m:row", NS):
                cells = {}
                for cell in row.findall("m:c", NS):
                    reference = cell.get("r", "")
                    column = re.sub(r"[0-9]+$", "", reference)
                    kind = cell.get("t")
                    if kind == "inlineStr":
                        value = element_text(cell.find("m:is", NS))
                    else:
                        value = cell.findtext("m:v", default="", namespaces=NS)
                        if kind == "s" and value:
                            value = shared[int(value)]
                    cells[column] = value
                rows.append({"row": int(row.get("r")), "cells": cells})
            sheets[sheet.get("name")] = rows
        return sheets


def parse_shapes(text):
    if text.startswith("无输入张量"):
        return []
    parts = text.split("；") if text.startswith("#") else [text]
    shapes = []
    for index, part in enumerate(parts, start=1):
        if text.startswith("#"):
            match = re.fullmatch(r"#([0-9]+)\s+(\([^\n]*\))", part.strip())
            if match is None or int(match.group(1)) != index:
                raise ValueError(f"Unsupported indexed input shape: {text!r}")
            part = match.group(2)
        value = ast.literal_eval(part)
        if not isinstance(value, tuple) or any(type(dim) is not int or dim < 0 for dim in value):
            raise ValueError(f"Unsupported input shape: {text!r}")
        shapes.append(list(value))
    return shapes


def parse_dtypes(text, count):
    if text.startswith("#"):
        values = []
        for index, part in enumerate(text.split("；"), start=1):
            match = re.fullmatch(r"#([0-9]+)\s+([a-zA-Z][a-zA-Z0-9_]*)", part.strip())
            if match is None or int(match.group(1)) != index:
                raise ValueError(f"Unsupported indexed input dtype: {text!r}")
            values.append(match.group(2))
        if len(values) != count:
            raise ValueError(f"Input shape/dtype counts differ: {text!r}")
    else:
        values = [text.strip()] * count
    for dtype in values:
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"Unsupported dtype {dtype!r}")
    return values


def build_plan(workbook_path, repo):
    workbook_path = workbook_path.expanduser().resolve(strict=True)
    repo = repo.expanduser().resolve(strict=True)
    sheets = read_workbook(workbook_path)
    sheet_name = "算子清单"
    rows = sheets[sheet_name]
    headers = [item for item in rows if all(item["cells"].get(col) == name for col, name in HEADERS.items())]
    if len(headers) != 1:
        raise ValueError("Expected exactly one matching contest header row")
    header_row = headers[0]["row"]
    manifest_file = repo / "src/ntops_lab/operator_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    by_name = {item["op"]: item for item in manifest}
    if len(by_name) != len(manifest):
        raise ValueError("Manifest contains duplicate operator names")
    cases = []
    for row in rows:
        if row["row"] <= header_row:
            continue
        cells = row["cells"]
        case_id = cells.get("B", "").strip()
        if not re.fullmatch(r"NTOPS-[0-9]{4}", case_id):
            if any(cells.get(col, "").strip() for col in HEADERS):
                raise ValueError(f"Unexpected non-case data at {sheet_name} row {row['row']}")
            continue
        operator = cells.get("D", "").strip()
        if operator not in by_name:
            raise ValueError(f"Unknown operator {operator!r} at row {row['row']}")
        record = by_name[operator]
        if cells.get("C") != record["category"]:
            raise ValueError(f"Category mismatch for {operator}")
        spec_file = "src/ntops_lab/testing/" + record["file"].replace("kernels/", "specs/", 1)
        expected_url = f"https://github.com/InfiniTensor/ntops.lab/blob/{EXPECTED_COMMIT}/{spec_file}"
        if cells.get("I") != expected_url:
            raise ValueError(f"Validation link mismatch for {operator}")
        if not (repo / spec_file).is_file():
            raise ValueError(f"Validation spec missing: {spec_file}")
        shapes = parse_shapes(cells["F"])
        dtypes = parse_dtypes(cells["G"], len(shapes))
        input_bytes = sum(math.prod(shape) * DTYPE_BYTES[dtype] for shape, dtype in zip(shapes, dtypes))
        cases.append({
            "case_id": case_id,
            "operator": operator,
            "category": record["category"],
            "platform": cells["E"],
            "input_shapes": cells["F"],
            "dtypes": cells["G"],
            "parameters": cells["H"],
            "validation_url": cells["I"],
            "spec_file": spec_file,
            "spec_module": "ntops_lab.testing." + record["file"].replace("kernels/", "specs/", 1)[:-3].replace("/", "."),
            "kernel_file": "src/ntops_lab/" + record["file"],
            "source_row": row["row"],
            "source_cells": {col: cells.get(col, "") for col in HEADERS},
            "expected_input_shapes": shapes,
            "expected_input_dtypes": dtypes,
            "declared_input_tensor_bytes": input_bytes,
        })
    names = [case["operator"] for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("Workbook contains duplicate operators")
    if set(names) != set(by_name):
        raise ValueError(f"Workbook/manifest mismatch; missing={sorted(set(by_name) - set(names))}")
    ids = [case["case_id"] for case in cases]
    if ids != [f"NTOPS-{index:04d}" for index in range(1, len(cases) + 1)]:
        raise ValueError("Workbook case IDs are not unique and consecutive in row order")
    if len(cases) != 1124 or any(case["platform"] != "六平台" for case in cases):
        raise ValueError("Unexpected contest case count or platform designation")
    return {
        "schema_version": 1,
        "source_path": str(workbook_path),
        "source_sha256": hashlib.sha256(workbook_path.read_bytes()).hexdigest(),
        "sheet": sheet_name,
        "header_row": header_row,
        "workbook_sheets": list(sheets),
        "expected_ntops_commit": EXPECTED_COMMIT,
        "manifest_path": str(manifest_file),
        "manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
        "summary": {
            "case_count": len(cases),
            "unique_operator_count": len(set(names)),
            "category_counts": dict(sorted(Counter(case["category"] for case in cases).items())),
            "dtype_text_counts": dict(sorted(Counter(case["dtypes"] for case in cases).items())),
            "platform_counts": dict(Counter(case["platform"] for case in cases)),
            "unique_shape_text_count": len({case["input_shapes"] for case in cases}),
            "unique_dtype_text_count": len({case["dtypes"] for case in cases}),
            "unique_parameter_text_count": len({case["parameters"] for case in cases}),
            "maximum_declared_input_tensor_bytes": max(case["declared_input_tensor_bytes"] for case in cases),
        },
        "cases": cases,
    }


def render_summary(plan):
    summary = plan["summary"]
    lines = [
        "# 算子测点清单核验", "",
        f"- 原文件：`{plan['source_path']}`",
        f"- SHA256：`{plan['source_sha256']}`",
        f"- 工作表：{', '.join(plan['workbook_sheets'])}",
        f"- 测点表头位于 `{plan['sheet']}` 的第 {plan['header_row']} 行。",
        f"- 共 {summary['case_count']} 个测点、{summary['unique_operator_count']} 个唯一算子，与 manifest 一一匹配。",
        f"- 全部验证脚本链接指定 ntops.lab `{EXPECTED_COMMIT}`，且本地文件存在。",
        "- 平台字段全部为“六平台”；表格没有指定具体硬件型号。",
        "", "| 类别 | 测点数 |", "|---|---:|",
    ]
    for category, count in summary["category_counts"].items():
        lines.append(f"| {category} | {count} |")
    lines.extend([
        "", "## 配置与执行边界", "",
        f"输入形状原文 {summary['unique_shape_text_count']} 种，dtype 原文 {summary['unique_dtype_text_count']} 种，布局及参数原文 {summary['unique_parameter_text_count']} 种。",
        "`plan.json` 保留每条原文、源行号和单元格，并提供解析后的输入 tensor 形状与 dtype；非 tensor 参数保留在参数原文中，不当作 tensor 输入。",
        f"声明输入张量的最大字节数为 {summary['maximum_declared_input_tensor_bytes']:,}（{summary['maximum_declared_input_tensor_bytes'] / 2**20:.2f} MiB）。这只是表内输入的静态统计，不包括输出、参考结果、临时张量、工作区、运行时和编译器内存，不能当作峰值显存要求。",
        "此工作簿没有给出正式计时预热次数、测量次数、同步与统计规则，也没有独立误差阈值表。执行应以链接的验证脚本为依据，并记录实际生成的输入元信息后核对表格，不能仅按算子名字运行而忽略配置。",
        "", "## 代表测点", "",
        "| 编号 | 算子 | 输入形状 | dtype | 参数 |",
        "|---|---|---|---|---|",
    ])
    selected = {"affine_grid", "eye", "add", "mm", "softmax", "scaled_dot_product_attention", "multi_head_attention_forward", "nll_loss"}
    for case in plan["cases"]:
        if case["operator"] in selected:
            fields = [case[key] for key in ("case_id", "operator", "input_shapes", "dtypes", "parameters")]
            lines.append("| " + " | ".join(value.replace("|", "\\|").replace("\n", " ") for value in fields) + " |")
    lines.extend(["", "## 再生成", "", "```bash", "python evaluation/parse_plan.py", "```", ""])
    return "\n".join(lines)


def write_outputs(plan, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["case_id", "category", "operator", "platform", "input_shapes", "dtypes", "parameters", "validation_url", "spec_file", "source_row"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(plan["cases"])
    (output_dir / "plan.csv").write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")
    (output_dir / "plan_summary.md").write_text(render_summary(plan), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent / "ntops.lab")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    plan = build_plan(args.input, args.repo)
    write_outputs(plan, args.output_dir)
    print(json.dumps({"source_sha256": plan["source_sha256"], **plan["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
