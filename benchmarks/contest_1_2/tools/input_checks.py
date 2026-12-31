"""Audit generated inputs against the supplied contest sheet without executing it."""

import ast
from functools import lru_cache
from pathlib import Path
import re


_SHAPE = re.compile(r"\([\d,\s]*\)")
_DTYPE = re.compile(r"(?:bool|u?int(?:8|16|32|64)|b?float(?:16|32|64)|complex(?:64|128)|float8_[a-z0-9]+)")


def _field(case, name, legacy):
    return str(case.get(name, case.get(legacy, ""))).strip()


def _tensor(value):
    return all(hasattr(value, name) for name in ("shape", "dtype", "stride", "is_contiguous", "numel", "element_size"))


def describe_value(value):
    if _tensor(value):
        return {
            "type": "tensor", "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
            "stride": list(value.stride()), "contiguous": bool(value.is_contiguous()),
            "bytes": int(value.numel()) * int(value.element_size()),
            "device": str(getattr(value, "device", "unknown")),
        }
    if isinstance(value, (tuple, list)):
        return {"type": type(value).__name__, "items": [describe_value(item) for item in value]}
    if value is None or isinstance(value, (str, bool, int, float)):
        return {"type": type(value).__name__, "value": value}
    return {"type": type(value).__name__, "value": repr(value)}


def _tensors(value):
    if _tensor(value):
        return [value]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in _tensors(item)]
    return []


def parse_shapes(text):
    """Return tensor shapes and an optional no-input creation output shape."""
    if text.startswith("无输入张量"):
        match = re.fullmatch(r"无输入张量（输出\s+(\d+)\s*[×x]\s*(\d+)）", text)
        if not match:
            raise ValueError("unrecognized no-input/output shape description")
        return [], [int(match.group(1)), int(match.group(2))]
    parts = text.split("；")
    numbered = text.startswith("#")
    shapes = []
    for index, part in enumerate(parts, 1):
        if numbered:
            match = re.fullmatch(r"#(\d+)\s+(\([\d,\s]*\))", part.strip())
            if not match or int(match.group(1)) != index:
                raise ValueError("tensor shape numbering must be consecutive")
            part = match.group(2)
        elif len(parts) != 1:
            raise ValueError("multiple tensor shapes must be numbered")
        if not _SHAPE.fullmatch(part.strip()):
            raise ValueError("unrecognized shape literal")
        value = ast.literal_eval(part)
        if not isinstance(value, tuple) or any(type(dim) is not int or dim < 0 for dim in value):
            raise ValueError("shape must be a tuple of nonnegative integer dimensions")
        shapes.append(list(value))
    return shapes, None


def parse_dtypes(text, tensor_count):
    if _DTYPE.fullmatch(text):
        return [text] * tensor_count
    result = []
    for index, part in enumerate(text.split("；"), 1):
        match = re.fullmatch(r"#(\d+)\s+(\S+)", part.strip())
        if not match or int(match.group(1)) != index or not _DTYPE.fullmatch(match.group(2)):
            raise ValueError("unrecognized or nonconsecutive dtype description")
        result.append(match.group(2))
    if len(result) != tensor_count:
        raise ValueError("dtype description does not cover every input tensor")
    return result


def _assignments(text):
    result = []
    for part in text.split("，"):
        match = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*|参数\d+)=(.+)", part.strip())
        if not match:
            raise ValueError("unrecognized parameter assignment")
        result.append((match.group(1), ast.literal_eval(match.group(2))))
    return result


@lru_cache(maxsize=2048)
def reference_parameters(path):
    """Extract only unambiguous literal keyword declarations in run_pytorch.

    This is source validation, not interception of runtime PyTorch dispatch.
    Dynamic expressions and conflicting declarations remain unverified.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_pytorch"]
    values = {}
    unknown = set()
    for function in functions:
        for node in ast.walk(function):
            if not isinstance(node, ast.keyword) or node.arg is None:
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                unknown.add(node.arg)
                continue
            if node.arg in values and values[node.arg] != value:
                unknown.add(node.arg)
            values[node.arg] = value
    return {name: value for name, value in values.items() if name not in unknown}


def _spec_path(case, supplied):
    path = supplied or case.get("spec_file")
    if not path:
        return None
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / "ntops.lab" / path
    return path


def _finish(checks, actual):
    statuses = {item["status"] for item in checks}
    status = "mismatch" if "mismatch" in statuses else "unverified" if "unverified" in statuses else "matched"
    return {
        "status": status, "actual_inputs": actual, "checks": checks,
        "unverified_fields": [item["field"] for item in checks if item["status"] == "unverified"],
    }


def validate_inputs(case, inputs, *, make_inputs_kwargs=None, spec_path=None):
    """Check one invocation; callers must separately classify additional cases.

    F/G enumerate tensors only. H's 参数N indexes the original argument tuple.
    make_inputs_kwargs should contain signature-bound positional/default values.
    """
    tensors = _tensors(inputs)
    checks = []

    def add(field, expected, actual, *, method="runtime_metadata", verified=True):
        checks.append({"field": field, "expected": expected, "actual": actual,
                       "status": ("matched" if expected == actual else "mismatch") if verified else "unverified",
                       "method": method})

    shapes_text = _field(case, "input_shapes", "sheet_shape")
    dtype_text = _field(case, "dtypes", "sheet_dtype")
    parameter_text = _field(case, "parameters", "sheet_parameters")
    try:
        shapes, output_shape = parse_shapes(shapes_text)
        add("input_shapes", shapes, [list(tensor.shape) for tensor in tensors])
    except (ValueError, TypeError, SyntaxError) as exc:
        add("input_shapes", shapes_text, str(exc), verified=False)
        output_shape = None
    try:
        expected_dtypes = parse_dtypes(dtype_text, len(tensors))
        if tensors:
            add("input_dtypes", expected_dtypes, [str(t.dtype).removeprefix("torch.") for t in tensors])
        elif output_shape is not None:
            add("creation_output_shape_dtype", {"shape": output_shape, "dtype": dtype_text}, None, verified=False)
    except (ValueError, TypeError, SyntaxError) as exc:
        add("input_dtypes", dtype_text, str(exc), verified=False)

    path = _spec_path(case, spec_path)
    try:
        reference = reference_parameters(str(path)) if path is not None else {}
    except (OSError, SyntaxError):
        reference = {}
    bound = make_inputs_kwargs or {}
    for segment in parameter_text.split("；"):
        segment = segment.strip()
        if segment == "连续":
            add("input_contiguous", [True] * len(tensors), [bool(t.is_contiguous()) for t in tensors])
            continue
        if segment.startswith("连续输出"):
            add("creation_output_layout_parameters", segment, None, verified=False)
            continue
        is_reference = segment.startswith("参考参数 ")
        text = segment.removeprefix("参考参数 ") if is_reference else segment
        try:
            assignments = _assignments(text)
        except (ValueError, TypeError, SyntaxError) as exc:
            add("parameters", segment, str(exc), verified=False)
            continue
        for name, expected in assignments:
            if is_reference:
                add("reference." + name, expected, reference.get(name),
                    method="run_pytorch_source_literal", verified=name in reference)
            elif name.startswith("参数"):
                index = int(name[2:]) - 1
                available = isinstance(inputs, (tuple, list)) and index < len(inputs) and not _tensor(inputs[index])
                actual = inputs[index] if available else None
                add("argument." + name, expected, actual, verified=available)
            else:
                add("make_inputs." + name, expected, bound.get(name), verified=name in bound)
    return _finish(checks, describe_value(inputs))


def validate_output(case, output):
    """Check sheet-specified output metadata for the two no-input eye cases."""
    shapes_text = _field(case, "input_shapes", "sheet_shape")
    if not shapes_text.startswith("无输入张量"):
        return {"status": "not_specified", "checks": []}
    try:
        _, shape = parse_shapes(shapes_text)
    except (ValueError, TypeError, SyntaxError) as exc:
        return {"status": "unverified", "checks": [{"field": "creation_output", "status": "unverified", "reason": str(exc)}]}
    expected = {"shape": shape, "dtype": _field(case, "dtypes", "sheet_dtype"), "contiguous": True}
    actual = {"shape": list(output.shape), "dtype": str(output.dtype).removeprefix("torch."), "contiguous": bool(output.is_contiguous())} if _tensor(output) else None
    return {"status": "matched" if expected == actual else "mismatch", "checks": [
        {"field": "creation_output", "expected": expected, "actual": actual, "status": "matched" if expected == actual else "mismatch", "method": "runtime_metadata"}
    ]}
