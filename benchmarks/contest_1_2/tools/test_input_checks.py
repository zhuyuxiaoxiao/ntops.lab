"""Checks for contest metadata parsing, numbering, and deferred creation output."""

from pathlib import Path
import tempfile
import unittest

from input_checks import parse_dtypes, parse_shapes, validate_inputs, validate_output


class Tensor:
    def __init__(self, shape, dtype="float32", contiguous=True):
        self.shape = tuple(shape)
        self.dtype = "torch." + dtype
        self.device = "meta"
        self.contiguous = contiguous

    def stride(self):
        result = []
        stride = 1
        for dim in reversed(self.shape):
            result.append(stride)
            stride *= dim
        return tuple(reversed(result))

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def element_size(self):
        return 8 if self.dtype.endswith("int64") else 4

    def is_contiguous(self):
        return self.contiguous


class InputChecksTests(unittest.TestCase):
    def test_single_shape_requires_tuple(self):
        self.assertEqual(parse_shapes("(16,)"), ([[16]], None))
        self.assertEqual(parse_shapes("()"), ([[]], None))
        with self.assertRaises(ValueError):
            parse_shapes("(16)")

    def test_sheet_text_is_not_executed(self):
        with self.assertRaises(ValueError):
            parse_shapes("(__import__('os').getpid(),)")

    def test_tensor_numbering_is_consecutive(self):
        with self.assertRaises(ValueError):
            parse_shapes("#1 (16,)；#3 (16,)")
        with self.assertRaises(ValueError):
            parse_dtypes("#2 float32", 1)

    def test_mixed_dtypes_follow_tensor_sequence(self):
        case = {"input_shapes": "#1 (8,)；#2 (4, 2)",
                "dtypes": "#1 int64；#2 float32", "parameters": "连续；参数2=16"}
        inputs = (Tensor((8,), "int64"), 16, Tensor((4, 2)))
        result = validate_inputs(case, inputs)
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["actual_inputs"]["items"][1], {"type": "int", "value": 16})

    def test_shape_and_dtype_mismatch_are_visible(self):
        case = {"input_shapes": "(8,)", "dtypes": "int64", "parameters": "连续"}
        result = validate_inputs(case, (Tensor((9,), "float32"),))
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(sum(item["status"] == "mismatch" for item in result["checks"]), 2)

    def test_python_scalar_does_not_count_as_zero_dimensional_tensor(self):
        case = {"input_shapes": "()", "dtypes": "float32", "parameters": "连续"}
        self.assertEqual(validate_inputs(case, (2.0,))["status"], "mismatch")
        self.assertEqual(validate_inputs(case, (Tensor(()),))["status"], "matched")

    def test_contiguous_requirement_is_checked(self):
        case = {"input_shapes": "(8,)", "dtypes": "float32", "parameters": "连续"}
        self.assertEqual(validate_inputs(case, (Tensor((8,), contiguous=False),))["status"], "mismatch")

    def test_bound_make_inputs_parameters_are_checked(self):
        case = {"input_shapes": "(8,)", "dtypes": "float32", "parameters": "连续；size=(4, 4)"}
        self.assertEqual(validate_inputs(case, (Tensor((8,)),), make_inputs_kwargs={"size": (4, 4)})["status"], "matched")
        self.assertEqual(validate_inputs(case, (Tensor((8,)),))["status"], "unverified")

    def test_reference_source_literals_are_labelled(self):
        case = {"input_shapes": "(8,)", "dtypes": "float32", "parameters": "连续；参考参数 dim=1"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "spec.py"
            path.write_text("def run_pytorch(x):\n    return x.sum(dim=1)\n")
            result = validate_inputs(case, (Tensor((8,)),), spec_path=path)
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["checks"][-1]["method"], "run_pytorch_source_literal")

    def test_unknown_parameter_is_unverified(self):
        case = {"input_shapes": "(8,)", "dtypes": "float32", "parameters": "连续；未知布局"}
        self.assertEqual(validate_inputs(case, (Tensor((8,)),))["status"], "unverified")

    def test_creation_output_is_not_claimed_from_no_inputs(self):
        case = {"input_shapes": "无输入张量（输出 512 × 512）", "dtypes": "float32", "parameters": "连续输出，n=512"}
        self.assertEqual(validate_inputs(case, ())["status"], "unverified")
        self.assertEqual(validate_output(case, Tensor((512, 512)))["status"], "matched")
        self.assertEqual(validate_output(case, Tensor((257, 129)))["status"], "mismatch")


if __name__ == "__main__":
    unittest.main()
