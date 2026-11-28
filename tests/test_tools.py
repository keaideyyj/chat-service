import pytest

from app import tools

# ── calculate：正常路径 ────────────────────────────────────

@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2", "3"),
        ("2 - 1", "1"),
        ("3 * 4", "12"),
        ("8 / 2", "4"),
        ("7 / 2", "3.5"),
        ("2 ** 3", "8"),
        ("10 % 3", "1"),
        ("-2", "-2"),
        ("(12+8)*3", "60"),
    ],
)
def test_calculate_ok(expression, expected):
    assert tools.calculate(expression) == expected


# ── calculate：安全边界（本文件最值钱的部分）────────────────

@pytest.mark.parametrize(
    "expression",
    [
        '__import__("os").system("dir")',
        "open('x.txt', 'w')",
        "[1, 2][0]",
        "1 if 1 else 2",
        "lambda: 1",
        "2 ** 999999",
    ],
)
def test_calculate_rejects_unsafe(expression):
    with pytest.raises(ValueError):
        tools.calculate(expression)


def test_calculate_zero_division():
    """除以零不是安全问题而是算术问题，异常类型不同，测试必须分开写。"""
    with pytest.raises(ZeroDivisionError):
        tools.calculate("9 / 0")


def test_calculate_rejects_statement():
    with pytest.raises(SyntaxError):
        tools.calculate("import os")


# ── search_kb ────────────────────────────────────────────

def test_search_kb_hit():
    assert "年假" in tools.search_kb("年假有几天")


def test_search_kb_short_query_hits():
    """短关键词靠 BM25 兜底命中（原 xfail 已转正，见 W4 混合召回）。"""
    assert "年假" in tools.search_kb("年假")


def test_search_kb_miss():
    assert "没有找到" in tools.search_kb("量子计算机")


# ── run_tool：分发 ────────────────────────────────────────

def test_run_tool_passes_arguments():
    assert tools.run_tool("calculate", {"expression": "6*7"}) == "42"


def test_run_tool_unknown_name_returns_error_marker():
    result = tools.run_tool("no_such_tool", {})
    assert result.startswith("[TOOL_ERROR]")
    assert "Traceback" not in result


def test_run_tool_wraps_exception_as_text():
    """工具异常必须变成一段人话，而不是抛出；且不能把技术细节原样漏给用户。"""
    result = tools.run_tool("calculate", {"expression": "1 +"})

    assert isinstance(result, str)
    assert "失败" in result
    assert "Traceback" not in result


# ── 注册表一致性 ──────────────────────────────────────────

def test_every_spec_name_matches_registry_key():
    for key, item in tools.TOOLS.items():
        assert item["spec"]["function"]["name"] == key


def test_every_description_is_long_enough():
    for key, item in tools.TOOLS.items():
        desc = item["spec"]["function"]["description"]
        assert len(desc) >= 10, f"{key} 的描述太短，模型可能不会调用它"

def test_search_kb_returns_content():
    result = tools.search_kb("年假")
    assert "工具执行失败" not in result
    assert "年假" in result

def test_run_tool_zero_division_returns_error_marker():
    result = tools.run_tool("calculate", {"expression": "100/0"})
    assert result.startswith("[TOOL_ERROR]")
    assert "除以零" in result              # 模型要能拿到可解释的原因
    assert "ZeroDivisionError" not in result   # 但不该看到异常类名
    assert "Traceback" not in result
    assert "ZeroDivisionError" not in result