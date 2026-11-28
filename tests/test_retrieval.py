"""retrieval 纯函数测试：分词。

只测不依赖 embedding 的部分，秒级完成、不花钱。
私有函数（_ 开头）也值得测：它是检索信号的第一道处理，
出错不会抛异常，只会静默污染所有检索结果。
"""

from app.retrieval import _tokenize


def test_two_char_query_is_single_token():
    """短查询是 BM25 兜底的适用对象，必须精确等于一个字面 token。"""
    assert _tokenize("年假") == ["年假"]


def test_space_is_stripped_before_slicing():
    """空格先被剔除："a b" → "ab"，长度 2，所以只有 1 个 bigram 而不是 2 个。"""
    assert _tokenize("a b") == ["ab"]


def test_long_query_produces_overlapping_bigrams():
    """n 个字符切出 n-1 个 bigram，窗口每次右移一格。"""
    assert _tokenize("年假有几天") == ["年假", "假有", "有几", "几天"]


def test_single_char_returns_itself():
    assert _tokenize("假") == ["假"]


def test_empty_string_does_not_crash():
    """现状：返回一个空 token。BM25 拿到 "" 会给 0 分，无害但脏。
    若日后改成返回 []，这条断言要同步改。
    """
    assert _tokenize("") == [""]


def test_whitespace_only_does_not_crash():
    assert _tokenize("   ") == [""]


def test_full_width_space_is_stripped():
    """中文输入法的全角空格 U+3000 也算空白，str.isspace() 认得它。"""
    assert _tokenize("\u5e74\u3000\u5047") == ["年假"]


def test_inner_space_does_not_change_result():
    """空格被整体剔除，所以带空格和不带空格的分词结果完全一致。"""
    assert _tokenize("年假 有几天") == _tokenize("年假有几天")