from trainbox.tree_depth import depth


def test_leaf():
    assert depth({"children": []}) == 1


def test_nested():
    tree = {"children": [{"children": []}, {"children": [{"children": []}]}]}
    assert depth(tree) == 3


def test_missing_key():
    assert depth({}) == 1
