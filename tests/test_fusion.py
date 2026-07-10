from policy_compass.retrieval.fusion import rrf


def test_rrf_prefers_items_in_both_lists():
    fused = rrf(["a", "b", "c"], ["b", "d"])
    assert fused[0] == "b"  # 两路都命中且排名靠前


def test_rrf_single_list_keeps_order():
    assert rrf(["x", "y"], []) == ["x", "y"]


def test_rrf_k_dampens_rank_gap():
    # k 越大，排名差距的影响越小——只验证不抛错且包含全部元素
    fused = rrf(["a", "b"], ["c"], k=1)
    assert set(fused) == {"a", "b", "c"}
