from policy_compass.retrieval.breaker import CircuitBreaker


def test_opens_after_threshold(monkeypatch):
    t = [0.0]
    monkeypatch.setattr("policy_compass.retrieval.breaker.monotonic", lambda: t[0])
    br = CircuitBreaker(fail_threshold=3, cooldown=60)
    for _ in range(3):
        br.record_failure()
    assert br.is_open


def test_half_open_after_cooldown(monkeypatch):
    t = [0.0]
    monkeypatch.setattr("policy_compass.retrieval.breaker.monotonic", lambda: t[0])
    br = CircuitBreaker(fail_threshold=3, cooldown=60)
    for _ in range(3):
        br.record_failure()
    t[0] = 61.0
    assert not br.is_open  # 冷却结束放行一次
    br.record_failure()  # 半开态再失败 → 立即重新熔断
    assert br.is_open


def test_success_resets():
    br = CircuitBreaker(fail_threshold=3, cooldown=60)
    br.record_failure()
    br.record_failure()
    br.record_success()
    br.record_failure()
    br.record_failure()
    assert not br.is_open
