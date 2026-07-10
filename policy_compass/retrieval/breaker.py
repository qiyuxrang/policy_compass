"""简化熔断器：连续 fail_threshold 次失败后熔断 cooldown 秒；
冷却结束进入半开态放行一次，再失败立即重新熔断。"""

from time import monotonic


class CircuitBreaker:
    def __init__(self, fail_threshold: int = 3, cooldown: float = 60.0):
        self.fail_threshold = fail_threshold
        self.cooldown = cooldown
        self._fails = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if monotonic() - self._opened_at >= self.cooldown:
            # 半开：放行一次尝试；此时失败计数只差一次即重新熔断
            self._opened_at = None
            self._fails = self.fail_threshold - 1
            return False
        return True

    def record_success(self) -> None:
        self._fails = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._fails += 1
        if self._fails >= self.fail_threshold:
            self._opened_at = monotonic()
