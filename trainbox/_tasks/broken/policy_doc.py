"""再試行の決まり。"""

#: 何回まで試すか。**これ以上増やすと相手側に負荷がかかる。**
MAX_ATTEMPTS = 3

#: 次を試すまでの待ち(秒)。
BACKOFF_SECONDS = 2.0


def attempts_left(done):
    """あと何回試せるか。"""
    return max(0, MAX_ATTEMPTS - done)
