"""HS300 close-to-close summaries for explicit account calendars."""

import hashlib
import json

HS300_SHA = '3b0fa1b8df3e24bbb26c7262447232b8c0418e105b863867a0729f1b4109edde'


class InputBlocked(ValueError):
    """缺来源/覆盖/不变性证据；不能降级成已验证。"""


def require(condition, message):
    if not condition:
        raise InputBlocked(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def benchmark_window(curve, market_dates):
    require(len(market_dates) >= 2 and all(day in curve for day in market_dates), 'benchmark window coverage')
    selected = [{'date': day, 'close': curve[day]} for day in market_dates]
    total = selected[-1]['close'] / selected[0]['close'] - 1
    return {'symbol': '000300.SH', 'dates': list(market_dates), 'curve': selected, 'curve_sha256': digest(selected),
            'n_days': len(selected), 'n_periods': len(selected) - 1, 'cumulative': total,
            'annual': (1 + total) ** (242 / (len(selected) - 1)) - 1, 'annualization_days': 242,
             'convention': 'FIRST_CLOSE_TO_LAST_CLOSE', 'source_sha256': HS300_SHA}
