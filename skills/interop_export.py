# -*- coding: utf-8 -*-
"""
B -> A 互操作导出器 (B 仓参数优化器 -> A 仓日常分析引擎)

## 分工

    B 仓 (本仓, StockQuant)      : 参数优化器 —— 跑 GA, 产出 params
    A 仓 (skills-quant-framework) : 日常分析引擎 —— 消费 params 做选股/择时

A 仓的日常分析入口是
    optimized_params.load_optimized_params(json_path)
它读的是本仓 OptimizationEngine.save_results 落盘的 JSON。两边的契约字段
(system / regime / params / fitness_scores / use_weighted_scoring) 已经对齐,
本模块负责三件 A 侧看不出来、但会直接影响日常分析可信度的事:

### 1. 死维回退 (最重要)

本仓 GA 的参数空间有 **26 维**, 但回测主路径
(vectorized_backtest._generate_signals_v2 + _calculate_indicators + 仓位段)
**只消费其中 20 维**。剩下 6 维:

    w_trend / w_momentum / w_risk / w_performance
    score_buy_threshold / score_sell_threshold

在本仓的 GA 搜索里是**死维** —— 它们的取值不进入 fitness 计算, GA 对它们的
"优化"只是随机漂移, **没有任何 fitness 依据**。

为什么这很要紧: A 仓的 load_optimized_params 在 JSON 缺 use_weighted_scoring
时**默认 True**, 而 True 会让 A 侧走 4 因子加权评分路径 —— 那条路径**恰好消费
这 6 维**。若原样导出, A 的日常分析会吃到一批"看起来被优化过、实则纯随机"的
评分权重, 且不会报错。

对策 (两道):
    (a) 本仓 save_results 落盘 use_weighted_scoring=False —— 如实反映本仓
        回测主路径就是投票制 (恒无加权分支);
    (b) 本模块导出时把这 6 维**回退到参数空间规范默认值**, 并在导出物里
        记录每一维的证据状态。

### 2. 证据状态随参数一起走

导出物带 param_evidence 段, 逐维标注:
    optimized —— 该维在本仓回测主路径被消费, fitness 有依据
    inert     —— 该维在本仓回测主路径不被消费, 值已回退到规范默认
    mode_switch —— 模式开关 (use_weighted_scoring), 非 GA 维度

A 侧使用者据此知道"哪些数字是算出来的, 哪些是出厂的", 而不是只看一个
26 维的字典。

### 3. 参数空间指纹

param_space_fingerprint() 从 ParameterSpace 的规范定义算出 sha256。
A 侧可据此确认"这批参数是在与它同名同范围的空间里搜出来的"。
(A 仓的 optimization_result.json 有同名字段 param_space, 语义一致。)

## 用法

    from interop_export import export_for_a
    export_for_a('stock_data/optimization_result.json',
                 out_path='stock_data/optimization_result.for_a.json')

    from interop_export import load_params_for_a
    params = load_params_for_a('stock_data/optimization_result.for_a.json')
"""
import hashlib
import json
import os
import subprocess
from datetime import datetime

# ---------------------------------------------------------------------------
# 参数维证据图谱
# ---------------------------------------------------------------------------
#
# BACKTEST_CONSUMED: 本仓回测主路径真正消费的维 (证据 = optimized)
#   指标维 11: ma_fast ma_slow ma_mid macd_fast macd_slow macd_signal
#              rsi_period kdj_n bb_period bb_std atr_period
#   信号维  4: buy_threshold sell_threshold rsi_oversold rsi_overbought
#   仓位维  5: stop_loss_pct take_profit_pct position_size_pct
#              trailing_stop_pct min_holding_days
#   证据: vectorized_backtest.py 的 params.get 消费点 (指标段 / 信号段 / 仓位段)
#
# INERT: 本仓回测主路径不消费的维 (证据 = inert, 导出时回退到规范默认)
#   评分权重 4 + 评分阈值 2 —— 本仓回测主路径恒走投票制, 无加权分支

BACKTEST_CONSUMED = frozenset([
    # 指标维
    'ma_fast', 'ma_slow', 'ma_mid',
    'macd_fast', 'macd_slow', 'macd_signal',
    'rsi_period', 'kdj_n', 'bb_period', 'bb_std', 'atr_period',
    # 信号维 (投票制)
    'buy_threshold', 'sell_threshold', 'rsi_oversold', 'rsi_overbought',
    # 仓位维
    'stop_loss_pct', 'take_profit_pct', 'position_size_pct',
    'trailing_stop_pct', 'min_holding_days',
])

INERT = frozenset([
    'w_trend', 'w_momentum', 'w_risk', 'w_performance',
    'score_buy_threshold', 'score_sell_threshold',
])

MODE_SWITCH = frozenset(['use_weighted_scoring'])

EV_OPTIMIZED = 'optimized'
EV_INERT = 'inert'
EV_MODE = 'mode_switch'


def _canonical_dim_names():
    """参数空间的规范维名 (来自 ParameterSpace, 失败则退回内置清单)。"""
    try:
        from parameter_space import ParameterSpace
        return list(ParameterSpace.get_param_names())
    except Exception:
        return sorted(BACKTEST_CONSUMED | INERT)


def _canonical_defaults():
    """参数空间规范默认值 (来源 ParameterSpace.get_defaults)。"""
    try:
        from parameter_space import ParameterSpace
        return dict(ParameterSpace.get_defaults())
    except Exception:
        return {}


def param_space_fingerprint():
    """参数空间指纹: 规范维名 + (类型, 下界, 上界, 默认) 的 sha256。

    双方各自算出同一指纹 -> 可确认"这批参数是在同一个空间里搜出来的"。
    """
    try:
        from parameter_space import ParameterSpace
        rows = []
        for p in ParameterSpace.get_all_params():
            rows.append((p.name, p.param_type, p.low, p.high, p.default))
        rows.sort()
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        rows = sorted(BACKTEST_CONSUMED | INERT)
        blob = json.dumps(rows, ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def _git_commit(repo_root=None):
    try:
        out = subprocess.run(
            ['git', '-C', repo_root or os.getcwd(), 'rev-parse', 'HEAD'],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def param_evidence(params):
    """逐维证据状态。

    Returns:
    --------
    dict: {dim: {'status': 'optimized'|'inert'|'mode_switch'|'unknown',
                  'value': 实际导出值,
                  'default': 规范默认值,
                  'reverted': 是否因 inert 被回退}}
    """
    defaults = _canonical_defaults()
    out = {}
    for dim, value in sorted(params.items()):
        if dim in MODE_SWITCH:
            out[dim] = {'status': EV_MODE, 'value': value,
                        'default': None, 'reverted': False}
            continue
        if dim in INERT:
            out[dim] = {'status': EV_INERT, 'value': value,
                        'default': defaults.get(dim), 'reverted': False}
            continue
        if dim in BACKTEST_CONSUMED:
            out[dim] = {'status': EV_OPTIMIZED, 'value': value,
                        'default': defaults.get(dim), 'reverted': False}
            continue
        out[dim] = {'status': 'unknown', 'value': value,
                    'default': defaults.get(dim), 'reverted': False}
    return out


def annotate_params(params, revert_inert=True):
    """给参数字典打证据标签; inert 维回退到规范默认。

    Parameters:
    -----------
    params : dict
        本仓优化产出的参数
    revert_inert : bool
        True -> inert 维的值替换为规范默认 (无依据的值不外传);
        False -> 保留原值, 仅标注

    Returns:
    --------
    (dict, dict): (导出用参数, 证据表)
    """
    defaults = _canonical_defaults()
    out = dict(params)
    evidence = {}
    for dim, value in sorted(params.items()):
        if dim in MODE_SWITCH:
            evidence[dim] = {'status': EV_MODE, 'value': value,
                             'default': None, 'reverted': False}
            continue
        if dim in INERT:
            reverted = False
            if revert_inert and dim in defaults:
                out[dim] = defaults[dim]
                reverted = True
            evidence[dim] = {'status': EV_INERT, 'value': out[dim],
                             'default': defaults.get(dim), 'reverted': reverted}
            continue
        if dim in BACKTEST_CONSUMED:
            evidence[dim] = {'status': EV_OPTIMIZED, 'value': value,
                             'default': defaults.get(dim), 'reverted': False}
            continue
        evidence[dim] = {'status': 'unknown', 'value': value,
                         'default': defaults.get(dim), 'reverted': False}
    return out, evidence


def verify_a_compatible(filepath):
    """校验落盘 JSON 是否满足 A 仓 load_optimized_params 的契约。

    Returns:
    --------
    (bool, list[str]): (是否通过, 问题列表)
    """
    problems = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        return False, [f'JSON 读取失败: {e}']

    systems = data.get('systems')
    if not isinstance(systems, list) or not systems:
        problems.append('systems 缺失或为空 (A 侧 load_optimized_params 会抛 ValueError)')
        return False, problems

    if 'use_weighted_scoring' not in data:
        problems.append(
            '顶层缺 use_weighted_scoring — A 侧缺键时默认 True, 会误走加权评分路径')
    elif data['use_weighted_scoring'] is not False:
        problems.append(
            'use_weighted_scoring 非 False — 本仓回测主路径是投票制, '
            '标 True 会让 A 侧消费本仓无 fitness 依据的 6 个评分维')

    for i, s in enumerate(systems):
        if not isinstance(s.get('params'), dict) or not s.get('params'):
            problems.append(f'systems[{i}].params 缺失或为空')
        if 'fitness_scores' not in s:
            problems.append(f'systems[{i}] 缺 fitness_scores (A 侧 list_systems 需要)')
        if 'regime' not in s:
            problems.append(f'systems[{i}] 缺 regime (A 侧体制选择需要)')

    return (not problems), problems


def load_params_for_a(filepath, regime=None, revert_inert=True):
    """读本仓优化结果, 返回 A 侧可直接消费的参数 + 证据表。

    Returns:
    --------
    (dict, dict): (params, evidence)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    from optimized_params import _select_system
    idx, system = _select_system(data.get('systems') or [], regime)
    raw = system.get('params')
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f'systems[{idx}].params 缺失或为空 — 结果文件不完整')

    params, evidence = annotate_params(raw, revert_inert=revert_inert)
    # 模式开关: 跟随落盘值 (本仓恒 False)
    params['use_weighted_scoring'] = bool(data.get('use_weighted_scoring', False))
    evidence['use_weighted_scoring'] = {
        'status': EV_MODE, 'value': params['use_weighted_scoring'],
        'default': None, 'reverted': False,
    }
    return params, evidence


def export_for_a(filepath, out_path=None, regime=None, revert_inert=True,
                 repo_root=None):
    """把本仓优化结果导出成 A 侧可直接消费的形态。

    导出物 = 原 JSON + interop 段 (证据表 + 参数空间指纹 + 产出方信息),
    顶层 use_weighted_scoring 强制为 False (除非显式给出)。

    Returns:
    --------
    dict: 导出摘要 (含 out_path / systems / evidence 统计)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    from optimized_params import _select_system
    systems_in = data.get('systems') or []
    try:
        idx, system = _select_system(systems_in, regime)
    except ValueError as e:
        if regime is not None:
            raise
        # 契约 (2026-12-24 决策): 本仓产物**必须含全局体系**才能导出给 A 仓
        # —— A 仓日常路径需要一份全局参数作为各市场体制的兜底。
        regimes = [s.get('regime') for s in systems_in]
        raise ValueError(
            '导出失败: 本仓产物必须包含**全局体系** (regime=GLOBAL) 才能导出给 '
            'A 仓, 当前体系: %s。\n'
            '原因: A 仓的日常路径按市场体制取参, 无全局体系时部分体制没有兜底。\n'
            '修法: 优化时用默认模式 (mode=full, 含 global) 或显式加 --mode global; '
            '若只想导出某一个体制, 可传 regime= 指定。' % regimes) from e
    raw = system.get('params') or {}
    params, evidence = annotate_params(raw, revert_inert=revert_inert)

    # 顶层模式开关: 如实反映本仓投票制路径
    mode = bool(data.get('use_weighted_scoring', False))
    data['use_weighted_scoring'] = mode

    # 回退 inert 维: **对每个体系都做**, 不只被选中的那个。
    #
    # 原因: A 侧有两套 loader, 选中哪个体系取决于调用方 ——
    #   web_app: optimized_params._select_system 按 regime 字段精确匹配
    #   日报:    daily_signal_generator.load_systems 按 applicable_regimes
    #            挂载后按 confidence 挑最高
    # 两者在 applicable_regimes 重叠时可能选到**不同**体系。若只回退被选中的
    # 那个, 未被选中体系里的 GA 随机漂移会随导出物流到 A 侧。
    evidence_by_system = {}
    for s in data.get('systems') or []:
        s_params, s_evidence = annotate_params(s.get('params') or {},
                                               revert_inert=revert_inert)
        s['params'] = s_params
        evidence_by_system[s.get('name') or ('system_%d' % len(evidence_by_system))] = s_evidence

    data['interop'] = {
        'schema': 'stockquant->skills-quant-framework/params/v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'producer': {
            'repo': 'olily-e89BJ/StockQuant',
            'commit': _git_commit(repo_root),
            'mode': 'vote',
            'note': ('本仓回测主路径为投票制 (vectorized_backtest._generate_signals_v2), '
                     '无 4 因子加权评分分支 -> use_weighted_scoring 恒 False'),
            'execution_path': (data.get('execution_model') or {}).get('path', 'unknown'),
            'fill': (data.get('execution_model') or {}).get('fill', 'unknown'),
        },
        'param_space_fingerprint': param_space_fingerprint(),
        'selected_system_index': idx,
        'selected_regime': system.get('regime'),
        'param_evidence': evidence,
        'param_evidence_by_system': evidence_by_system,
        'evidence_summary': {
            'optimized': sum(1 for v in evidence.values()
                             if v['status'] == EV_OPTIMIZED),
            'inert': sum(1 for v in evidence.values()
                          if v['status'] == EV_INERT),
            'inert_reverted': sum(1 for v in evidence.values()
                                  if v.get('reverted')),
            'systems_cleaned': len(evidence_by_system),
            'inert_reverted_all_systems': sum(
                1 for ev in evidence_by_system.values()
                for v in ev.values() if v.get('reverted')),
            'mode_switch': sum(1 for v in evidence.values()
                               if v['status'] == EV_MODE),
            'unknown': sum(1 for v in evidence.values()
                           if v['status'] == 'unknown'),
        },
        'caveats': [
            ('本仓 GA 训练在含 val/test 的数据上 (split 链未接线) -> '
             '产出参数是样本内选择结果, 未经样本外验证'),
            ('本仓逐股回测失败静默丢弃 -> 参数可能只在能跑通的股票上胜出'),
            ('本仓 confidence 为硬编码常数, 非证据派生'),
            ('RSI 0-除约定: 本仓回测用 loss.replace(0, NaN) -> 无损段 RSI=NaN; '
             'A 仓 core 用 no-loss->100 / no-movement->50 -> 极端 bar 判定可能分叉'),
            ('指标新鲜度差一根 bar (仅 CPU 回测路径): 本仓决策时均线比 A 仓晚一根 bar '
             '-> 在"指标内容对齐"的比较下 (A[t] vs B[t+2]), 两仓全部指标类判定项 '
             '(MA/MACD/KDJ 交叉、MACD 柱转正、RSI 超买超卖) 逐位相同; '
             '唯一残差是价格锚点: 本仓用 close[T+1] 对比 MA-through-T, '
             'A 仓用 close[T] 对比 MA-through-T '
             '(price_above_slow / bb_*_touch / volume_surge, 权重 0.3/0.5/0.3); '
             '实测同参数信号一致率约 99.7%(出厂阈值) / 91.5%(低阈值 1.0), '
             '全部差异 bar 均落在价格锚点上'),
            ('阈值型参数作用在指标值上, 指标值的分布不因窗口右端差一根 bar 而改变 '
             '-> 参数可迁移; 但 A 侧日常信号不会与本仓回测信号逐位相同'),
            ('成交口径与产出路径绑定: GPU 路径 (gpu_backtest.py) 指标不 shift、'
             '信号不 shift, 入场按信号当根收盘价成交 (同根成交, 偏乐观); '
             'CPU 路径 (vectorized_backtest.py) 入场按次日开盘成交。'
             'A 仓固定次日开盘成交 -> 若本批参数由 GPU 路径产出, '
             '其回测收益相对 A 侧实盘是高估, 迁移后须以 A 侧回测重新校准'),
        ],
    }

    if out_path:
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f'[OK] 已导出 A 兼容参数: {out_path}')

    return {
        'out_path': out_path,
        'systems': len(systems_in),
        'selected_index': idx,
        'selected_regime': system.get('regime'),
        'use_weighted_scoring': mode,
        'evidence_summary': data['interop']['evidence_summary'],
        'param_space_fingerprint': data['interop']['param_space_fingerprint'],
    }


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='导出 B 仓优化结果为 A 仓可消费形态')
    ap.add_argument('input', help='本仓 optimization_result.json 路径')
    ap.add_argument('--out', default=None, help='导出文件路径')
    ap.add_argument('--regime', default=None, help='体制系统选择 (默认全局)')
    ap.add_argument('--keep-inert', action='store_true',
                    help='保留 inert 维原值 (默认回退到规范默认)')
    ap.add_argument('--verify', action='store_true', help='只做契约校验')
    args = ap.parse_args()

    if args.verify:
        ok, problems = verify_a_compatible(args.input)
        print(f'A 契约校验: {"通过" if ok else "不通过"}')
        for p in problems:
            print(f'  - {p}')
        raise SystemExit(0 if ok else 1)

    summary = export_for_a(args.input, out_path=args.out, regime=args.regime,
                            revert_inert=not args.keep_inert)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
