# -*- coding: utf-8 -*-
"""
互操作契约测试 (B 仓参数优化器 -> A 仓日常分析引擎)

分工 (2026-12-04 决策):
    B 仓 (本仓)      = 参数优化器 —— 跑 GA, 产出 params
    A 仓 (skills-quant-framework) = 日常分析引擎 —— 消费 params 做选股/择时

门禁思路: **契约与源码双向锁定** ——
  (a) 契约面: 本仓落盘的 JSON 必须满足 A 仓 load_optimized_params 的读取契约;
  (b) 源码面: "哪些参数维在本仓回测主路径被消费" 必须与 interop_export 里
      声明的证据图谱一致 —— 改了消费点却没改声明, 这里立刻红。
"""
import ast
import json
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / 'skills'


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def sample_params():
    from parameter_space import ParameterSpace
    p = ParameterSpace.get_defaults()
    # 模拟 GA 的随机漂移: 6 个死维取非默认值
    p['w_trend'] = 47.0
    p['w_momentum'] = 11.0
    p['w_risk'] = 28.0
    p['w_performance'] = 39.0
    p['score_buy_threshold'] = 77.0
    p['score_sell_threshold'] = 22.0
    p['rsi_oversold'] = 25.0
    return p


@pytest.fixture
def saved_result(tmp_path, sample_params):
    """用本仓真实类构造结果并经 save_results 落盘。"""
    from optimization_engine import (IndicatorSystem, Individual,
                                     OptimizationEngine, OptimizationResult)
    system = IndicatorSystem(
        name='test-system', description='contract test',
        applicable_regimes=['GLOBAL'], params=dict(sample_params),
        fitness_scores={'GLOBAL': 0.83}, confidence=0.7, sample_count=42)
    result = OptimizationResult(
        regime='GLOBAL',
        best_individual=Individual(params=dict(sample_params), fitness=0.83),
        best_system=system, all_systems=[system], generations_run=30,
        total_time_sec=1.0, convergence_gen=30)
    engine = OptimizationEngine(data_dir=str(tmp_path))
    engine.results = {'GLOBAL': result}
    out = tmp_path / 'optimization_result.json'
    engine.save_results(str(out))
    return out


# ------------------------------------------------------- 落盘契约 (A 侧)
class TestSaveResultsContract:
    def test_use_weighted_scoring_is_false(self, saved_result):
        """本仓回测主路径是投票制 -> 必须落盘 False, 否则 A 侧会误走加权评分
        路径并消费本仓无 fitness 依据的 6 个评分维。"""
        data = json.loads(saved_result.read_text(encoding='utf-8'))
        assert data['use_weighted_scoring'] is False

    def test_param_space_fingerprint_present(self, saved_result):
        data = json.loads(saved_result.read_text(encoding='utf-8'))
        assert data.get('param_space')

    def test_audit_policies_declared(self, saved_result):
        """如实声明本仓当前尚未提供的保证, 让 A 侧使用者知道边界。"""
        data = json.loads(saved_result.read_text(encoding='utf-8'))
        assert data['oos_policy']['isolation'] == 'none'
        assert data['failure_policy']['silently_dropped'] is True
        assert data['confidence_policy']['evidence_derived'] is False

    def test_systems_entries_have_a_required_keys(self, saved_result):
        data = json.loads(saved_result.read_text(encoding='utf-8'))
        for s in data['systems']:
            for key in ('name', 'regime', 'params', 'fitness_scores',
                        'applicable_regimes', 'sample_count'):
                assert key in s, f'systems 缺 A 侧需要的键: {key}'

    def test_verify_a_compatible_passes(self, saved_result):
        from interop_export import verify_a_compatible
        ok, problems = verify_a_compatible(str(saved_result))
        assert ok, problems


# ------------------------------------------------- 证据图谱与源码双向锁定
class TestParamEvidenceMatchesSource:
    """证据图谱必须与回测主路径的真实消费点一致。"""

    def _consumed_params(self):
        # 从源码里抽出回测主路径真正消费的参数名 (AST, 不用正则)。
        tree = ast.parse((SKILLS_DIR / 'vectorized_backtest.py')
                         .read_text(encoding='utf-8'))
        names = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr != 'get':
                continue
            if not isinstance(func.value, ast.Name) or func.value.id != 'params':
                continue
            if not node.args:
                continue
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                names.add(arg.value)
        return names

    def test_backtest_consumed_set_matches_declared(self):
        from interop_export import BACKTEST_CONSUMED
        consumed = self._consumed_params()
        declared = set(BACKTEST_CONSUMED)
        # 声明的维必须是真被消费的
        assert declared <= consumed, (
            f'声明为 optimized 但源码未消费: {sorted(declared - consumed)}')
        # 源码消费的维必须都在声明里 (漏声明 = 证据表失真)
        assert consumed <= declared, (
            f'源码消费但未在证据图谱声明: {sorted(consumed - declared)}')

    def test_inert_dims_are_not_consumed_by_backtest(self):
        from interop_export import BACKTEST_CONSUMED, INERT
        consumed = self._consumed_params()
        assert not (INERT & consumed), (
            f'这些维已被回测消费, 不该标 inert: {sorted(INERT & consumed)}')

    def test_inert_and_consumed_are_disjoint(self):
        from interop_export import BACKTEST_CONSUMED, INERT
        assert not (BACKTEST_CONSUMED & INERT)

    def test_all_parameter_space_dims_classified(self):
        from parameter_space import ParameterSpace
        from interop_export import BACKTEST_CONSUMED, INERT
        all_dims = set(ParameterSpace.get_param_names())
        assert all_dims == (BACKTEST_CONSUMED | INERT), (
            f'未分类的参数维: {sorted(all_dims - (BACKTEST_CONSUMED | INERT))}')


# ------------------------------------------------------------ 导出行为
class TestExportForA:
    def test_inert_dims_reverted_to_canonical_defaults(self, saved_result,
                                                        tmp_path):
        from interop_export import export_for_a
        from parameter_space import ParameterSpace
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        data = json.loads(out.read_text(encoding='utf-8'))
        params = data['systems'][0]['params']
        defaults = ParameterSpace.get_defaults()
        for dim in ('w_trend', 'w_momentum', 'w_risk', 'w_performance',
                    'score_buy_threshold', 'score_sell_threshold'):
            assert params[dim] == defaults[dim], f'{dim} 未回退到规范默认'

    def test_optimized_dims_keep_ga_values(self, saved_result, tmp_path):
        from interop_export import export_for_a
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        data = json.loads(out.read_text(encoding='utf-8'))
        assert data['systems'][0]['params']['rsi_oversold'] == 25.0

    def test_export_keeps_mode_switch_false(self, saved_result, tmp_path):
        from interop_export import export_for_a
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        data = json.loads(out.read_text(encoding='utf-8'))
        assert data['use_weighted_scoring'] is False

    def test_export_records_evidence_and_caveats(self, saved_result, tmp_path):
        from interop_export import export_for_a
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        data = json.loads(out.read_text(encoding='utf-8'))
        interop = data['interop']
        assert interop['param_evidence']
        assert interop['evidence_summary']['inert_reverted'] == 6
        assert interop['caveats'], '必须如实声明已知边界'
        assert interop['param_space_fingerprint']

    def test_loader_reads_own_export(self, saved_result, tmp_path):
        """本仓 loader 必须能读自己导出的产物 (A 侧读的是同一份契约)。"""
        from interop_export import export_for_a
        from optimized_params import load_optimized_params
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        params = load_optimized_params(str(out))
        assert params['use_weighted_scoring'] is False
        assert params['rsi_oversold'] == 25.0
        assert params['w_trend'] == 30.0, '死维必须已回退'

    def test_load_params_for_a_returns_evidence(self, saved_result):
        from interop_export import load_params_for_a
        params, evidence = load_params_for_a(str(saved_result))
        assert params['use_weighted_scoring'] is False
        assert evidence['rsi_oversold']['status'] == 'optimized'
        assert evidence['w_trend']['status'] == 'inert'
        assert evidence['w_trend']['reverted'] is True


# ----------------------------------------------------- 与 A 仓的契约一致性
class TestContractMirrorsA:
    """本仓 loader 的契约字段必须与 A 仓同名模块一致。"""

    def test_same_required_fields(self):
        """A 仓 loader 读的字段: systems[].params / regime / fitness_scores +
        顶层 use_weighted_scoring —— 本仓落盘必须全有。"""
        import optimized_params as op
        src = Path(op.__file__).read_text(encoding='utf-8')
        for token in ("'params'", "'regime'", "'fitness_scores'",
                      "'use_weighted_scoring'"):
            assert token in src, f'本仓 loader 缺契约字段: {token}'

    def test_loader_raises_on_empty_systems(self, tmp_path):
        from optimized_params import load_optimized_params
        p = tmp_path / 'empty.json'
        p.write_text(json.dumps({'systems': []}), encoding='utf-8')
        with pytest.raises(ValueError):
            load_optimized_params(str(p))

    def test_loader_raises_on_missing_params(self, tmp_path):
        from optimized_params import load_optimized_params
        p = tmp_path / 'noparams.json'
        p.write_text(json.dumps({'systems': [{'regime': 'GLOBAL'}]}),
                     encoding='utf-8')
        with pytest.raises(ValueError):
            load_optimized_params(str(p))

# ------------------------------------------------- 执行口径 (成交假设) 契约
class TestExecutionModelContract:
    """fitness 是在什么成交假设下算出来的, 必须随结果一起落盘。

    B 仓内部有两条回测引擎, 口径不同:
      CPU 路径 (vectorized_backtest.py): 指标 shift(1) + 信号 shift(1),
          决策时均线比 A 仓晚一根 bar, 入场按**次日开盘**成交;
      GPU 路径 (gpu_backtest.py): 指标不 shift、信号不 shift,
          均线与 A 仓同新鲜度, 但入场按**信号当根收盘价**成交 (同根成交, 偏乐观)。
    A 仓固定次日开盘成交 -> 若参数由 GPU 路径产出, 迁到 A 后回测收益是高估。
    """

    def test_execution_model_recorded_on_save(self, saved_result):
        data = json.loads(saved_result.read_text(encoding='utf-8'))
        em = data.get('execution_model')
        assert em, '落盘必须记录 execution_model'
        assert em['path'] in ('cpu', 'gpu')
        assert em['fill'] in ('next_bar_open', 'same_bar_close')
        assert em['indicator_lag_at_decision'] in (0, 1)

    def test_cpu_path_declares_next_open_fill(self, saved_result):
        """本仓无 GPU 时 (沙箱/普通部署) 走 CPU 路径 -> 次日开盘成交。"""
        data = json.loads(saved_result.read_text(encoding='utf-8'))
        em = data['execution_model']
        if em['path'] == 'cpu':
            assert em['fill'] == 'next_bar_open'
            assert em['indicator_lag_at_decision'] == 1

    def test_export_surfaces_execution_path(self, saved_result, tmp_path):
        from interop_export import export_for_a
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        interop = json.loads(out.read_text(encoding='utf-8'))['interop']
        assert interop['producer']['execution_path'] in ('cpu', 'gpu', 'unknown')
        assert interop['producer']['fill'] in (
            'next_bar_open', 'same_bar_close', 'unknown')

    def test_fill_caveat_declared(self, saved_result, tmp_path):
        """成交口径差异必须写进 caveats, 否则 A 侧使用者无从知晓。"""
        from interop_export import export_for_a
        out = tmp_path / 'for_a.json'
        export_for_a(str(saved_result), out_path=str(out))
        caveats = json.loads(out.read_text(encoding='utf-8'))['interop']['caveats']
        joined = '\n'.join(caveats)
        assert '同根成交' in joined
        assert '次日开盘' in joined

    def test_cpu_and_gpu_paths_are_source_distinct(self):
        """锁住两条路径的源码事实: CPU 信号移位、GPU 不移位且按当根收盘成交。

        改动任一路径的时点语义时, 本测试会立刻红, 提醒同步更新
        execution_model 与 interop caveats。
        """
        cpu_src = (SKILLS_DIR / 'vectorized_backtest.py').read_text(
            encoding='utf-8')
        gpu_src = (SKILLS_DIR / 'gpu_backtest.py').read_text(encoding='utf-8')
        assert 'signals = signals.shift(1)' in cpu_src, 'CPU 路径预期有信号移位'
        assert 'signals = signals.shift(1)' not in gpu_src, \
            'GPU 路径预期无信号移位'
        assert 'entry_price = open_[entry_day]' in cpu_src, \
            'CPU 路径预期按次日开盘入场'
        assert 'entry_price = c[entry_idx]' in gpu_src, \
            'GPU 路径预期按信号当根收盘价入场'

# ------------------------------------------------- 多体系导出的 inert 回退
class TestExportCleansAllSystems:
    """导出时必须对**每个**体系回退 inert 维, 不只被选中的那个。

    A 侧有两套 loader, 选中哪个体系取决于调用方:
      web_app: optimized_params._select_system 按 regime 字段精确匹配
      日报:    daily_signal_generator.load_systems 按 applicable_regimes
               挂载后按 confidence 挑最高
    两者在 applicable_regimes 重叠时可能选到不同体系 -> 只回退被选中的那个,
    其余体系里的 GA 随机漂移会随导出物流到 A 侧。
    """

    def _multi_system_result(self, tmp_path):
        from optimization_engine import (IndicatorSystem, Individual,
                                         OptimizationEngine, OptimizationResult)
        from parameter_space import ParameterSpace
        results = {}
        for regime, conf, fitness, ma in (('GLOBAL', 0.7, 0.83, 5),
                                          ('BULL', 0.6, 0.50, 8)):
            p = ParameterSpace.get_defaults()
            p.update({'ma_fast': ma, 'w_trend': 47.0, 'w_momentum': 11.0,
                      'w_risk': 28.0, 'w_performance': 39.0,
                      'score_buy_threshold': 77.0, 'score_sell_threshold': 22.0})
            system = IndicatorSystem(
                name='sys-' + regime, description='multi-system export test',
                applicable_regimes=[regime], params=dict(p),
                fitness_scores={regime: fitness}, confidence=conf, sample_count=10)
            results[regime] = OptimizationResult(
                regime=regime,
                best_individual=Individual(params=dict(p), fitness=fitness),
                best_system=system, all_systems=[system], generations_run=1,
                total_time_sec=0.1, convergence_gen=1)
        engine = OptimizationEngine(data_dir=str(tmp_path))
        engine.results = results
        out = tmp_path / 'multi.json'
        engine.save_results(str(out))
        return str(out)

    def test_all_systems_inert_dims_reverted(self, tmp_path):
        from interop_export import export_for_a
        from parameter_space import ParameterSpace
        src = self._multi_system_result(tmp_path)
        dst = tmp_path / 'multi.for_a.json'
        export_for_a(src, out_path=str(dst))
        data = json.loads(dst.read_text(encoding='utf-8'))
        defaults = ParameterSpace.get_defaults()
        assert len(data['systems']) == 2
        for s in data['systems']:
            for dim in ('w_trend', 'w_momentum', 'w_risk', 'w_performance',
                        'score_buy_threshold', 'score_sell_threshold'):
                assert s['params'][dim] == defaults[dim], (
                    '%s 的 inert 维 %s 未回退' % (s['name'], dim))

    def test_evidence_by_system_covers_every_system(self, tmp_path):
        from interop_export import export_for_a
        src = self._multi_system_result(tmp_path)
        dst = tmp_path / 'multi.for_a.json'
        export_for_a(src, out_path=str(dst))
        interop = json.loads(dst.read_text(encoding='utf-8'))['interop']
        by_sys = interop['param_evidence_by_system']
        assert len(by_sys) == 2
        for name, ev in by_sys.items():
            assert ev, name
            assert any(v.get('reverted') for v in ev.values()), \
                '%s 没有任何 inert 维被回退' % name
        assert interop['evidence_summary']['systems_cleaned'] == 2

# ------------------------------------------------- 导出必须含全局体系
class TestExportRequiresGlobalSystem:
    """契约 (2026-12-24 决策): 本仓产物必须含**全局体系**才能导出给 A 仓。

    A 仓的日常路径按市场体制取参, 无全局体系时部分市场体制没有兜底。
    只有 optimize_global 会产出 regime=GLOBAL 的体系 —— 故 --mode regime /
    robust / iterative 的产物导不出去, 错误信息必须说清怎么改。
    """

    def _regime_only_result(self, tmp_path):
        from optimization_engine import (IndicatorSystem, Individual,
                                         OptimizationEngine, OptimizationResult)
        from parameter_space import ParameterSpace
        results = {}
        for regime in ('BULL', 'BEAR'):
            p = ParameterSpace.get_defaults()
            system = IndicatorSystem(
                name='sys-' + regime, description='no-global export test',
                applicable_regimes=[regime], params=dict(p),
                fitness_scores={regime: 0.8}, confidence=0.7, sample_count=10)
            results[regime] = OptimizationResult(
                regime=regime,
                best_individual=Individual(params=dict(p), fitness=0.8),
                best_system=system, all_systems=[system], generations_run=1,
                total_time_sec=0.1, convergence_gen=1)
        engine = OptimizationEngine(data_dir=str(tmp_path))
        engine.results = results
        out = tmp_path / 'noglobal.json'
        engine.save_results(str(out))
        return str(out)

    def test_export_without_global_raises_actionable_error(self, tmp_path):
        from interop_export import export_for_a
        src = self._regime_only_result(tmp_path)
        with pytest.raises(ValueError) as exc:
            export_for_a(src, out_path=str(tmp_path / 'out.json'))
        msg = str(exc.value)
        assert '全局体系' in msg
        assert 'mode=full' in msg, '错误信息必须给出可执行的修法'

    def test_explicit_regime_export_still_works(self, tmp_path):
        """显式指定 regime 时仍可导出单个体系 (不需要全局体系)。"""
        from interop_export import export_for_a
        src = self._regime_only_result(tmp_path)
        dst = tmp_path / 'bull.json'
        summary = export_for_a(src, out_path=str(dst), regime='BULL')
        assert summary['selected_regime'] == 'BULL'
        assert dst.exists()
