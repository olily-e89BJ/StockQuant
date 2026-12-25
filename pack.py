# -*- coding: utf-8 -*-
"""
打包脚本 —— 把主链模块打包成可离线分发的部署包

治理定位 (2026-12-05 改造):
  - **主链 `skills/` 是唯一真相源**; 本脚本的产物 (`optimization_package/skills/`)
    是**构建产物** —— 由本脚本生成, **请勿手改** (下次打包即被覆盖)。
  - 旧实现用**手写清单** (`SKILLS = [...]`) → 主链新增依赖后必然漏
    (漏过的例子: 新增的 bull_filter / data_splitter / stock_screener /
    survivorship_report / 三个 fetcher / position_analyzer 一旦被主链 import,
    旧清单不会带上; 而 A 仓早已实测过同类漏打包导致 "产物连 import 都过不去")。
    现改为**依赖闭包自动发现** (AST 扫描 + 递归) → 结构上不可能再漏依赖。
  - 写 `PROVENANCE.json` (源 commit + 时间戳 + 每文件 sha256) → 部署包自带
    "来自哪个版本"的证据, 陈旧产物无法冒充最新。

相对旧实现修掉的四个缺陷:
  1. 路径基准: `src_dir` 由 CWD 相对改为 `__file__` 基准 → 从任何目录运行
     结果一致 (旧实现从非仓库根运行会静默拷 0 个模块并报告"打包完成")。
  2. 空包守卫: `copied == 0` 直接报错退出 → 空包不再伪装成成功包。
  3. 旧产物清理: 打包前 rmtree → 上次的残留文件不会留在包里。
  4. 资源缺失可见: `stock_list.csv` 缺失时**明确告警并记入 PROVENANCE**,
     不再静默跳过。

用法:
    python pack.py                     # 输出到 optimization_package/
    python pack.py --out /tmp/pkg      # 输出到指定目录
    python pack.py --require-stock-list  # 缺股票清单即失败 (发包场景用)
"""
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

# 本脚本位于 <repo>/pack.py
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / 'skills'
DEFAULT_PKG_DIR = REPO_ROOT / 'optimization_package'

# 打包入口 (从这些模块出发, 按 import 闭包自动扩展)
ENTRY_MODULES = [
    # 优化器主链
    'optimization_engine.py',
    'optimization_config.py',
    'parameter_space.py',
    'vectorized_backtest.py',
    'backtest_framework.py',
    'multi_stock_backtester.py',
    # 信号与选股主链
    'daily_signal_generator.py',
    'signal_generator.py',
    'technical_analyzer.py',
    'advanced_indicators.py',
    'trend_indicators.py',
    'pattern_recognition.py',
    'risk_management.py',
    'position_analyzer.py',
    'bull_filter.py',
    'stock_screener.py',
    # 数据层
    'historical_data_manager.py',
    'stock_data_fetcher.py',
    'market_regime_classifier.py',
    'indicator_system_report.py',
    'data_splitter.py',
    'survivorship_report.py',
    'sina_fetcher.py',
    'tencent_fetcher.py',
    'eastmoney_fetcher.py',
    'gpu_backtest.py',
    # 互操作契约 (本仓 -> A 仓)
    'optimized_params.py',
    'interop_export.py',
]

# 资源文件 (非 .py, 但运行必需)
RESOURCE_FILES = ['stock_list.csv']

# 包内配置目录 (若有)
CONFIG_DIR_NAME = 'config'

# 排除模式 (备份文件 / 缓存)
EXCLUDE_SUFFIXES = ('.bak', '.pyc', '.pyo')
EXCLUDE_DIRS = ('__pycache__',)

GENERATED_HEADER = (
    "# 本文件由 pack.py 从主链 skills/ 自动生成 - 请勿手改\n"
    "# (下次打包即被覆盖; 改动请改主链, 再重跑 pack.py)\n"
)


def _excluded(path: Path) -> bool:
    if path.suffix in EXCLUDE_SUFFIXES:
        return True
    return any(part in EXCLUDE_DIRS for part in path.parts)


def _local_imports(path: Path) -> set:
    """取模块的**本地**顶层 import (同名 .py 或同名子包)。"""
    out = set()
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
    except (SyntaxError, UnicodeDecodeError):
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split('.')[0])
    return out


def resolve_closure(entry: list) -> tuple:
    """依赖闭包解析 -> (单文件模块集合, 子包集合)。

    单文件: `foo.py` 同名模块; 子包: `core` (整目录复制)。
    入口/依赖一律按**模块名** (无扩展名) 归一, 避免 'x.py' + '.py' 双扩展名。
    """
    modules, packages = set(), set()
    stack = [str(n).removesuffix('.py') for n in entry]
    seen = set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        src = SRC_DIR / f'{name}.py'
        pkg_dir = SRC_DIR / name
        if src.exists() and not _excluded(src):
            modules.add(f'{name}.py')
            stack.extend(_local_imports(src))
            continue
        if pkg_dir.is_dir() and not _excluded(pkg_dir):
            packages.add(name)
            stack.extend(_local_imports(pkg_dir / '__init__.py')
                         if (pkg_dir / '__init__.py').exists() else [])
            continue
        # 外部依赖 (numpy/pandas/akshare...) -> 忽略
    return modules, packages


def _inject_header(path: Path) -> None:
    """给生成的模块加"请勿手改"戳 (幂等: 已带戳则跳过)。"""
    text = path.read_text(encoding='utf-8')
    if '由 pack.py 从主链' in text:
        return
    lines = text.splitlines(keepends=True)
    insert_at = 0
    for i, line in enumerate(lines[:3]):
        if line.startswith('#!') or 'coding' in line:
            insert_at = i + 1
    new_text = ''.join(lines[:insert_at]) + GENERATED_HEADER + \
        ''.join(lines[insert_at:])
    path.write_text(new_text, encoding='utf-8')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def build_package(dst_dir: Path, require_stock_list: bool = False) -> dict:
    """执行打包 -> 返回 provenance 字典。"""
    skills_dst = dst_dir / 'skills'
    if skills_dst.exists():
        shutil.rmtree(skills_dst)      # 清旧产物, 避免残留文件混进新包
    skills_dst.mkdir(parents=True, exist_ok=True)

    modules, packages = resolve_closure(ENTRY_MODULES)

    copied = []
    for name in sorted(modules):
        shutil.copy2(SRC_DIR / name, skills_dst / name)
        _inject_header(skills_dst / name)
        copied.append(name)

    for pkg in sorted(packages):
        shutil.copytree(SRC_DIR / pkg, skills_dst / pkg,
                        ignore=shutil.ignore_patterns(*EXCLUDE_DIRS))
        copied.append(f'{pkg}/ (目录)')

    # ---- 资源文件: 缺失必须可见, 不静默跳过 ----
    resource_status = {}
    for name in RESOURCE_FILES:
        src = SRC_DIR / name
        if src.exists():
            shutil.copy2(src, skills_dst / name)
            copied.append(name)
            resource_status[name] = 'copied'
        else:
            resource_status[name] = 'missing'
            print(f'[WARN] 资源文件缺失: {src}')
            print('       (本仓股票池来自 parquet 缓存, 该文件仅用于股票名称映射;'
                  ' 缺失时股票名显示为代码)')

    if require_stock_list and resource_status.get('stock_list.csv') != 'copied':
        raise SystemExit('[ERROR] --require-stock-list: 缺 stock_list.csv, 拒绝出包')

    cfg = SRC_DIR / CONFIG_DIR_NAME
    if cfg.is_dir():
        shutil.copytree(cfg, skills_dst / CONFIG_DIR_NAME,
                        ignore=shutil.ignore_patterns(*EXCLUDE_DIRS))
        copied.append(f'{CONFIG_DIR_NAME}/ (目录)')

    # ---- 空包守卫: 0 个模块不是成功 ----
    n_modules = len([c for c in copied if c.endswith('.py')])
    if n_modules == 0:
        raise SystemExit(
            '[ERROR] 打包结果为空 (0 个模块) - 检查 SRC_DIR 指向与入口清单')

    provenance = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'source_commit': _git_commit(),
        'source_dir': str(SRC_DIR),
        'entry_modules': list(ENTRY_MODULES),
        'modules_packed': n_modules,
        'resource_status': resource_status,
        'files': {name: _sha256(skills_dst / name)
                  for name in sorted(copied)
                  if (skills_dst / name).is_file()},
        'note': ('本包由 pack.py 从主链 skills/ 生成; 真相源在主链, '
                 '包内文件请勿手改 (下次打包即被覆盖)'),
    }
    (skills_dst / 'PROVENANCE.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    return provenance


def main():
    parser = argparse.ArgumentParser(description='打包主链模块为离线部署包')
    parser.add_argument('--out', default=None,
                        help='输出目录 (默认: optimization_package/)')
    parser.add_argument('--require-stock-list', action='store_true',
                        help='缺 stock_list.csv 即失败 (发包场景用)')
    args = parser.parse_args()

    dst = Path(args.out) if args.out else DEFAULT_PKG_DIR
    dst.mkdir(parents=True, exist_ok=True)

    print(f'打包源目录: {SRC_DIR}')
    print(f"输出目录:   {dst / 'skills'}")

    prov = build_package(dst, require_stock_list=args.require_stock_list)
    n = len(prov['files'])
    print(f"\n[OK] 打包完成: {prov['modules_packed']} 个模块 + {n} 个文件 "
          f"+ PROVENANCE.json")
    print(f"     源 commit: {prov['source_commit']}")
    print(f"     生成时间: {prov['generated_at']}")
    print('     (真相源在主链 skills/; 包内文件请勿手改)')


if __name__ == '__main__':
    main()
