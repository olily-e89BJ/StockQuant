# -*- coding: utf-8 -*-
"""
部署包门禁测试

门禁要抓的 (对应旧实现的四个缺陷):
  1. 路径基准 CWD 相对 -> 从任意目录构建结果必须一致
  2. 空包被当成成功包 -> 0 模块必须报错
  3. 旧产物残留 -> 重新构建前必须清空
  4. 资源缺失静默跳过 -> 缺失必须可见并记入 PROVENANCE

另加: 产物与主链逐字节一致、生成戳、PROVENANCE 溯源、.bak 排除、
产物可 import、入口脚本入库且用 __file__ 基准。
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / 'skills'
PACK_SCRIPT = REPO_ROOT / 'pack.py'
PKG_DIR = REPO_ROOT / 'optimization_package'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    """构建一次部署包 (在仓库根运行, 与真实用法一致)。"""
    out = tmp_path_factory.mktemp('pkg')
    proc = subprocess.run(
        [sys.executable, str(PACK_SCRIPT), '--out', str(out)],
        capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, f'pack.py 失败:\n{proc.stdout}\n{proc.stderr}'
    return out


class TestPackScriptHygiene:
    def test_pack_script_is_version_controlled(self):
        """构建工具本身必须受版本控制 (否则治理决策无法复现/评审)。"""
        proc = subprocess.run(['git', '-C', str(REPO_ROOT), 'ls-files',
                               '--error-unmatch', 'pack.py'],
                              capture_output=True, text=True)
        assert proc.returncode == 0, 'pack.py 未被 git 跟踪'

    def test_pack_script_uses_file_relative_base(self):
        """路径基准必须是 __file__, 不能是 CWD 相对。"""
        src = PACK_SCRIPT.read_text(encoding='utf-8')
        assert "Path(__file__).resolve().parent" in src
        assert "Path('skills')" not in src, '不得使用 CWD 相对的源目录'

    def test_entry_modules_exist_in_main_chain(self):
        """入口清单里的模块必须真实存在。"""
        import importlib.util
        spec = importlib.util.spec_from_file_location('_bpack', PACK_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        missing = [m for m in mod.ENTRY_MODULES
                   if not (SKILLS_DIR / m).exists()]
        assert not missing, f'入口模块在主链不存在: {missing}'

    def test_closure_includes_all_entry_modules(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('_bpack2', PACK_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        modules, _ = mod.resolve_closure(mod.ENTRY_MODULES)
        for name in mod.ENTRY_MODULES:
            assert name in modules, f'闭包未覆盖入口模块: {name}'

    def test_closure_ignores_external_deps(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('_bpack3', PACK_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        modules, _ = mod.resolve_closure(['historical_data_manager.py'])
        assert not any(m.startswith('pandas') for m in modules)
        assert not any(m.startswith('akshare') for m in modules)

    def test_closure_picks_up_local_dependencies(self):
        """依赖闭包必须把本地 import 的模块一起带上。"""
        import importlib.util
        spec = importlib.util.spec_from_file_location('_bpack4', PACK_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        modules, _ = mod.resolve_closure(['optimization_engine.py'])
        # optimization_engine 依赖 historical_data_manager (本地)
        assert 'historical_data_manager.py' in modules


class TestPackageContent:
    def test_provenance_recorded(self, built):
        prov = json.loads((built / 'skills' / 'PROVENANCE.json')
                          .read_text(encoding='utf-8'))
        assert prov['source_commit'] and prov['source_commit'] != 'unknown'
        assert prov['generated_at']
        assert prov['files'], 'PROVENANCE 未记录任何文件'
        assert prov['note']

    def test_package_not_empty(self, built):
        prov = json.loads((built / 'skills' / 'PROVENANCE.json')
                          .read_text(encoding='utf-8'))
        assert prov['modules_packed'] > 0, '空包不得视为成功'

    def test_no_backup_files_in_package(self, built):
        """备份文件 (.bak) 不得进入产物。"""
        baks = list((built / 'skills').rglob('*.bak'))
        assert not baks, f'产物含备份文件: {baks}'

    def test_bytes_identical_to_main_chain(self, built):
        """包内文件必须与主链逐字节一致 (仅允许注入戳的差异)。"""
        for src in sorted(SKILLS_DIR.glob('*.py')):
            dst = built / 'skills' / src.name
            if not dst.exists():
                continue
            a = src.read_text(encoding='utf-8')
            b = dst.read_text(encoding='utf-8')
            b = b.replace('# 本文件由 pack.py 从主链 skills/ 自动生成 - 请勿手改\n'
                          '# (下次打包即被覆盖; 改动请改主链, 再重跑 pack.py)\n', '')
            assert a == b, f'{src.name} 与主链不一致'

    def test_generated_header_present(self, built):
        target = built / 'skills' / 'optimization_engine.py'
        assert '由 pack.py 从主链' in target.read_text(encoding='utf-8')

    def test_resource_status_recorded(self, built):
        """资源文件缺失必须记入 PROVENANCE (不得静默跳过)。"""
        prov = json.loads((built / 'skills' / 'PROVENANCE.json')
                          .read_text(encoding='utf-8'))
        assert 'stock_list.csv' in prov['resource_status']

    def test_product_is_importable(self, built):
        """产物必须能 import (旧实现漏打依赖会导致这一步直接炸)。"""
        code = ('import sys; sys.path.insert(0, %r); '
                'import optimization_engine, optimized_params, interop_export; '
                'print("OK")' % str(built / 'skills'))
        proc = subprocess.run([sys.executable, '-c', code],
                              capture_output=True, text=True, cwd='/tmp')
        assert proc.returncode == 0, f'产物不可 import:\n{proc.stderr[-2000:]}'
        assert 'OK' in proc.stdout


class TestPackageDeterminism:
    def test_cwd_independent(self, tmp_path):
        """从不同 CWD 构建, 产物必须完全一致。"""
        a = tmp_path / 'a'
        b = tmp_path / 'b'
        for out, cwd in ((a, str(REPO_ROOT)), (b, '/tmp')):
            proc = subprocess.run(
                [sys.executable, str(PACK_SCRIPT), '--out', str(out)],
                capture_output=True, text=True, cwd=cwd)
            assert proc.returncode == 0, proc.stderr[-1000:]
        pa = json.loads((a / 'skills' / 'PROVENANCE.json')
                        .read_text(encoding='utf-8'))
        pb = json.loads((b / 'skills' / 'PROVENANCE.json')
                        .read_text(encoding='utf-8'))
        assert set(pa['files']) == set(pb['files'])
        for name in pa['files']:
            assert pa['files'][name] == pb['files'][name], \
                f'{name} 在不同 CWD 下产物不一致'

    def test_stale_files_removed(self, tmp_path):
        """重新构建必须清掉旧产物 (否则残留文件混进新包)。"""
        out = tmp_path / 'stale'
        (out / 'skills').mkdir(parents=True)
        stale = out / 'skills' / 'STALE_LEFTOVER.py'
        stale.write_text('# 上一轮残留', encoding='utf-8')
        proc = subprocess.run(
            [sys.executable, str(PACK_SCRIPT), '--out', str(out)],
            capture_output=True, text=True, cwd=str(REPO_ROOT))
        assert proc.returncode == 0, proc.stderr[-1000:]
        assert not stale.exists(), '旧产物残留未被清理'


class TestEmptyPackageGuard:
    def test_empty_package_raises(self, tmp_path, monkeypatch):
        """入口清单指向不存在的模块时必须报错, 而不是报告"打包完成"。"""
        import importlib.util
        spec = importlib.util.spec_from_file_location('_bpack5', PACK_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        monkeypatch.setattr(mod, 'ENTRY_MODULES', ['__no_such_module__.py'])
        with pytest.raises(SystemExit):
            mod.build_package(tmp_path / 'empty')


class TestEntryScripts:
    """部署包的入口脚本必须入库, 且路径基准为 __file__。"""

    ENTRY = ['README.md', 'fetch_data.py', 'requirements.txt',
             'run_fetch.bat', 'run_optimize.bat', 'run_optimize.py']

    @pytest.mark.parametrize('name', ENTRY)
    def test_entry_script_is_version_controlled(self, name):
        proc = subprocess.run(
            ['git', '-C', str(REPO_ROOT), 'ls-files', '--error-unmatch',
             f'optimization_package/{name}'],
            capture_output=True, text=True)
        assert proc.returncode == 0, f'optimization_package/{name} 未入库'

    @pytest.mark.parametrize('name', ['fetch_data.py', 'run_optimize.py'])
    def test_entry_script_uses_file_relative_base(self, name):
        src = (PKG_DIR / name).read_text(encoding='utf-8')
        assert 'Path(__file__).resolve().parent' in src, \
            f'{name} 的路径基准必须是 __file__'
        assert "default='stock_data'" not in src, \
            f'{name} 的默认数据目录不得是 CWD 相对'

    def test_entry_scripts_present_in_package_dir(self):
        # 默认部署包目录 (optimization_package/) 必须含全部入口脚本。
        # 注意语义: pack.py 的 --out 只生成 skills/ (构建产物部分);
        # 入口脚本是入库在 optimization_package/ 的, 与 --out 无关。
        for name in self.ENTRY:
            assert (PKG_DIR / name).exists(), f'部署包缺入口脚本: {name}'
