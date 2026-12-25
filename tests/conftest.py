# -*- coding: utf-8 -*-
"""
共享测试夹具

主链模块在 `skills/` (平铺目录), 契约测试需要按模块名 import ——
把 skills/ 放进 sys.path, 与部署包内的运行方式一致。
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / 'skills'

if str(SKILLS_DIR) not in sys.path:
    sys.path.insert(0, str(SKILLS_DIR))
