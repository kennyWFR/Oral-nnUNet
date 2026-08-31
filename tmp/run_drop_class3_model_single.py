# -*- coding: utf-8 -*-
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_drop_class3 as s

s.base.DIFFICULTY_FILE = s.base.PROJECT / "asset" / "难度评分_模型识别单结石"
s.OUT = s.base.PROJECT / "test" / "difficulty_model_trial" / "exp_model_single_no3"
s.COHORT = "模型单结石"

if __name__ == "__main__":
    s.main()
