"""Đọc chỉ số đánh giá model từ predict_xai (evaluation.csv, by_module_*.csv)."""
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from app.core.exceptions import DataSchemaError


class ModelEvaluationRepository:
    def __init__(self, predict_xai_dir: Path):
        self._dir = Path(predict_xai_dir)

    def find_evaluation(self, progress_pct: Optional[float] = None) -> List[Dict]:
        df = self._read(self._dir / "evaluation.csv")
        if progress_pct is not None and "progress_pct" in df.columns:
            df = df[df["progress_pct"] == progress_pct]
        return self._records(df)

    def find_module_metrics(self, code_module: Optional[str] = None) -> List[Dict]:
        files = sorted(self._dir.glob("by_module_*.csv"))
        if not files:
            raise DataSchemaError(f"Không có file by_module_*.csv trong {self._dir}")
        df = self._read(files[0])
        if code_module and "module" in df.columns:
            df = df[df["module"].astype(str) == code_module]
        return self._records(df)

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise DataSchemaError(f"Không tìm thấy {path}")
        df = pd.read_csv(path, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        return df

    @staticmethod
    def _records(df: pd.DataFrame) -> List[Dict]:
        return df.astype(object).where(df.notna(), None).to_dict("records")
