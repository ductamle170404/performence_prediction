"""Đọc kết quả dự báo do tool predict sinh ra (prediction/predict_xai/*.csv).

Backend KHÔNG tự tính hay ghi dự báo. Khi tool predict ghi lại file CSV
(ví dụ sau khi có cột điểm mới), repository tự nạp lại nhờ so sánh mtime,
không cần restart server.
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from app.core.exceptions import DataSchemaError
from app.domain.models.prediction import Prediction
from app.domain.policies.risk_policy import RiskPolicy
from app.infrastructure.adapters.csv_data_adapter import CsvDataAdapter

REQUIRED_COLUMNS = [
    "id_student", "code_module", "code_presentation", "progress_pct",
    "cutoff_day", "model", "probability_fail", "threshold", "predicted_positive",
]


def _to_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "1.0", "true", "yes"}
    try:
        return bool(int(value))
    except (TypeError, ValueError):  # NaN / None
        return False


def _opt_float(value) -> Optional[float]:
    return None if value is None or value != value else float(value)


class PredictionRepository:
    def __init__(self, adapter: CsvDataAdapter, predict_xai_dir: Path, risk_policy: RiskPolicy,
                 prediction_file: str = "prediction_XGBoost.csv", model_name: str = "", target_name: str = ""):
        self._adapter = adapter  # để join lớp (class_id) từ database/raw
        self._policy = risk_policy
        self._path = Path(predict_xai_dir) / prediction_file
        self._model_name = model_name
        self._target_name = target_name
        self._mtime: Optional[float] = None
        self._by_key: Dict[Tuple[int, str, str, int], Prediction] = {}
        self._by_student: Dict[Tuple[int, str, str], List[Prediction]] = {}
        self._by_class: Dict[Tuple[str, str, str], List[Prediction]] = {}
        self._cutoffs: Dict[Tuple[str, str], List[int]] = {}

    # --- queries ----------------------------------------------------------
    def find_cutoffs(self, code_module: str, code_presentation: str) -> List[int]:
        """Các mốc cutoff_day có dự báo của một course/presentation (tăng dần)."""
        self._ensure_loaded()
        return self._cutoffs.get((code_module, code_presentation), [])

    def find_prediction(self, student_id: int, code_module: str, code_presentation: str, cutoff: int) -> Optional[Prediction]:
        self._ensure_loaded()
        return self._by_key.get((student_id, code_module, code_presentation, cutoff))

    def find_student_history(self, student_id: int, code_module: str, code_presentation: str) -> List[Prediction]:
        self._ensure_loaded()
        return self._by_student.get((student_id, code_module, code_presentation), [])

    def find_latest_prediction(self, student_id: int, code_module: str, code_presentation: str) -> Optional[Prediction]:
        history = self.find_student_history(student_id, code_module, code_presentation)
        return history[-1] if history else None

    def find_class_predictions(self, code_module: str, code_presentation: str, class_id: str, cutoff: int) -> List[Prediction]:
        self._ensure_loaded()
        return [p for p in self._by_class.get((code_module, code_presentation, class_id), []) if p.cutoff_date == cutoff]

    def find_prediction_history(self, code_module: str, code_presentation: str, class_id: str) -> List[Prediction]:
        self._ensure_loaded()
        return list(self._by_class.get((code_module, code_presentation, class_id), []))

    def summary(self) -> Dict:
        self._ensure_loaded()
        return {"file": str(self._path), "rows": len(self._by_key)}

    # --- loading ------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if not self._path.exists():
            raise DataSchemaError(
                f"Chưa có file dự báo: {self._path}. Hãy chạy tool predict để tạo thư mục predict_xai."
            )
        mtime = self._path.stat().st_mtime
        if mtime != self._mtime:
            self._load(mtime)
            self._mtime = mtime

    def _load(self, mtime: float) -> None:
        df = pd.read_csv(self._path, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise DataSchemaError(f"{self._path.name} thiếu cột: {', '.join(missing)}")

        for col in ("id_student", "progress_pct", "cutoff_day", "probability_fail", "threshold"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["id_student", "cutoff_day", "probability_fail"])
        df["code_module"] = df["code_module"].astype(str).str.strip()
        df["code_presentation"] = df["code_presentation"].astype(str).str.strip()

        df = self._select(df, "model", self._model_name, "PREDICT_MODEL")
        if "target_definition" in df.columns:
            df = self._select(df, "target_definition", self._target_name, "PREDICT_TARGET")

        classes = self._class_lookup()
        generated_at = datetime.fromtimestamp(mtime).isoformat(timespec="seconds")
        has_target = "target_definition" in df.columns

        by_key: Dict[Tuple[int, str, str, int], Prediction] = {}
        for r in df.itertuples(index=False):
            sid, cm, cp = int(r.id_student), r.code_module, r.code_presentation
            class_id = classes.get((sid, cm, cp))
            if class_id is None:  # không có trong Student_class_assignment -> không gắn được lớp
                continue
            cutoff = int(round(r.cutoff_day))
            prob = min(max(float(r.probability_fail), 0.0), 1.0)
            threshold = _opt_float(r.threshold)
            by_key[(sid, cm, cp, cutoff)] = Prediction(
                student_id=sid, code_module=cm, code_presentation=cp, class_id=class_id,
                cutoff_date=cutoff,
                n_assessments=0,  # PredictionService bổ sung từ điểm đã ghi nhận
                fail_probability=round(prob, 4),
                risk_level=self._policy.classify(prob, threshold),
                model_version=str(r.model),
                generated_at=generated_at,
                progress_pct=_opt_float(r.progress_pct),
                predicted_positive=_to_bool(r.predicted_positive),
                threshold=threshold,
                target_definition=str(r.target_definition) if has_target else None,
            )

        by_student: Dict[Tuple[int, str, str], List[Prediction]] = {}
        by_class: Dict[Tuple[str, str, str], List[Prediction]] = {}
        cutoffs: Dict[Tuple[str, str], set] = {}
        for p in by_key.values():
            by_student.setdefault((p.student_id, p.code_module, p.code_presentation), []).append(p)
            by_class.setdefault((p.code_module, p.code_presentation, p.class_id), []).append(p)
            cutoffs.setdefault((p.code_module, p.code_presentation), set()).add(p.cutoff_date)
        for lst in by_student.values():
            lst.sort(key=lambda p: p.cutoff_date)
        for lst in by_class.values():
            lst.sort(key=lambda p: (p.cutoff_date, p.student_id))

        self._by_key, self._by_student, self._by_class = by_key, by_student, by_class
        self._cutoffs = {k: sorted(v) for k, v in cutoffs.items()}

    @staticmethod
    def _select(df: pd.DataFrame, column: str, wanted: str, env_name: str) -> pd.DataFrame:
        if column not in df.columns:
            return df
        if wanted:
            return df[df[column].astype(str).str.strip() == wanted]
        if df[column].nunique() > 1:
            values = ", ".join(sorted(map(str, df[column].unique()))[:5])
            raise DataSchemaError(f"File dự báo có nhiều giá trị '{column}' ({values}). Hãy đặt {env_name} trong .env.")
        return df

    def _class_lookup(self) -> Dict[Tuple[int, str, str], str]:
        df = self._adapter.read_csv("assignments")
        return {
            (int(s), cm, cp): cls
            for s, cm, cp, cls in zip(df.id_student, df.code_module, df.code_presentation, df.class_id)
        }

    def list_student_ids(self, limit: int = 5) -> List[int]:
        self._ensure_loaded()
        ids = dict.fromkeys(sid for sid, _, _ in self._by_student)
        return list(ids)[:limit]
# ========================================================================
# LEGACY (đã tắt): flow cũ — engine heuristic tự tính dự báo và lưu
# vào database/predictions. Giữ lại dưới dạng comment để tham khảo/khôi phục.
# ========================================================================
# """Lưu/đọc kết quả dự báo trong một file CSV (prototype)."""
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple
#
# import pandas as pd
#
# from app.domain.models.prediction import Prediction
# from app.infrastructure.adapters.csv_data_adapter import CsvDataAdapter
#
# Key = Tuple[int, str, str, int]
#
#
# class PredictionRepository:
#     FILE_NAME = "predictions.csv"
#
#     def __init__(self, adapter: CsvDataAdapter, output_dir: Path):
#         self._adapter = adapter  # giữ để thay bằng DB repository sau này
#         self._path = Path(output_dir) / self.FILE_NAME
#         self._records: Dict[Key, Prediction] = {}
#         self._load()
#
#     def find_prediction(self, student_id: int, code_module: str, code_presentation: str, cutoff: int) -> Optional[Prediction]:
#         return self._records.get((student_id, code_module, code_presentation, cutoff))
#
#     def find_latest_prediction(self, student_id: int, code_module: str, code_presentation: str) -> Optional[Prediction]:
#         history = self.find_student_history(student_id, code_module, code_presentation)
#         return history[-1] if history else None
#
#     def find_student_history(self, student_id: int, code_module: str, code_presentation: str) -> List[Prediction]:
#         items = [p for p in self._records.values()
#                  if p.student_id == student_id and p.code_module == code_module and p.code_presentation == code_presentation]
#         return sorted(items, key=lambda p: p.cutoff_date)
#
#     def find_prediction_history(self, code_module: str, code_presentation: str, class_id: str) -> List[Prediction]:
#         items = [p for p in self._records.values()
#                  if p.code_module == code_module and p.code_presentation == code_presentation and p.class_id == class_id]
#         return sorted(items, key=lambda p: (p.cutoff_date, p.student_id))
#
#     def save_predictions(self, records: List[Prediction]) -> None:
#         for p in records:
#             self._records[(p.student_id, p.code_module, p.code_presentation, p.cutoff_date)] = p
#         self._flush()
#
#     # --- internals --------------------------------------------------------
#     def _load(self) -> None:
#         if not self._path.exists():
#             return
#         try:
#             df = pd.read_csv(self._path)
#         except Exception:
#             return
#         for r in df.to_dict("records"):
#             p = Prediction(
#                 student_id=int(r["student_id"]), code_module=str(r["code_module"]),
#                 code_presentation=str(r["code_presentation"]), class_id=str(r["class_id"]),
#                 cutoff_date=int(r["cutoff_date"]), n_assessments=int(r["n_assessments"]),
#                 fail_probability=float(r["fail_probability"]), risk_level=str(r["risk_level"]),
#                 model_version=str(r["model_version"]), generated_at=str(r["generated_at"]),
#             )
#             self._records[(p.student_id, p.code_module, p.code_presentation, p.cutoff_date)] = p
#
#     def _flush(self) -> None:
#         self._path.parent.mkdir(parents=True, exist_ok=True)
#         pd.DataFrame([p.to_dict() for p in self._records.values()]).to_csv(self._path, index=False)
