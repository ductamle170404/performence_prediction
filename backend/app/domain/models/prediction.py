from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Prediction:
    student_id: int
    code_module: str
    code_presentation: str
    class_id: str
    cutoff_date: int  # ngày tương đối so với đầu kỳ (cột cutoff_day)
    n_assessments: int
    fail_probability: float
    risk_level: str
    model_version: str
    generated_at: str
    # Bổ sung khi đọc từ predict_xai. Cố ý KHÔNG có final_result/actual_fail
    # (nhãn thật, không được lộ ra API).
    progress_pct: Optional[float] = None
    predicted_positive: bool = False
    threshold: Optional[float] = None
    target_definition: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)