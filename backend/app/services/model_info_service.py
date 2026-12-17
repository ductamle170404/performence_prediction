from typing import Dict, List, Optional

from app.infrastructure.repositories.model_evaluation_repository import ModelEvaluationRepository


class ModelInfoService:
    """Thông tin đánh giá model (ROC-AUC, PR-AUC, ...) để hiển thị/tham khảo."""

    def __init__(self, repo: ModelEvaluationRepository):
        self._repo = repo

    def get_evaluation(self, progress_pct: Optional[float] = None) -> List[Dict]:
        return self._repo.find_evaluation(progress_pct)

    def get_module_metrics(self, code_module: Optional[str] = None) -> List[Dict]:
        return self._repo.find_module_metrics(code_module)
