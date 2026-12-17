from typing import Optional

from fastapi import APIRouter, Depends

from app.dependencies import get_model_info_service
from app.services.model_info_service import ModelInfoService

router = APIRouter(prefix="/api/model", tags=["model"])


@router.get("/evaluation")
def get_evaluation(progress_pct: Optional[float] = None, service: ModelInfoService = Depends(get_model_info_service)):
    return service.get_evaluation(progress_pct)


@router.get("/modules")
def get_module_metrics(code_module: Optional[str] = None, service: ModelInfoService = Depends(get_model_info_service)):
    return service.get_module_metrics(code_module)
