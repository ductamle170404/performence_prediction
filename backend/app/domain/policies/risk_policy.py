class RiskPolicy:
    """Quy tắc nghiệp vụ chuyển xác suất thành mức nguy cơ."""

    LOW, MEDIUM, HIGH = "LOW", "MEDIUM", "HIGH"

    def __init__(self, medium_threshold: float, high_threshold: float, at_risk_threshold: float,
                 medium_ratio: float = 0.5):
        if not 0 <= medium_threshold <= high_threshold <= 1:
            raise ValueError("Cần 0 <= medium <= high <= 1")
        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold
        self.at_risk_threshold = at_risk_threshold
        self.medium_ratio = medium_ratio

    def classify(self, fail_probability: float, model_threshold=None) -> str:
        """Nếu có ngưỡng của model (cột `threshold` trong predict_xai):
        HIGH  = vượt ngưỡng model (khớp `predicted_positive`),
        MEDIUM = từ medium_ratio * ngưỡng trở lên, còn lại LOW.
        Nếu không có ngưỡng model thì dùng ngưỡng cấu hình trong .env."""
        if model_threshold is not None:
            if fail_probability >= model_threshold:
                return self.HIGH
            if fail_probability >= model_threshold * self.medium_ratio:
                return self.MEDIUM
            return self.LOW
        if fail_probability >= self.high_threshold:
            return self.HIGH
        if fail_probability >= self.medium_threshold:
            return self.MEDIUM
        return self.LOW

    def is_at_risk(self, fail_probability: float) -> bool:
        """Chỉ dùng khi không có predicted_positive từ model."""
        return fail_probability >= self.at_risk_threshold
