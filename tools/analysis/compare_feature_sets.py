"""Compare all feature sets at common course-progress cutoffs.

Run from the project root:
  python tools\\analysis\\compare_feature_sets.py --data data_subset

The feature set is selected using 2014B validation PR-AUC. The selected set at
each cutoff is then refit on 2013B/2013J/2014B and evaluated once on 2014J.
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "prediction"))

import numpy as np
import pandas as pd

import predict_progress as pipeline
from features_common import KEY3, load

FEATURE_SET_MODULES = pipeline.FEATURE_SET_MODULES
DEFAULT_PROGRESS = [0, 10, 20, 30, 40, 50]
DEFAULT_TRAIN_PRESENTATIONS = ["2013B", "2013J"]
DEFAULT_VALIDATION_PRESENTATION = "2014B"
DEFAULT_TEST_PRESENTATION = "2014J"
MODEL_NAMES = ["XGBoost", "RandomForest", "LogisticRegression"]

FEATURE_SET_NOTES = {
    "kuznetsov_ews": (
        "Tóm tắt hoạt động, assessment không phải Exam đầu tiên và nhân khẩu học mã hóa thứ bậc. "
        "Module ghi rõ công thức là giả định dựa trên README, chưa phải bản tái lập đã xác minh."
    ),
    "wu_jia": (
        "Tổng lượng VLE, theo tuần, xu hướng, loại hoạt động, kết quả assessment và ít biến tĩnh. "
        "Module ghi chưa xác minh bài gốc; có dùng date_registration."
    ),
    "joive": (
        "Chuỗi không hoạt động, đại diện cho thời lượng truy cập và tần suất click. OULAD không có "
        "thời lượng session nên thời lượng được xấp xỉ từ ngày hoạt động đầu/cuối."
    ),
    "mtapsp": (
        "Năm phân đoạn clickstream cố định 54 ngày, tóm tắt TMA/CMA theo đoạn và nhân khẩu học. "
        "Đây là xấp xỉ dạng bảng cho mô hình cây, không phải LSTM/attention như bài báo."
    ),
    "xai": (
        "Trạng thái/điểm assessment, tổng và nhóm hoạt động VLE, sự kiện TMA đầu, xu hướng OU-content "
        "và nhân khẩu học; ưu tiên giải thích cho người dùng, không phải tái lập bài báo."
    ),
    "trajectory": (
        "Đều đặn, xu hướng, không hoạt động, học dồn trước hạn và trạng thái kiểu Markov theo tuần VLE. "
        "Nhiều định nghĩa/ngưỡng là heuristic được ghi trong module."
    ),
}

FEATURE_SET_PURPOSE = {
    "kuznetsov_ews": "Baseline cảnh báo sớm gọn, ghép hoạt động, assessment đầu và nhân khẩu học.",
    "wu_jia": "Nhấn mạnh tương tác những tuần đầu và hạn chế biến nhân khẩu học nhạy cảm.",
    "joive": "Kiểm tra tín hiệu từ độ bền hành vi/chuỗi không hoạt động, không dùng điểm hay nhân khẩu học.",
    "mtapsp": "Kiểm tra tương tác và kết quả assessment được gom theo phân đoạn thời gian.",
    "xai": "Ghép tín hiệu assessment/hoạt động có thể giải thích với bối cảnh nhân khẩu học.",
    "trajectory": "Kiểm tra hình dạng hành vi (đều đặn, xu hướng, không hoạt động), không dùng điểm hay nhân khẩu học.",
}


def build_snapshots(data, feature_modules, progress_values, verbose=False):
    snapshots = {
        (name, progress): []
        for name in feature_modules
        for progress in progress_values
    }

    for course in data["courses"].itertuples(index=False):
        module = course.code_module
        presentation = course.code_presentation
        length = pd.to_numeric(pd.Series([course.module_presentation_length]), errors="coerce").iloc[0]
        if pd.isna(length) or length <= 0:
            continue

        reference_module = next(iter(feature_modules.values()))
        subset = pipeline.subset_presentation(data, module, presentation, reference_module)
        if subset["studentInfo"].empty:
            continue

        for progress in progress_values:
            cutoff_day = int(np.floor(float(length) * float(progress) / 100.0))
            for name, feature_module in feature_modules.items():
                frame = feature_module.build(subset, cutoff_day)
                frame["progress_pct"] = float(progress)
                frame["cutoff_day"] = cutoff_day
                frame["presentation_length"] = int(length)
                snapshots[(name, progress)].append(frame)

        if verbose:
            print(f"Built {module}/{presentation} snapshots")

    return {
        key: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        for key, frames in snapshots.items()
    }


def fit_and_evaluate(train_df, eval_df, target_name, seed, model_name):
    y_train = pipeline.get_target(train_df, target_name).reset_index(drop=True)
    y_eval = pipeline.get_target(eval_df, target_name).reset_index(drop=True)
    X_train = pipeline.make_xy(train_df).reset_index(drop=True)
    X_eval = pipeline.make_xy(eval_df, columns=X_train.columns).reset_index(drop=True)

    model = pipeline.build_models(y_train, seed)[model_name]
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_eval)[:, 1]
    return pipeline.evaluate_probabilities(y_eval.to_numpy(), probabilities), X_train.shape[1]


def future_registration_counts(data, progress_values):
    frame = (
        data["studentInfo"][KEY3]
        .merge(
            data["studentRegistration"][KEY3 + ["date_registration", "date_unregistration"]],
            on=KEY3,
            how="left",
        )
        .merge(data["courses"], on=["code_module", "code_presentation"], how="left")
    )
    frame["date_registration"] = pd.to_numeric(frame["date_registration"], errors="coerce")
    frame["date_unregistration"] = pd.to_numeric(frame["date_unregistration"], errors="coerce")
    rows = []
    for progress in progress_values:
        cutoff = np.floor(frame["module_presentation_length"] * progress / 100.0)
        active = frame["date_unregistration"].isna() | (frame["date_unregistration"] > cutoff)
        registered_later = frame["date_registration"] > cutoff
        rows.append({
            "progress_pct": progress,
            "active_rows": int(active.sum()),
            "registered_after_cutoff": int((active & registered_later).sum()),
            "missing_registration_dates": int(frame["date_registration"].isna().sum()),
        })
    return pd.DataFrame(rows)


def markdown_table(frame, columns, headers=None, digits=3):
    headers = headers or columns
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in frame[columns].iterrows():
        values = []
        for value in row:
            if pd.isna(value):
                values.append("NA")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.{digits}f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    out,
    validation,
    model_test,
    overall,
    feature_modules,
    registration_counts,
    data,
    args,
):
    overall_table = markdown_table(
        overall,
        ["progress_pct", "model", "feature_set", "development_train_n",
         "validation_n", "refit_train_n", "test_n", "validation_pr_auc",
         "test_roc_auc", "test_pr_auc", "test_brier", "test_precision_top10",
         "test_recall_top10"],
        ["Cutoff", "Model", "Feature set", "Train n", "Validation n",
         "Train+validation n", "Test n", "Val PR-AUC", "Test ROC-AUC",
         "Test PR-AUC", "Test Brier", "Test P@10%", "Test R@10%"],
    )
    model_table = markdown_table(
        model_test,
        ["progress_pct", "model", "feature_set", "development_train_n",
         "validation_n", "train_n", "test_n", "validation_pr_auc",
         "test_roc_auc", "test_pr_auc", "test_brier", "test_precision_top10",
         "test_recall_top10"],
        ["Cutoff", "Model", "Best set on validation", "Train n",
         "Validation n", "Train+validation n", "Test n", "Val PR-AUC",
         "Test ROC-AUC", "Test PR-AUC", "Test Brier", "Test P@10%",
         "Test R@10%"],
    )
    grid_table = markdown_table(
        validation,
        ["progress_pct", "model", "feature_set", "train_n", "validation_n",
         "n_features", "positive_rate",
         "roc_auc", "pr_auc", "brier", "precision_top10", "recall_top10"],
        ["Cutoff", "Model", "Feature set", "Train n", "Validation n",
         "Features", "Positive rate", "ROC-AUC", "PR-AUC", "Brier",
         "P@10%", "R@10%"],
    )

    feature_sections = []
    for name, module in feature_modules.items():
        groups = "; ".join(
            f"**{group}** ({len(features)}): {', '.join(features)}"
            for group, features in module.FEATURE_GROUPS.items()
        )
        feature_sections.append(
            f"### {name}\n"
            f"- Vai trò dự kiến: {FEATURE_SET_PURPOSE[name]}\n"
            f"- Nội dung: {FEATURE_SET_NOTES[name]}\n"
            f"- Nhóm và cột: {groups}\n"
            f"- Nguồn mô tả trong repository: "
            f"[`{name}.py`](../../prediction/feature_sets/features_{name}.py).\n"
        )

    registration_table = markdown_table(
        registration_counts,
        ["progress_pct", "active_rows", "registered_after_cutoff",
         "missing_registration_dates"],
        ["Cutoff", "Rows currently included", "Registered after cutoff",
         "Rows with registration date missing"],
        digits=0,
    )

    prevalence_baseline = model_test.copy()
    prevalence_baseline["positive_rate"] = prevalence_baseline["test_positive_rate"]
    prevalence_baseline["constant_prevalence_brier"] = (
        prevalence_baseline["positive_rate"]
        * (1 - prevalence_baseline["positive_rate"])
    )
    baseline_table = markdown_table(
        prevalence_baseline,
        ["progress_pct", "model", "feature_set", "positive_rate",
         "constant_prevalence_brier", "test_brier"],
        ["Cutoff", "Model", "Feature set", "Test prevalence",
         "Constant-rate Brier baseline", "Model Brier"],
    )
    data_tag = Path(args.data).name
    smoke_path = out.parent / f"predict_progress_smoke_{args.target}_{data_tag}" / "evaluation.csv"
    if smoke_path.exists():
        smoke = pd.read_csv(smoke_path)
        smoke_table = markdown_table(
            smoke,
            ["progress_pct", "model", "n", "target_recall",
             "oof_recall_at_thr", "threshold", "roc_auc", "pr_auc", "brier",
             "precision_at_thr", "recall_at_thr", "flagged_rate"],
            ["Cutoff", "Model", "Test n", "Target recall", "OOF recall",
             "Threshold", "Test ROC-AUC", "Test PR-AUC", "Test Brier",
             "Test precision at threshold", "Test recall at threshold",
             "Flagged rate"],
        )
    else:
        smoke_table = "Smoke-test evaluation.csv không có trong thư mục output."

    report = f"""# Báo cáo kiểm tra pipeline và so sánh mô hình

Tạo lúc: {datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}

## Tóm tắt

- Dữ liệu: `{args.data}`; đích chạy: `{args.target}` (`at_risk` = Fail + Withdrawn; `fail_only` = chỉ Fail, Withdrawn là negative). Mặc định CLI hiện là `at_risk`.
- Quy mô nguồn: {len(data["studentInfo"]):,} dòng studentInfo, presentations: {", ".join(sorted(data["studentInfo"]["code_presentation"].dropna().unique()))}.
- So sánh {len(feature_modules)} feature set × {len(args.progress)} cutoff × 3 mô hình = {len(validation)} lượt validation.
- Chia theo presentation: **train** `{','.join(args.train_presentations)}`, **validation** `{args.validation_presentation}`, **test cuối** `{args.test_presentation}`.
- Mỗi mô hình chọn feature set theo PR-AUC validation; sau đó fit lại trên train + validation và đánh giá trên test. Các bảng ghi riêng số dòng train, validation, train+validation khi refit và test. Không dùng test để chọn feature hay mô hình.
- **Kết luận chính:** không có một feature set hay mô hình thắng ở mọi cutoff. Bảng dưới là tổ hợp tốt nhất theo validation PR-AUC cho từng cutoff; số test chỉ là kiểm tra độc lập sau lựa chọn.

## Chia tập và kết quả chọn cuối

### Tổ hợp tốt nhất theo validation ở mỗi cutoff

{overall_table}

### So sánh ba mô hình

Mỗi dòng là feature set đứng đầu validation riêng cho mô hình/cutoff tương ứng. Vì vậy test so sánh các lựa chọn đã khóa bằng validation, không phải chọn lại theo test.

{model_table}

### Brier so với baseline xác suất hằng

Baseline dự đoán cho mọi dòng bằng tỷ lệ positive của test ở cùng cutoff. Brier thấp hơn tốt hơn; chênh lệch này cho biết xác suất chưa hiệu chuẩn không nên được diễn giải như xác suất rủi ro đáng tin cậy.

{baseline_table}

### Toàn bộ validation grid

PR-AUC là chỉ số xếp hạng chính do lớp Fail ít hơn lớp không-Fail. ROC-AUC, Brier và precision/recall trong top 10% được giữ để đối chiếu; xem đủ {len(validation)} dòng dưới đây.

{grid_table}

## Cách tạo feature và mối liên hệ

Các nhánh dùng chung dữ liệu OULAD qua `features.py`/`features_common.py`: thông tin sinh viên và đăng ký, khóa học, assessment, kết quả nộp bài, log VLE và loại hoạt động. Chúng không độc lập hoàn toàn: nhiều nhánh dùng lại số click, ngày hoạt động hoặc kết quả assessment, nhưng biến đổi thành nhóm đặc trưng khác nhau. Vì vậy so sánh này cho biết bộ nào dự đoán tốt hơn trong cấu hình đã chạy, không chứng minh nhóm đó là nguyên nhân của kết quả.

{chr(10).join(feature_sections)}

### Ý nghĩa của nguồn

Nguồn dữ liệu thực nghiệm là các CSV OULAD (`courses.csv`, `assessments.csv`, `vle.csv`, `studentInfo.csv`, `studentRegistration.csv`, `studentAssessment.csv`, `studentVle.csv`) trong `{args.data}`. Theo [`make_subset.py`](../../tools/data/make_subset.py), `data_subset` là mẫu 20% theo `(code_presentation, final_result)`, seed 42; đây là một mẫu phân tầng duy nhất, không phải đánh giá trên full data hay nhiều seed. Phần tên nghiên cứu/ý tưởng phía trên là những gì ghi trong docstring của các module; các module tự ghi chú rằng một số cách tính là giả định hoặc không tái lập bài báo. Tôi không xác minh độc lập nội dung hay kết quả của các bài báo, nên không coi các nhánh này là reproduction đã được khoa học xác nhận.

## Rà soát `predict_progress`

### Đã xác minh

1. **Target không lọt vào X:** `make_xy` loại `final_result`, `at_risk`, `fail_only`, `final_score` và metadata cutoff khỏi ma trận mô hình. Mỗi feature set chỉ xuất các cột khai báo trong `FEATURES`.
2. **Cutoff:** pipeline quy đổi phần trăm thành `floor(module_presentation_length × progress / 100)` theo từng presentation; các log VLE và assessment được lọc theo ngày cutoff.
3. **Test không được dùng chọn threshold:** pipeline gốc dùng leave-one-presentation-out OOF trên các presentation train để lấy ngưỡng recall mục tiêu. Tuy nhiên, pipeline gốc không có validation riêng để chọn feature/model; thí nghiệm trong báo cáo này bổ sung validation riêng.
4. **Rà leakage có giới hạn:** kiểm tra có sẵn chạy thành công cho cả 6 bộ tại ngày 28; không phát hiện khác biệt ở các feature trong lần kiểm tra đó. Đây không phải chứng minh mọi đường dữ liệu ở mọi cutoff đều sạch.
5. **Smoke test CLI:** chạy `predict_progress.py` với `--data data_subset --progress 50 --feature-set xai --no-shap --no-lime`; cả XGBoost, Random Forest và Logistic Regression đều fit và ghi output thành công. Đây chỉ xác minh một cấu hình/cutoff, không thay thế ma trận validation phía trên.

Kết quả đầy đủ của smoke test và threshold OOF tại cutoff 50%:

{smoke_table}

### Vấn đề cần xử lý

1. **Roster trước ngày đăng ký — rủi ro về thời gian/đối tượng dự đoán.** `features_common.base_frame()` chỉ loại người đã unregistered trước hoặc tại cutoff; không loại người có `date_registration > cutoff`. Theo `data_subset`, số dòng vẫn được đưa vào roster nhưng ngày đăng ký nằm sau cutoff là:

{registration_table}

`features_wu_jia` còn đưa `date_registration` trực tiếp vào mô hình. Do đó tại cutoff sớm, mô hình có thể nhận một giá trị chỉ xảy ra trong tương lai; đồng thời toàn bộ nhánh có thể sinh dự đoán cho người chưa đăng ký. `features_common.leakage_check()` cắt VLE, nộp bài và unregistration nhưng không cắt/kiểm tra registration, nên lần audit trước không bắt được trường hợp này. Nên lọc roster thành đã đăng ký tại cutoff và cập nhật audit; sau đó chạy lại toàn bộ đánh giá.
2. **OOF chọn threshold chưa phải walk-forward.** `oof_probabilities()` để mỗi presentation lần lượt làm validation nhưng train trên mọi presentation còn lại. Ví dụ fold 2013B có thể học từ 2013J và 2014B. Không dùng test 2014J, nhưng không mô phỏng nghiêm ngặt quá trình chỉ dùng quá khứ để dự báo tương lai. Nên thay bằng rolling/forward-chaining cho threshold.
3. **Xác suất chưa được hiệu chuẩn.** XGBoost dùng `scale_pos_weight`; Random Forest và Logistic Regression dùng `class_weight="balanced"`. Trọng số lớp hữu ích cho xếp hạng nhưng có thể làm xác suất thô lệch. Đối chiếu Brier trong bảng trên; nếu giao diện hiển thị “xác suất”, hãy hiệu chuẩn bằng validation/OOF theo thời gian, không fit calibrator trên test.
4. **Kết quả phụ thuộc định nghĩa nhãn.** Mặc định CLI hiện là `at_risk` (Fail + Withdrawn). Dùng `--target fail_only` nếu muốn loại Withdrawn khỏi nhóm positive.
5. **Tập dữ liệu là subset.** Kết quả không đại diện đầy đủ cho `data_pure`/`data_using`; trước khi chốt mô hình nên chạy lại toàn bộ pipeline trên dữ liệu đầy đủ, sau khi sửa roster/leakage.
6. **Đường dẫn dữ liệu mặc định sai trong repo này.** CLI đặt `--data` mặc định là `data`, nhưng workspace hiện có `data_pure`, `data_subset`, `data_using` và không có thư mục `data`. Vì vậy cần truyền `--data` rõ ràng; nếu không, loader sẽ không tìm thấy CSV.

### Thông số hiện tại và nên thử tiếp

- XGBoost: 400 cây, depth 5, learning rate 0.05, subsample/colsample 0.8, `scale_pos_weight=negative/positive`.
- Random Forest: 300 cây, `min_samples_leaf=3`, `class_weight="balanced"`.
- Logistic Regression baseline: median imputation, standard scaling, `max_iter=1500`, `class_weight="balanced"`.
- Seed 42; mục tiêu recall mặc định trong pipeline gốc là 0.85. So sánh trong báo cáo dùng probability ranking metrics, chưa chọn threshold.
- Các bộ có ngưỡng heuristic cần ablation/sensitivity test trên validation: `LOW_T=30`, `MIN_WEEKS=3` trong trajectory; 54 ngày/segment trong MTAPSP; ngưỡng cutoff theo ngày của từng bài không đồng nhất, nên so sánh này chuẩn hóa bằng phần trăm tiến độ.
- Thứ tự hợp lý: sửa roster + audit trước; sau đó walk-forward validation, calibration, và tuning nhỏ có giới hạn. Chỉ mở rộng grid/tối ưu siêu tham số sau khi có baseline trên full data.

## Tệp nguồn chính

- [Pipeline train/evaluate](../../prediction/predict_progress.py)
- [Feature helpers và leakage check](../../prediction/features_common.py)
- [Nhãn và loader OULAD](../../prediction/features.py)
- [Script chạy thí nghiệm](../../tools/analysis/compare_feature_sets.py)
- [Tạo mẫu dữ liệu subset](../../tools/data/make_subset.py)
"""
    (out / "report.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Compare six feature sets with temporal splits (default target: at_risk)."
    )
    parser.add_argument("--data", default="data_subset")
    parser.add_argument("--progress", nargs="+", type=float, default=DEFAULT_PROGRESS)
    parser.add_argument(
        "--target", choices=["at_risk", "fail_only"], default="at_risk",
        help="at_risk=Fail+Withdrawn (default); fail_only=Fail only.",
    )
    parser.add_argument("--train-presentations", nargs="+", default=DEFAULT_TRAIN_PRESENTATIONS)
    parser.add_argument("--validation-presentation", default=DEFAULT_VALIDATION_PRESENTATION)
    parser.add_argument("--test-presentation", default=DEFAULT_TEST_PRESENTATION)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "temp" / "feature_set_comparison")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    held_out = {args.validation_presentation, args.test_presentation}
    if len(held_out) != 2 or set(args.train_presentations) & held_out:
        raise ValueError("Train, validation, and test presentations must be disjoint.")

    feature_modules = {
        name: importlib.import_module(module_path)
        for name, module_path in FEATURE_SET_MODULES.items()
    }
    data = load(args.data)
    started = time.perf_counter()
    snapshots = build_snapshots(data, feature_modules, args.progress, args.verbose)
    print(f"Feature snapshots built in {time.perf_counter() - started:.1f}s")

    validation_rows = []
    train_presentations = set(args.train_presentations)
    for progress in args.progress:
        for name in feature_modules:
            snapshot = snapshots[(name, progress)]
            train_df = snapshot[snapshot["code_presentation"].isin(train_presentations)]
            validation_df = snapshot[
                snapshot["code_presentation"].eq(args.validation_presentation)
            ]
            if train_df.empty or validation_df.empty:
                raise ValueError(
                    f"Missing train/validation rows for {name} at {progress:g}% "
                    f"(train={len(train_df)}, validation={len(validation_df)})"
                )
            for model_name in MODEL_NAMES:
                metrics, n_features = fit_and_evaluate(
                    train_df, validation_df, args.target, args.seed, model_name
                )
                validation_rows.append({
                    "progress_pct": progress,
                    "model": model_name,
                    "feature_set": name,
                    "target": args.target,
                    "train_presentations": ",".join(args.train_presentations),
                    "validation_presentation": args.validation_presentation,
                    "train_n": len(train_df),
                    "validation_n": len(validation_df),
                    "n_features": n_features,
                    **metrics,
                })

    validation = pd.DataFrame(validation_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    validation.to_csv(args.out / "validation_metrics.csv", index=False)

    model_test_rows = []
    for progress in args.progress:
        at_cutoff = validation[validation["progress_pct"].eq(progress)]
        for model_name in MODEL_NAMES:
            ranked = at_cutoff[at_cutoff["model"].eq(model_name)].sort_values(
                ["pr_auc", "roc_auc", "brier"],
                ascending=[False, False, True],
                na_position="last",
            )
            selected = ranked.iloc[0]
            selected_name = str(selected["feature_set"])
            snapshot = snapshots[(selected_name, progress)]
            fit_df = snapshot[
                snapshot["code_presentation"].isin(
                    train_presentations | {args.validation_presentation}
                )
            ]
            test_df = snapshot[
                snapshot["code_presentation"].eq(args.test_presentation)
            ]
            if fit_df.empty or test_df.empty:
                raise ValueError(
                    f"Missing final train/test rows for {model_name}/{selected_name} "
                    f"at {progress:g}% (train={len(fit_df)}, test={len(test_df)})"
                )
            metrics, n_features = fit_and_evaluate(
                fit_df, test_df, args.target, args.seed, model_name
            )
            model_test_rows.append({
                "progress_pct": progress,
                "model": model_name,
                "feature_set": selected_name,
                "target": args.target,
                "selection_metric": "validation PR-AUC",
                "validation_pr_auc": selected["pr_auc"],
                "validation_roc_auc": selected["roc_auc"],
                "validation_brier": selected["brier"],
                "train_presentations": ",".join(
                    args.train_presentations + [args.validation_presentation]
                ),
                "test_presentation": args.test_presentation,
                "development_train_n": int(selected["train_n"]),
                "validation_n": int(selected["validation_n"]),
                "train_n": len(fit_df),
                "test_n": len(test_df),
                "n_features": n_features,
                **{f"test_{key}": value for key, value in metrics.items()},
            })

    model_test = pd.DataFrame(model_test_rows)
    overall_rows = []
    for progress in args.progress:
        winner = validation[validation["progress_pct"].eq(progress)].sort_values(
            ["pr_auc", "roc_auc", "brier"],
            ascending=[False, False, True],
            na_position="last",
        ).iloc[0]
        test_winner = model_test[
            model_test["progress_pct"].eq(progress)
            & model_test["model"].eq(winner["model"])
        ].iloc[0]
        overall_rows.append({
            "progress_pct": progress,
            "model": winner["model"],
            "feature_set": winner["feature_set"],
            "development_train_n": int(winner["train_n"]),
            "validation_n": int(winner["validation_n"]),
            "refit_train_n": int(test_winner["train_n"]),
            "test_n": int(test_winner["test_n"]),
            "validation_pr_auc": winner["pr_auc"],
            "test_roc_auc": test_winner["test_roc_auc"],
            "test_pr_auc": test_winner["test_pr_auc"],
            "test_brier": test_winner["test_brier"],
            "test_precision_top10": test_winner["test_precision_top10"],
            "test_recall_top10": test_winner["test_recall_top10"],
        })
    overall = pd.DataFrame(overall_rows)

    model_test.to_csv(args.out / "final_test_metrics.csv", index=False)
    model_test.to_csv(args.out / "selected_feature_sets.csv", index=False)
    overall.to_csv(args.out / "overall_selected.csv", index=False)
    registration_counts = future_registration_counts(data, args.progress)

    metadata = {
        "data": str(Path(args.data)),
        "feature_sets": list(feature_modules),
        "models": MODEL_NAMES,
        "progress_pct": args.progress,
        "target": args.target,
        "selection_rule": (
            "For each model/cutoff, highest validation PR-AUC; ties use ROC-AUC "
            "then lower Brier score"
        ),
        "train_presentations": args.train_presentations,
        "validation_presentation": args.validation_presentation,
        "test_presentation": args.test_presentation,
        "seed": args.seed,
        "leakage_note": (
            "The final test presentation is not used for model or feature-set selection. "
            "Each model's best feature set is selected independently at each cutoff."
        ),
    }
    (args.out / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(
        args.out,
        validation,
        model_test,
        overall,
        feature_modules,
        registration_counts,
        data,
        args,
    )

    print("\n=== Overall validation winner by cutoff ===")
    print(overall.round(4).to_string(index=False))
    print("\n=== Final test metrics by model (validation-selected feature sets) ===")
    print(model_test.round(4).to_string(index=False))
    print(f"\nFull report saved to: {(args.out / 'report.md').resolve()}")
    print(f"\nResults saved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
