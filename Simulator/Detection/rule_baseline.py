# 역할: 단순 규칙 기반 기준선과 XGBoost(Track B/C, 보정 후)를 같은 test_set에서 비교하는 스크립트.
#       (피드백 2: "단순한 규칙 기반 기준선과 비교를 추가해서 XGBoost를 쓰는 이점을 보여 달라")
#
# 비교 대상
#   R1 (Track B·C 공통): 연락처 미저장 AND 위험 번호 대역(070 인터넷전화, 00X 국제전화) -> 피싱.
#       Track B 변수만 쓰므로 두 Track에 똑같이 적용됨. 데이터로 정하는 값 없음(예/아니오만 출력).
#       위험 대역 기준은 derived_features.py의 후보 파생 변수 is_high_risk_number_type 정의와 같음.
#   R3 (Track별 점수형): 피싱 방향이 분명한 행동요소 신호를 1점씩 더한 점수가 k 이상이면 피싱.
#       Track B 6개 신호(0~6점), Track C는 여기에 구조적 신호 4개를 더해 10개(0~10점). 가중치 없음.
#       시간 기준(5분, 1분)은 derived_features.py의 후보 파생 변수(is_rapid_s2c_contact, is_zero_gap_repeat)
#       정의를 그대로 사용 — 성능을 보고 정한 값이 아님. NaN(해당 문자/URL/재연락 없음)은 0점.
#       k는 XGBoost와 같은 방식으로 train_sub에서 F1이 최대가 되는 값으로 정하고 test_set에 고정 적용.
#   XGBoost: main.py::run_final() 보정 후(γ) 결과. 재학습하지 않고 calibration_results/
#       final_calibration_compare.json(-m calib_compare 산출물, 논문 표 5의 출처)에서 읽어 옴.
#
# 데이터·분할은 run_final()과 동일: get_or_generate_final_dataset()(저장된 parquet) -> split_data(70/30)
#   -> train_set에서 CALIBRATION_VAL_SIZE만큼 val_calib을 떼고 남은 train_sub에서 임계값 결정.
#   저장된 데이터셋을 읽으므로 build_dataset()의 프로세스 간 비결정성(WHITELIST_LIST 순서)의 영향을 받지 않음.
#
# 지표: precision / recall / F1 / PR-AUC(average_precision) / Lift@Top5% / FN·FP.
#   R1은 순위 점수가 없어 PR-AUC·Lift는 계산하지 않음(None).
#   R3 점수는 정수라 동점이 많아서, train_eval.lift_at_top_k()(동점을 행 순서대로 자름) 대신
#   동점 구간을 비율대로 포함하는 _tie_aware_lift()를 씀(행 순서에 따라 결과가 달라지지 않도록).
#
# 실행 (프로젝트 루트):
#   python -X utf8 -m Simulator.Detection.rule_baseline
# 결과: rule_baseline_results/rule_baseline.json, rule_baseline.md

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

from Simulator.Detection.train_eval import prepare_categorical, split_data
from Simulator.main import CALIBRATION_VAL_SIZE, get_or_generate_final_dataset

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_OUT_DIR = _PROJECT_ROOT / "rule_baseline_results"
_CALIB_COMPARE_PATH = _PROJECT_ROOT / "calibration_results" / "final_calibration_compare.json"
_GAMMA_KEY = "C_calibrated(train_sub, calibration 적용)"

HIGH_RISK_NUMBER_TYPES = {"070(인터넷전화)", "00X(국제)"}
RAPID_S2C_MINUTES = 5      # derived_features.is_rapid_s2c_contact 기준
ZERO_GAP_REPEAT_MINUTES = 1  # derived_features.is_zero_gap_repeat 기준


# ------------------------------------------------------------
# 규칙 정의
# ------------------------------------------------------------
def _is_high_risk_number(df):
    return df["number_type"].astype(str).isin(HIGH_RISK_NUMBER_TYPES)


def rule_r1(df):
    """R1: 연락처 미저장 AND 위험 번호 대역. 0/1 반환."""
    return ((df["in_contacts"] == 0) & _is_high_risk_number(df)).astype(int).to_numpy()


def track_b_signals(df):
    """Track B 신호 6개(각 0/1). 비교·NaN은 False로 평가되어 0점."""
    return {
        "미저장 번호": df["in_contacts"] == 0,
        "과거 통화 이력 없음": df["has_prior_history"] == 0,
        "위험 번호 대역(070·00X)": _is_high_risk_number(df),
        "순차적 복수번호 접촉": df["is_sequential_callers"] == 1,
        f"문자 후 {RAPID_S2C_MINUTES}분 이내 통화": (df["sms_to_call"] == 1) & (df["sms_to_call_gap"] <= RAPID_S2C_MINUTES),
        f"{ZERO_GAP_REPEAT_MINUTES}분 이내 재연락": (df["has_repeat_contact"] == 1) & (df["repeat_gap"] <= ZERO_GAP_REPEAT_MINUTES),
    }


def track_c_signals(df):
    """Track C 신호 10개 = Track B 6개 + 구조적 신호 4개."""
    signals = track_b_signals(df)
    signals.update({
        "발신번호-문자 내 번호 불일치": df["inner_num_differs"] == 1,
        "문자 내 번호가 대표번호 아님": (df["is_num_in_msg"] == 1) & (df["msg_number_official_match"] == 0),
        "비신뢰 URL": (df["is_url_in_msg"] == 1) & (df["is_reliable_url"] == 0),
        "앱 설치 유도 링크": df["has_appinstall_link"] == 1,
    })
    return signals


def rule_score(df, signal_fn):
    return np.sum([s.fillna(False).astype(int).to_numpy() for s in signal_fn(df).values()], axis=0)


# ------------------------------------------------------------
# 지표
# ------------------------------------------------------------
def _tie_aware_lift(y, score, k=0.05):
    """상위 k% Lift. 경계에 걸친 동점 구간은 그 구간의 피싱 비율만큼 비례 포함(행 순서와 무관)."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    cutoff = max(int(np.ceil(len(y) * k)), 1)
    expected_pos, taken = 0.0, 0
    for s in np.sort(np.unique(score))[::-1]:
        mask = score == s
        n_s, pos_s = int(mask.sum()), float(y[mask].sum())
        if taken + n_s <= cutoff:
            expected_pos += pos_s
            taken += n_s
        else:
            expected_pos += pos_s * (cutoff - taken) / n_s
            break
    base = y.mean()
    return round(float((expected_pos / cutoff) / base), 2) if base > 0 else 0.0


def _binary_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "FN": int(fn), "FP": int(fp), "TP": int(tp),
    }


def _best_threshold(y, score):
    """train_eval.evaluate()와 같은 방식: precision_recall_curve에서 F1 최대 지점의 임계값."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-10)
    return float(t[f1.argmax()])


def evaluate_score_rule(train_df, test_df, signal_fn):
    s_train = rule_score(train_df, signal_fn)
    s_test = rule_score(test_df, signal_fn)
    k = _best_threshold(train_df["is_phishing"], s_train)
    y = test_df["is_phishing"].to_numpy()
    out = _binary_metrics(y, (s_test >= k).astype(int))
    out.update({
        "threshold_k": k,
        "PR-AUC": float(average_precision_score(y, s_test)),
        "Lift@Top5%": _tie_aware_lift(y, s_test, 0.05),
        "n_signals": len(signal_fn(test_df)),
        # 신호별 발생률(정상/피싱) — 규칙 해석용 참고값(train_sub 기준, test는 보지 않음)
        "signal_rate_train(normal/phishing)": {
            name: [round(float(s[train_df["is_phishing"] == 0].fillna(False).mean()), 4),
                   round(float(s[train_df["is_phishing"] == 1].fillna(False).mean()), 4)]
            for name, s in signal_fn(train_df).items()
        },
        "score_distribution_test(정상/피싱)": {
            int(v): [int(((s_test == v) & (y == 0)).sum()), int(((s_test == v) & (y == 1)).sum())]
            for v in np.unique(s_test)
        },
    })
    return out


def load_xgboost_gamma(n_pos):
    """논문 표 5의 보정 후(γ) 결과를 calib_compare 산출물에서 읽음. FN/FP는 precision·recall에서 역산."""
    if not _CALIB_COMPARE_PATH.exists():
        return {}
    tracks = json.loads(_CALIB_COMPARE_PATH.read_text(encoding="utf-8"))["tracks"]
    out = {}
    for t in ("B", "C"):
        g = tracks[t][_GAMMA_KEY]
        tp = round(g["recall"] * n_pos)
        fp = round(tp / g["precision"] - tp) if g["precision"] > 0 else 0
        out[t] = {k: g[k] for k in ("precision", "recall", "f1", "PR-AUC", "Lift@Top5%")} | {
            "FN": n_pos - tp, "FP": fp, "TP": tp, "threshold": g["threshold"],
        }
    return out


def write_markdown(rows, meta, path):
    lines = [
        "# 규칙 기반 기준선과 XGBoost 비교",
        "",
        f"test {meta['test_size']}건(피싱 {meta['test_phishing']}건), 임계값은 train_sub({meta['train_sub_size']}건)에서 결정.",
        "",
        "| 방법 | Precision | Recall | F1-score | PR-AUC | Top 5% Lift | 미탐 / 오탐 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in rows:
        pr = "–" if m.get("PR-AUC") is None else f"{m['PR-AUC']:.4f}"
        lift = "–" if m.get("Lift@Top5%") is None else f"{m['Lift@Top5%']:.2f}"
        lines.append(f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {pr} | {lift} | {m['FN']} / {m['FP']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    df = prepare_categorical(get_or_generate_final_dataset())
    train_set, test_set = split_data(df)
    train_sub, _val_calib = train_test_split(
        train_set, test_size=CALIBRATION_VAL_SIZE, random_state=42, stratify=train_set["is_phishing"]
    )
    y_test = test_set["is_phishing"].to_numpy()
    n_pos = int(y_test.sum())
    meta = {"test_size": len(test_set), "test_phishing": n_pos, "train_sub_size": len(train_sub)}

    r1 = _binary_metrics(y_test, rule_r1(test_set)) | {"PR-AUC": None, "Lift@Top5%": None}
    r3_b = evaluate_score_rule(train_sub, test_set, track_b_signals)
    r3_c = evaluate_score_rule(train_sub, test_set, track_c_signals)
    xgb = load_xgboost_gamma(n_pos)

    rows = [("R1 (Track B·C 공통)", r1), ("R3 – Track B", r3_b), ("R3 – Track C", r3_c)]
    if xgb:
        rows += [("XGBoost – Track B", xgb["B"]), ("XGBoost – Track C", xgb["C"])]

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": "규칙 기반 기준선(R1, R3)과 XGBoost(보정 후) 비교 — 같은 test_set",
        "meta": meta,
        "rules": {
            "R1": "in_contacts==0 AND number_type in {070(인터넷전화), 00X(국제)}",
            "R3": "신호 1점씩 합산 점수 >= k (k는 train_sub에서 F1 최대)",
        },
        "results": {name: m for name, m in rows},
        "xgboost_source": str(_CALIB_COMPARE_PATH.relative_to(_PROJECT_ROOT)) if xgb else None,
    }
    json_path = _OUT_DIR / "rule_baseline.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = _OUT_DIR / "rule_baseline.md"
    write_markdown(rows, meta, md_path)

    print(md_path.read_text(encoding="utf-8"))
    for name, m in (("R3 – Track B", r3_b), ("R3 – Track C", r3_c)):
        print(f"\n[{name}] k={m['threshold_k']}  신호별 발생률(train_sub, 정상/피싱):")
        for sig, (a, b) in m["signal_rate_train(normal/phishing)"].items():
            print(f"  {sig:22s} {a:.4f} / {b:.4f}")
        print(f"  test 점수 분포(점수: 정상/피싱): {m['score_distribution_test(정상/피싱)']}")
    print(f"\n저장: {json_path}\n저장: {md_path}")


if __name__ == "__main__":
    main()
