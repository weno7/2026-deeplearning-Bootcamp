# MLLM Visual Chain-of-Thought for Classification & Reasoning Segmentation

> 🏆 **2026 여름 산학협력 실습중심 딥러닝 부트캠프 — 서울시립대학교 인공지능혁신융합대학사업단장상 (2026.08)**
> 6조 eclipse · 팀 프로젝트 · 원본 팀 저장소: [jongparks/2026-AICOSS-DeepLearning-Bootcamp](https://github.com/jongparks/2026-AICOSS-DeepLearning-Bootcamp)

**English summary** — Without any fine-tuning, our team solved two vision competitions using only a pretrained MLLM (Qwen3-VL-8B-Instruct) and SAM2.1. We designed a 2-turn *Visual Chain-of-Thought* pipeline: the model first points out evidence regions as bounding boxes, then reasons over the zoomed crops to answer. We reached **0.765 accuracy** on 8-way store-type classification. For reasoning segmentation, we passed Qwen's box and point predictions to SAM2.1 and reached **0.50968 Dice** with an OR-ensemble of two prompt variants. I took part in every stage of the project, from pipeline design and prompt experiments to failure analysis and the final presentation.

| 과제 | 태스크 | 평가지표 | 최종 점수 |
|---|---|---|---|
| Problem 1 | 상권 이미지 업종 분류 (VQA, 8지선다) | Accuracy | **0.765** |
| Problem 2 | Reasoning Segmentation (이미지 + 암시적 쿼리) | Dice | **0.50968** |

---

## 내가 한 일

팀원 3명이 모든 단계를 함께 진행했고, 저는 전 과정에 참여했습니다.

- **파이프라인 설계** — Problem 1의 2-Turn Visual CoT 구조(근거 영역 탐색 → crop → 추론)를 만들고, Problem 2에서는 이 구조에 SAM2.1을 붙여 Qwen이 *어디를*, SAM이 *정확한 경계*를 맡도록 역할을 나눴습니다.
- **프롬프트 실험** — 단서 예시 제공, CoT 유도, 복수 정답 지시문(multi), box 위주 탐색 등을 바꿔 가며 점수 변화를 기록했습니다.
- **실패 원인 분석** — 프롬프트만 고쳐서는 점수가 거의 오르지 않자, 실패가 *인식 단계(Qwen)*에서 나는지 *분할 단계(SAM)*에서 나는지 분리해서 봤습니다. 고정 840×840 리사이즈로 인한 비율 왜곡, 파싱 실패, 오목한 객체 밖으로 찍히는 포인트 같은 원인을 하나씩 확인했습니다.
- **앙상블 판단** — multi 프롬프트는 단독 점수가 떨어졌지만 복수 정답은 잘 잡는다는 점에 주목했습니다. 그래서 baseline 마스크와 OR로 합쳐 최고 점수를 냈습니다.
- **발표** — 문제 정의, 실험 로그, 시행착오를 함께 정리해 최종 발표 자료(`presentation.pdf`)를 만들었습니다.

---

## 저장소 구조

```
.
├── presentation.pdf                                # 최종 발표 자료 (문제 정의 · 실험 로그 · 시행착오)
├── problem1/
│   ├── ch1_1_eclipse.ipynb                         # 업종 분류 파이프라인 (실행 출력 포함)
│   └── sample_submission.csv
└── problem2/
    ├── 01_assignment2_baseline_0.49385.ipynb       # ① baseline: Qwen3-VL + SAM2.1
    ├── 03_assignment2_multi_specialist.ipynb       # ② multi: 복수 타깃 지시문 추가
    ├── assignment2_ensemble_base_multi_only.ipynb  # ③ ①·② 마스크 OR 앙상블 (최종 제출본)
    └── sample_submission2.csv
```

Problem 2는 **① → ② → ③** 순서로 실행해야 합니다. ③은 ①·②가 만든 CSV 두 개를 입력으로 받습니다.

---

## Problem 1 — 상권 이미지 업종 분류

1000×1000 상권 이미지 200장을 보고 업종을 8개 중 하나로 고르는 과제입니다 (한식 · 양식 · 일식 · 중식 · 카페 · 베이커리 · 주점 · 동남아). 간판과 메뉴판의 **한글을 읽는 것**이 결정적이라, bbox를 직접 출력하고 한국어도 이해하는 Qwen3-VL을 골랐습니다.

```text
원본 이미지
  → Turn 1: 판단 근거 영역 bbox 3개 탐색 (간판 · 메뉴판 · 매장 전면)
  → crop (padding 10%, 최소 224×224)
  → Turn 2: 원본 + crop 3장 + CoT 프롬프트 → "Answer: X"
  → 파싱 실패 시 원본만으로 1글자 강제 출력 (fallback)
```

| 실험 | 변경 | Accuracy | 판단 |
|---|---|---|---|
| 2단계 파이프라인 | 단일 분류 → crop + 분류 | 0.735 | 채택 |
| crop 프롬프트 | 간판 · 메뉴판 등 단서 예시 제공 | 0.750 | 탐색 실패 이미지 감소 |
| crop 수 3 → 2 | 환각 억제 시도 | 0.745 | 하락, 3 유지 |
| 분류 프롬프트 | CoT 유도 + 관찰 포인트 예시 | **0.765** | 최종 |
| CLIP 분류 | 분류를 CLIP에 전담 | — | 한국어를 못 읽어 한식 편향, 폐기 |

## Problem 2 — Reasoning Segmentation

"먹잇감을 빠르게 무력화시키는 데 쓰이는 신체 부위는?"처럼 **추론이 필요한 쿼리**로 대상 영역을 분할하는 과제입니다 (평가지표: Dice).

```text
원본 이미지 + 쿼리
  → Turn 1: 쿼리 해결에 필요한 영역 bbox 최대 3개
  → Turn 2: 원본 + crop + 쿼리 → 최종 target bbox + positive point (JSON)
  → SAM2.1 (bbox + point 프롬프트) → 타깃 여러 개면 마스크 OR
  → 1000×1000 RLE 인코딩
```

| 실험 | 변경 | Dice | 판단 |
|---|---|---|---|
| Baseline | P1 파이프라인 + SAM2.1 | 0.498 | 효율적인 출발점 |
| multi | 복수 정답 지시문 2줄 추가 | 0.48 | 복수 정답은 잘 잡지만 환각 증가 |
| box 위주 탐색 | 프롬프트 변경 | 0.477 | 환각 크게 증가 |
| SAM3 교체 | 분할 모델 변경 | 0.47719 | 유의미한 차이 없음 |
| **OR 앙상블** | **baseline + multi** | **0.50968** | **최종** |

**왜 앙상블이 통했나** — baseline은 후보가 여럿일 때 하나만 고르고, multi는 복수 정답을 잡는 대신 baseline이 맞히던 것을 놓쳤습니다. 두 결과가 서로 다른 실수를 하니, 픽셀 단위로 OR하면 multi의 환각으로 잃는 것보다 복수 정답으로 얻는 Dice가 더 컸습니다.

---

## 환경 및 대회 규정

- 부트캠프 제공 GPU 서버 (Jupyter), `torch` · `transformers` · `sam2` · `pandas` · `Pillow`
- 서버에 제공된 **Qwen3-VL-8B-Instruct** / **SAM2.1 Hiera-Large**만 사용 (외부 API · 데이터 · 모델 없음, fine-tuning 없음)
- `SEED = 42`, `do_sample=False`로 결정론적 추론
- 경로는 부트캠프 서버 기준으로 하드코딩되어 있어, 다른 환경에서는 각 노트북 첫 셀의 `MODEL_PATH` · `IMAGE_DIR` · `SAM2_MODEL_PATH` · `BASE_DIR`를 수정해야 합니다.

## 배운 점

- **프롬프트보다 진단이 먼저** — 점수가 안 오를 때 어느 단계가 실패하는지부터 분리해야 엉뚱한 곳을 최적화하지 않습니다.
- **단독 점수가 낮은 실험도 버리지 않기** — multi는 혼자서는 졌지만, 다른 종류의 실수를 하는 모델이라 앙상블에서 가치가 있었습니다.
- **모델 선택은 데이터에 맞게** — CLIP이 일반적으로 강해도, 한글 간판이 핵심인 데이터에서는 한국어를 읽는 MLLM이 맞았습니다.

---

팀원: 이유진 (성균관대 컴퓨터교육과) · 박종혁 (서울시립대 컴퓨터과학부) · 강민성 (서울과학기술대 인공지능응용학과)
전체 실행 가이드와 알려진 이슈는 [원본 팀 저장소 README](https://github.com/jongparks/2026-AICOSS-DeepLearning-Bootcamp#readme)를 참고하세요.
