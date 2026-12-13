# AI Integrated Platform · AI 통합 플랫폼

## 프로젝트 소개

AI Integrated Platform은 수업에서 구현한 데이터 분석, 컴퓨터 비전, 생성형 AI 기능을 한 웹 인터페이스에서 실행하고 비교하기 위해 만든 기말 프로젝트입니다. 사용자는 데이터의 분포를 살펴보고, 사진 속 객체를 탐지하고, 업로드한 문서에 대해 질문할 수 있습니다.

핵심 기능인 **AI 워크플로우 스튜디오**는 한 단계의 출력을 다음 단계의 입력으로 전달합니다. 사진에서는 YOLO가 찾은 영역을 CNN에 넘겨 분류합니다. 문서에서는 RAG로 찾은 본문을 Gemini에 전달하고, 화면에 답변의 근거를 함께 표시합니다. 각 단계의 실행 상태와 소요 시간을 한 화면에서 확인할 수 있습니다.

## 주요 기능

| 기능 | 입력 | 확인할 수 있는 결과 |
| --- | --- | --- |
| Gemini 자동 답장 | 웹훅으로 받은 댓글이나 화면에서 보낸 테스트 댓글 | LangChain 에이전트가 로컬 FAQ를 참고해 Gemini로 답장 초안을 만듭니다. 검토할 수 있도록 초안을 SQLite에 저장하며 외부 서비스에 게시하지 않습니다. 동일한 댓글 ID는 중복 저장하지 않으며, 실패한 댓글은 다시 처리할 수 있습니다. |
| Titanic 분석 및 생존 예측 | Titanic 데이터셋이나 사용자가 입력한 승객 정보 | 생존율과 결측치 등 데이터의 특성을 그래프로 살펴봅니다. 분류 모델 6개의 평가 지표를 비교하고, 입력한 승객의 생존 여부와 모델이 추정한 확률을 확인합니다. |
| Baby Names 분석 | 조회할 연도 범위 및 이름 | 이름 순위, 성별·연도별 등록 건수와 선택한 이름의 연도별 추이를 확인합니다. |
| CNN 이미지 분류 | JPG, JPEG 또는 PNG 이미지 | ResNet-18의 ImageNet 출력에서 개·고양이·기타 그룹 점수를 집계합니다. 개와 고양이 중 한 그룹의 점수가 0.5를 초과할 때 해당 그룹으로 분류하고, 그 외에는 판정을 보류합니다. |
| YOLO 객체 탐지 | 이미지와 탐지 신뢰도 기준 | YOLOv8 Nano가 탐지한 객체의 종류, 신뢰도, 경계 상자와 주석을 표시한 이미지를 확인합니다. |
| RAG 문서 질의응답 | PDF 또는 TXT 파일과 질문 | 업로드한 문서에서 관련 부분을 검색합니다. 확인된 답변에는 문서명과 원문 인용을 표시하며, PDF의 경우 페이지 번호도 표시합니다. |
| AI 워크플로우 스튜디오 | 이미지 또는 문서와 선택한 워크플로우 | 이미지 탐지와 분류, 또는 문서 검색과 답변 생성을 순서대로 실행합니다. 단계별 상태와 실행 결과를 확인할 수 있습니다. |

## AI 워크플로우 스튜디오

사이드바에서 **AI 워크플로우 스튜디오**를 엽니다. **작업 공간 및 기록**에서 새 작업 공간을 만들거나 기존 작업 공간 키로 엽니다. 같은 작업 공간에서 색인된 문서와 실행 기록을 다시 볼 수 있습니다.

- **스마트 이미지 분석**에서는 YOLOv8 Nano가 원본 사진에서 객체를 찾습니다. 탐지 결과 중 개나 고양이에 해당하는 유효한 영역만 잘라 ResNet-18에 전달합니다. 대상 영역이 없으면 CNN 단계를 건너뛰고 YOLO 탐지 결과를 표시합니다. 화면에는 두 모델의 점수가 따로 표시됩니다. CNN 그룹 점수는 미보정 점수이며, YOLO가 선택한 영역을 대상으로 계산합니다.
- **스마트 문서 도우미**에서는 PDF 또는 TXT를 업로드하거나 같은 작업 공간에서 색인된 문서를 선택합니다. **문서에 질문하기** 모드에서 질문을 입력하면 Chroma에서 관련 문단을 검색해 Gemini에 전달합니다. 서비스는 Gemini가 제시한 인용문이 검색된 원문에 실제로 있는지 확인한 뒤 답변과 함께 표시합니다. PDF에는 원문의 페이지 번호도 표시합니다. 검색 결과가 비어 있거나 인용을 검증할 수 없으면 문서에서 답을 확인할 수 없다고 안내합니다. **자동 요약** 모드에서는 근거가 확인된 개요, 핵심 내용, 주요 사실과 결론을 표시합니다.

## 시스템 구성 및 기술 스택

```mermaid
flowchart LR
    User["사용자"] --> UI["Streamlit 화면"]
    UI --> API["FastAPI"]
    API --> Models["데이터 분석 · CNN · YOLO"]
    API --> DB[("SQLite")]
    API --> Search["LangChain · 문서 검색"]
    Search --> Chroma[("Chroma")]
    Search --> Gemini["Gemini API"]
    API --> Reply["LangChain 댓글 에이전트"]
    Reply --> Gemini
```

| 구성 요소 | 역할 |
| --- | --- |
| Streamlit | 한국어·영어 화면, 입력 양식과 실행 기록을 제공합니다. 그래프는 Plotly로 표시합니다. |
| FastAPI | HTTP API를 제공하고, 입력 검증과 모델 추론, 댓글 작업 및 워크플로우 실행을 담당합니다. |
| SQLite | 댓글, 답장 초안, 설정, 문서 원본과 메타데이터, 워크플로우 실행 이력을 로컬 파일에 저장합니다. |
| LangChain · Chroma | LangChain으로 문서를 분할하고 Gemini와 연동합니다. Chroma에 문서 조각과 벡터를 저장하고 질문과 관련된 조각을 찾습니다. |
| Gemini | 댓글 답장 초안과 문서 답변·요약을 생성합니다. 검색에 필요한 문서와 질문의 임베딩은 `gemini-embedding-001`로 생성합니다. |
| pandas · scikit-learn · XGBoost | 데이터 탐색, Titanic 전처리와 모델 학습·평가에 사용합니다. |
| PyTorch · torchvision · Ultralytics | 사전 학습된 ResNet-18과 YOLOv8 Nano를 실행합니다. |
| Docker Compose | FastAPI와 Streamlit을 별도 컨테이너로 실행합니다. 백엔드의 `.data`는 이름이 지정된 볼륨에 저장합니다. |

화면은 [`frontend/app.py`](frontend/app.py)와 [`frontend/views/`](frontend/views/)에서 구성합니다. 백엔드 진입점은 [`backend/main.py`](backend/main.py)이며, HTTP 경로는 [`backend/api/`](backend/api/)에서 확인할 수 있습니다. 워크플로우 단계는 [`backend/workflows/`](backend/workflows/)에 정의되어 있습니다. FastAPI 실행 후 [`/docs`](http://127.0.0.1:8000/docs)에서 전체 API를 확인할 수 있습니다.

## 설치 및 실행

### 로컬 실행

저장소를 복제한 뒤 루트 디렉터리에서 실행합니다. 로컬에서는 Python 3.11 또는 3.12를 사용합니다. Python 3.12 환경에서는 아래의 `python3.11`을 `python3.12`로 바꿉니다. 데이터와 모델 가중치를 처음 내려받을 때 인터넷 연결이 필요합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

이미지 분류·탐지와 **스마트 이미지 분석**까지 실습하려면 [`requirements-vision.txt`](requirements-vision.txt)도 설치합니다. Linux에서 CPU 전용 PyTorch를 사용하려면 먼저 CPU 인덱스에서 설치합니다. macOS에서는 두 번째 명령만 실행합니다.

```bash
# Linux에서 CPU 전용 PyTorch를 설치합니다.
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu

# 이미지 분석에 필요한 의존성을 설치합니다.
python -m pip install -r requirements-vision.txt
```

[`.env.example`](.env.example)을 복사한 `.env`에서 필요한 항목을 설정합니다. Gemini를 사용하는 기능을 테스트할 때만 유효한 키를 설정합니다. `.env`는 Git에 올리지 않습니다.

| 변수 | 용도 |
| --- | --- |
| `BACKEND_URL` | Streamlit에서 연결할 FastAPI 주소입니다. 로컬 기본값은 `http://127.0.0.1:8000`입니다. |
| `GOOGLE_API_KEY`, `GEMINI_MODEL` | Gemini 키와 생성 모델입니다. 모델 기본값은 `.env.example`을 참고합니다. 키는 댓글 초안 생성과 문서 색인·질의응답·요약에 필요합니다. |
| `COMMENT_API_TOKEN` | 댓글 API용 선택적 Bearer 토큰입니다. 설정하는 경우 FastAPI, Streamlit, 웹훅 발신자가 같은 값을 사용합니다. |
| `DATABASE_PATH`, `ANALYTICS_DIR`, `VISION_MODEL_DIR`, `RAG_DATA_DIR` | SQLite와 로컬 데이터 저장 위치를 지정합니다. 비워 두면 프로젝트 루트의 `.data/` 아래 기본 위치를 사용합니다. |

Titanic과 Baby Names 데이터를 내려받고 Titanic 모델을 학습합니다. 첫 명령은 [pydata-book의 고정된 리비전](https://github.com/wesm/pydata-book/tree/a892791ce5a3831134cfa2989033ecbb9289f1ea/datasets)에서 데이터를 가져옵니다. 두 번째 명령은 모델과 평가 결과를 기본 위치인 `.data/analytics/model/titanic.joblib`에 저장합니다. macOS에서 XGBoost가 `libomp`를 찾지 못하면 Homebrew로 `brew install libomp`를 실행합니다.

```bash
python -m backend.analytics.datasets
python -m backend.analytics.training
```

학습 코드는 KNN, 로지스틱 회귀, 가우시안 나이브 베이즈, 결정 트리, 랜덤 포레스트, XGBoost를 비교합니다. 전처리는 교차 검증의 각 학습 폴드에서 수행합니다. 모델 선택에 사용하지 않은 검증 세트에서 Recall, F1, AUROC, PR-AUC(Average Precision)를 계산합니다.

이미지 분석의 모델 가중치는 첫 추론 때 다운로드합니다. 시연 전에 다음 명령을 실행하면 ResNet-18 및 YOLOv8 Nano 가중치를 받아 SHA-256을 검증하고 기본 위치인 `.data/vision/checkpoints/`에 저장합니다.

```bash
python -m backend.vision.models
```

가상 환경을 활성화한 첫 번째 터미널에서 FastAPI를 실행합니다.

```bash
python -m uvicorn backend.main:app --reload
```

두 번째 터미널에서도 같은 환경을 활성화한 뒤 Streamlit을 실행합니다.

```bash
source .venv/bin/activate
python -m streamlit run frontend/app.py
```

브라우저에서 [Streamlit 화면](http://127.0.0.1:8501)을 열고 사이드바의 **설정**에서 API 연결 상태를 확인합니다. 다음 명령으로 FastAPI가 응답하는지도 확인할 수 있습니다. 정상 응답은 `{"status":"ok"}`입니다.

```bash
curl --fail http://127.0.0.1:8000/health
```

### Docker Compose로 실행

Docker와 Docker Compose를 사용할 수 있는 환경에서는 [`docker-compose.yml`](docker-compose.yml)로 두 서비스를 실행합니다. 로컬의 `.venv`는 필요하지 않습니다. Compose는 프런트엔드에 `BACKEND_URL=http://backend:8000`을 설정하며, Gemini를 사용할 때는 루트의 `.env`에서 필요한 값을 읽습니다.

```bash
cp -n .env.example .env
docker compose config --quiet
docker compose up --build -d
docker compose exec backend python -m backend.analytics.datasets
docker compose exec backend python -m backend.analytics.training
docker compose exec backend python -m backend.vision.models
docker compose ps
curl --fail http://127.0.0.1:8000/health
```

화면과 API의 접속 주소는 로컬 실행과 같습니다. 데이터와 가중치를 준비하는 `docker compose exec` 명령은 백엔드 컨테이너가 실행 중일 때 실행합니다.

## 사용 예시

### Titanic 데이터 탐색

1. 대시보드 또는 사이드바에서 **데이터 분석 및 머신러닝**을 엽니다.
2. **데이터 탐색** 탭에서 **Titanic**을 선택합니다.
3. 전체 **레코드** 수와 **생존율**을 확인하고 **성별 생존율** 그래프를 보여 줍니다. 이 그래프는 데이터에 기록된 생존 여부를 집계합니다. 승객 정보를 입력해 예측하려면 **생존 예측** 탭을 엽니다.

### 고양이 사진으로 스마트 이미지 분석

1. **AI 워크플로우 스튜디오**에서 **작업 공간 및 기록**을 열고 **작업 공간 만들기**를 누릅니다. 이미 열려 있는 작업 공간은 그대로 사용합니다.
2. **스마트 이미지 분석** 카드의 **템플릿 선택**을 누릅니다.
3. 저장소의 [예제 고양이 사진](frontend/assets/examples/cat.jpg)을 **이미지 업로드**에 넣고 **워크플로우 실행**을 누릅니다.
4. **실행 결과**에서 **원본 이미지**와 **탐지 결과 이미지**를 비교합니다. 표에서 YOLO가 찾은 경계 상자와 **CNN 분류**를 확인하며, 상자 안의 영역이 CNN의 입력임을 설명합니다.
5. 이전 실행은 **실행 기록**에서 선택한 뒤 **실행 보기**로 확인합니다. 결과 열람 시간이 지나면 이력만 남습니다.

### 댓글 웹훅 확인

처음에는 답장 초안 자동 생성이 꺼져 있습니다. 아래 명령으로 테스트 댓글을 저장한 뒤 화면에서 처리 상태를 확인합니다. 같은 댓글 ID로 다시 보내면 기존 댓글의 상태를 반환합니다. Gemini로 초안을 만들려면 **Gemini 자동 답장** 화면에서 자동 생성을 켜고, 키 또는 모델을 변경했다면 FastAPI를 다시 시작합니다. `COMMENT_API_TOKEN`을 설정했다면 요청에 `Authorization: Bearer <token>` 헤더를 추가합니다.

```bash
curl -i -X POST http://127.0.0.1:8000/webhook/comment \
  -H 'Content-Type: application/json' \
  -d '{"comment_id":"cmt-1001","post_id":"post-210","author":"테스트 사용자","content":"대시보드를 영어로 볼 수 있나요?"}'

curl --fail http://127.0.0.1:8000/api/comments/cmt-1001
```

## 테스트 및 한계

### 테스트 실행

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs
```

기본 테스트에는 Gemini 키가 필요하지 않습니다. 댓글 생성과 RAG의 외부 모델 호출은 테스트 대역으로 대체합니다. macOS의 새 Python 3.11 환경에서 기본 테스트 96개가 통과했고, 실제 Gemini 호출과 이미지 모델에 필요한 선택 테스트 9개는 건너뛰었습니다. 별도로 실제 가중치를 사용해 `test_vision.py`의 26개 테스트와 스튜디오의 고양이 사진 테스트를 통과했습니다.

실제 Gemini를 사용하는 테스트는 유효한 `GOOGLE_API_KEY`와 `RUN_RAG_LIVE=1`이 필요하며, 테스트에서 만든 문서를 사용합니다.

```bash
RUN_RAG_LIVE=1 python -m pytest -q -s \
  tests/test_rag.py tests/test_workflows.py tests/test_workflow_questions.py
```

실제 이미지 모델을 확인하려면 비전 의존성과 가중치를 준비합니다. 스튜디오 테스트는 저장소에 포함된 고양이 사진을 사용합니다. 개별 CNN·YOLO 테스트에 필요한 사진 세 장은 별도로 내려받습니다.

```bash
RUN_VISION_SMOKE=1 python -m pytest -q tests/test_workflows.py -k real_smart_vision

mkdir -p .data/vision/samples
curl -fsSL https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg -o .data/vision/samples/dog.jpg
curl -fsSL https://raw.githubusercontent.com/huggingface/transformers/main/tests/fixtures/tests_samples/COCO/000000039769.png -o .data/vision/samples/cats.png
curl -fsSL https://ultralytics.com/images/bus.jpg -o .data/vision/samples/bus.jpg
RUN_VISION_SMOKE=1 python -m pytest -q -s tests/test_vision.py
```

### 현재 한계

- 문서 처리는 PDF에 포함된 텍스트를 추출합니다. OCR을 지원하지 않으므로 텍스트 레이어가 없는 스캔 PDF에서는 내용을 읽을 수 없습니다.
- 댓글 초안과 문서 기능은 Gemini API 연결 및 사용량 한도의 영향을 받습니다. `missing_key` 또는 `provider_auth`는 키를, `provider_model`은 모델 설정을, `provider_quota`는 사용량 한도를 확인합니다. 댓글 처리에 실패하면 **이 댓글 재처리**로 다시 요청할 수 있습니다.
- Titanic 생존 예측은 해당 데이터셋으로 학습한 교육용 예제입니다. 비교 지표는 학습에 사용하지 않은 내부 검증 데이터에서 계산합니다.
- 워크플로우 실행 기록은 SQLite에 저장합니다. 실행 결과는 서버 메모리에 최대 15분 동안 보관하며, 서버가 재시작되거나 캐시 한도를 넘으면 더 일찍 사라질 수 있습니다.

## 개발자

Zhanna Kakenova · 경복대학교 빅데이터과
