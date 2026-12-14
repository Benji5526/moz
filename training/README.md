# 학습 프로그램 (탐지 모델 추가 학습)

모자이크 앱과 따로 도는 스크립트 묶음이다. 앱은 여기서 만든 모델 파일을 "탐지 모델 파일" 칸에서 고르기만 한다.
모든 과정은 이 PC 안에서만 돈다. 학습 도구(Ultralytics)는 온라인 확인·다운로드·통계 전송을 끈 상태로 실행한다(`common.py`).

## 앱에서 하기 (터미널 없이)

모자이크 앱의 메뉴 **학습 > 학습 창 열기**에서 아래 순서를 버튼으로 진행할 수 있다: 1 정답 만들기 → 2 자료 만들기 → 3 학습 →
4 비교 → 5 모델 관리. 각 단계는 앱과 별개의 프로세스로 돌아서 창이나 앱을 닫아도 계속되고, 다시 열면 진행 상황이 이어서 보인다.
화면에는 숫자만 나오고 영상의 장면은 나오지 않는다. 아래의 명령들은 그 창이 내부에서 실행하는 것과 같다.

빌드본(EXE)에는 학습 도구가 들어 있지 않다. EXE에서 학습 창을 쓰려면 EXE 폴더의 `config\train_home.txt` 첫 줄에 이 프로젝트 폴더
경로를 적는다(없으면 학습 창이 꺼진 상태로 안내만 보여 준다).

## 준비 (한 번)

학습 도구는 앱 환경(`.venv`)이 아니라 학습 전용 환경(`.venv-train`)에 설치한다. PyTorch·OpenCV는 앱 환경 것을 같이 쓴다
(`.venv-train/Lib/site-packages/_app_env.pth`가 앱 환경의 패키지 폴더를 가리킨다).

    <기본 파이썬> -m venv .venv-train
    (위 .pth 파일 만들기)
    .venv-train\Scripts\python.exe -m pip install ultralytics onnx

Ultralytics는 AGPL-3.0이다. 이 폴더의 스크립트와 여기서 만든 모델을 남에게 배포하면 그 조건이 따라온다.

## 순서

1. **정답 만들기**: 원본과, 그 원본을 이미 모자이크한 영상의 짝에서 "가려진 자리"를 뽑는다.

       .venv\Scripts\python.exe tools\pair_labels.py 원본.mp4 모자이크본.mp4

   출력된 요약을 먼저 본다. `background_difference`가 크면(대략 6 이상) 두 영상이 잘 안 맞는 것이고,
   `static_places`에 뭔가 있으면 로고·자막이거나 움직이지 않는 대상이다(로고가 맞을 때만 `--drop-static`).

   두 영상의 길이가 달라도 된다. 처음과 끝을 작은 흑백 그림으로 맞춰 보고 프레임이 얼마나 어긋났는지 찾는다(`alignment`).
   처음과 끝의 어긋남이 다르면 중간에서 한 군데가 잘린(또는 더 들어간) 것으로 보고 그 자리를 찾아 두 구간(`segments`)으로
   나눠 비교한다. 두 군데 이상 잘린 영상, 속도를 바꾼 영상, 프레임 속도가 다른 영상은 못 맞춘다(구간별 `difference`가 크게 나온다).
   기본으로 5프레임마다 한 장만 비교한다(`--every`). 그래도 두 영상을 끝까지 풀어야 해서 4K 긴 영상은 시간이 걸린다.

2. **학습 자료 만들기**: 원본에서 프레임을 뽑아 이미지와 정답 파일로 만든다.

       .venv\Scripts\python.exe training\make_dataset.py 이름 --video 원본1.mp4 --video 원본2.mp4

   `training/data/이름/`에 생긴다. 영상의 프레임이 그대로 들어 있으므로 이 폴더는 git에 올리지 않는다.

   정답 영역은 쓰기 전에 다듬는다. 두 영상을 비교해 만든 정답에는 압축 차이로 생긴 자잘한 조각이 많이 섞이기 때문이다.
   가까운 조각(화면 너비의 1% 이내, `--merge-gap`)은 한 상자로 합치고, 화면의 0.3%(`--min-area`)보다 작거나 앞뒤 비교
   프레임에 겹치는 것이 없는 영역은 버리고, 화면의 25%(`--max-area`)를 넘는 영역이 있는 프레임은 통째로 뺀다.
   정답 파일 자체는 바꾸지 않는다. `--raw-labels`를 주면 다듬지 않는다.

   **검증용을 나누는 방법이 두 가지다.**
   - `--val-video 원본.mp4`(여러 번 가능): 그 영상은 통째로 검증용이 되고 학습에는 한 프레임도 쓰지 않는다.
     "처음 보는 영상에서 어떤가"를 알려 주는 유일한 방법이다.
   - 지정하지 않으면 각 영상에서 시간 구간을 떼어 검증용으로 쓴다. 같은 사람, 같은 장소, 같은 카메라라서
     학습이 망가졌는지 확인하는 데만 쓸 수 있다.

   어느 방법을 썼는지, 어느 영상(지문)이 어느 쪽에 들어갔는지는 `manifest.json`에 남는다. 자료 폴더는 `data_root`
   설정을 따른다(이 PC는 `C:\moz-data\training\data`).

3. **학습**:

       .venv-train\Scripts\python.exe training\train.py 이름 --base 기본가중치.pt --epochs 100

   `--base`는 이미 이 PC에 있는 가중치 파일이어야 한다(자동으로 받지 않는다). 가중치 없이 `--base yolov8n.yaml`로도
   돌릴 수 있지만 자료가 아주 많아야 쓸 만해진다. 결과는 `training/runs/이름/train/`의 `model.onnx`,
   `model.labels.json`(클래스 이름과 입력 크기, 앱이 onnx 옆에서 읽는다), `report.json`.

   속도: 기본으로 이미지 준비를 여러 프로세스가 하고(`--workers`, 0이면 예전처럼 한 줄), 푼 이미지를 메모리에 둔다
   (`--cache ram`, 모자라면 알아서 안 쓴다). 검증 점수가 20회 동안 나아지지 않으면 일찍 멈춘다(`--patience`, 0이면 끝까지).
   중간에 끊긴 학습은 `--resume`으로 마지막에 끝난 회차부터 잇는다(설정은 처음 것 그대로).

   몇 시간짜리 학습을 Claude 세션에서 띄우면 그 앱이 꺼질 때 같이 꺼진다(2026-12-10에 두 번). 터미널이나 앱의 학습 창에서 띄운다.

4. **비교**: 앱이 쓰는 탐지 코드로 검증용 프레임을 돌려 표준 모델과 비교한다.

       .venv\Scripts\python.exe training\evaluate.py 이름 모델.onnx --standard -o logs\eval_이름.json

   **정답을 눈으로 확인하기.** 자료의 '가릴 곳' 표시는 두 영상을 비교해 자동으로 만든 것이라 아무도 본 적이 없다.
   앱의 '학습 > 정답 확인 창 열기'(Ctrl+Shift+L, 학습 창의 '4 비교' 탭에도 단추가 있다)에서 장면마다 상자를 겹쳐 보고
   맞으면 Enter, 틀리면 고치고(끌어서 새 상자, 눌러서 선택, 끌어서 이동, 모서리로 크기, Delete로 지움) Enter, 판단하기
   어려운 장면은 X로 뺀다. 기록은 자료 폴더에 남는다: `review.json`(장면별 상태), `labels_auto/`(처음 고치기 전의 자동
   정답), `excluded/`(뺀 장면: 학습도 비교도 보지 않는다). `evaluate.py --reviewed`(학습 창에서는 '내가 확인한 장면만으로
   비교')는 확인한 검증용 장면만 쓴다. 보고서의 `truth`에 확인한 장면 수가 적힌다.

   중요한 순서대로 본다.
   - `missed_regions`: 탐지가 하나도 닿지 않은 정답 영역. 그대로 드러나는 곳이다.
   - `coverage_mean`, `regions_covered_under_90pct`: 앱이 상자를 넓힌 뒤(`--grow`, 기본 0.25) 정답 영역이 얼마나 덮이는가.
   - `miss_runs`, `longest_miss_run`: 영상 안에서 연속으로 놓친 프레임 묶음. 긴 묶음 하나는 모자이크가 한동안
     풀리는 것이고, 같은 수가 흩어져 있으면 깜빡임이다.
   - `extra_boxes`: 정답과 닿지 않는 탐지. 쓸데없이 가려지는 곳이다.
   - `ms_per_image`: 이 PC에서의 탐지 시간.

   `verdicts`가 `better`인 경우에만 새 모델을 쓴다: 놓친 영역이 기준 모델보다 많지 않고, 연속 누락이 더 길지 않고,
   덮는 비율이 떨어지지 않고, 쓸데없는 상자가 허용 범위(`--max-extra`, 이미지당 0.5개) 안일 때다. 놓친 것이 늘면
   다른 수치가 아무리 좋아도 `worse`다. mAP는 쓰지 않는다.

   보고서의 `validation`은 이 결과로 무엇을 말할 수 있는지 알려 준다. 학습에 쓰지 않은 영상이 3개 미만이면
   `says_something_about_other_footage`가 false이고, 그때의 수치는 "이 자료에서"의 성능일 뿐이다.

5. **앱에서 쓰기**: `model.onnx`와 `model.labels.json`을 같은 폴더(예: `models/`)에 같은 이름으로 두고
   (`내모델.onnx`, `내모델.labels.json`), 처리 설정 창의 "추가 탐지 모델"에서 고른다.

## 모델 관리 (새 모델을 바로 쓰지 않는다)

학습한 모델은 저장소(`models/registry`)에 등록하고, 단계를 거쳐야 앱에서 쓸 수 있다.

    후보(candidate) → 평가됨(evaluated) → 승인됨(approved) → 사용 중(active)        어느 단계에서든 탈락(rejected) 가능

    .venv\Scripts\python.exe tools\model_registry.py add C:\moz-data\training\runs\이름\train --id 모델이름
    .venv\Scripts\python.exe training\evaluate.py 이름 models\registry\모델이름\model.onnx --standard -o logs\eval_모델이름.json
    .venv\Scripts\python.exe tools\model_registry.py evaluated 모델이름 logs\eval_모델이름.json
    .venv\Scripts\python.exe tools\model_registry.py approve 모델이름 --note "확인한 내용"
    .venv\Scripts\python.exe tools\model_registry.py activate 모델이름

- 승인은 평가 결과가 `better`일 때만 된다. 그렇지 않은데 쓰려면 `--force --note "이유"`가 필요하고 기록에 남는다.
- 앱에서는 "추가 탐지 모델" 칸의 "사용 중인 학습 모델" 버튼(칸에 `active`가 들어간다)을 쓴다. 그러면 그 시점에 사용 중인
  모델을 따라가고, 처리할 때마다 파일이 등록했을 때와 같은지(SHA256) 확인한다.
- 되돌리기: `tools\model_registry.py rollback` 한 줄로 직전에 쓰던 모델로 돌아간다. `deactivate`는 학습 모델을 쓰지 않는 상태.
- 모델마다 `card.json`에 출처가 남는다: onnx의 SHA256, 학습 설정, 기반 가중치와 그 해시, Ultralytics·PyTorch 버전,
  학습에 쓴 영상과 검증용으로 뺀 영상의 지문.

## 알아 둘 것

- 클래스는 `censor` 하나다. 짝 비교는 "가려졌다"는 것만 알려 주고 그것이 얼굴인지 성기인지 체액인지는 알려 주지 않는다.
- 여기서 만든 모델에는 얼굴 클래스가 없다. 그래서 "탐지 모델 파일" 칸이 아니라 **"추가 탐지 모델" 칸**에 넣는 것이 보통이다
  (명령줄 `--extra-model`). 그러면 표준 NudeNet 모델(성기, 얼굴 옵션)과 이 모델이 프레임마다 함께 돌고 두 결과를 모두 가린다.
  "탐지 모델 파일" 칸에 넣으면 표준 모델을 대신하게 되고, 그때는 "얼굴" 옵션을 꺼야 한다.
- 검증용 프레임은 영상마다 시간 구간째로 떼어 낸다. 그래도 같은 영상에서 나온 것이므로, 수치는 "이 자료에서"의 성능이다.
  새 영상에서의 성능은 그 영상으로 직접 확인해야 한다.
- 영상 한두 개로 학습하면 그 영상에만 맞는 모델이 된다.
- 이 프로그램이 스스로 만든 모자이크 결과를 짝으로 넣어 학습하면 안 된다(자기 실수를 그대로 배운다). 사람이 직접
  가렸거나 검수해서 고친 결과만 쓴다.
