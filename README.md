<table>
  <tr>
    <td align="center" width="50%"><img src="practice/assets/ailab_logo.png" alt="AI:LAB Automotive Intelligence" height="90"></td>
    <td align="center" width="50%"><img src="practice/assets/ngv_logo.png" alt="Hyundai NGV" height="140"></td>
  </tr>
</table>

# NGV E2E Refinement Practice

학습 기반(ML) 자율주행 planner 가 만든 궤적을 **평가하고, 다듬어 보는** 실습 저장소입니다.

ML planner 는 사람이 운전한 주행 로그를 흉내 내도록 학습됩니다. 그래서 계획한 궤적을 로그와
비교하는 방식(**Open-loop** 평가)으로는 점수가 잘 나오더라도, 그 궤적대로 실제로 달려 보면
(**Closed-loop** 평가) 다른 차와 부딪히거나 차선을 벗어나는 일이 생깁니다. 이 실습에서는 nuPlan
시뮬레이터 위에서 이 차이를 직접 확인하고, ML 궤적을 필터와 MPC 로 후처리하면 문제가 얼마나
줄어드는지 비교해 봅니다.

실습에 쓰는 모델은 **PLUTO** 와 **Diffusion Planner** 두 가지입니다. 설정에서 `model_adapter` 만
바꾸면 모델을 교체할 수 있습니다.

## 무엇을 배우나요

1. ML planner 를 검증하는 nuPlan 프레임워크를 이해하고, Open-loop 와 Closed-loop 평가를 직접 해
   봅니다. — 실습 1·2
2. Closed-loop 주행에서 ML 궤적에 후처리가 왜 필요한지 확인하고, 필터와 MPC 로 직접 구현해
   봅니다. — 실습 3

## 실습 흐름

실습은 0 번부터 순서대로 진행합니다. 자세한 설명과 실행 방법은 모두 노트북 안에 있으니, 이
문서는 전체 흐름을 잡는 지도로 쓰면 됩니다.

| 실습 | 노트북 | 무엇을 하나요 |
|---|---|---|
| 0 | [환경 구성](practice/practice0_environment_setting.ipynb) | conda 환경 · 패키지 · acados · MPC 솔버를 설치하고, 데이터 배치와 짧은 시험 주행 2 회로 환경을 확인합니다 |
| 1 | [nuPlan 프레임워크](practice/practice1_nuplan_framework.ipynb) | 시나리오가 어디서 오고, 자차가 어떻게 움직이며, 무엇을 바꿔 끼울 수 있는지 살펴봅니다 |
| 2 | [ML planner 평가](practice/practice2_ml_planner_evaluation.ipynb) | PLUTO 와 Diffusion Planner 를 붙여 Open-loop · Closed-loop 로 평가하고, 영상과 지표로 결과를 읽습니다 |
| 3 | [ML 궤적 후처리](practice/practice3_ml_planner_refinement.ipynb) | 평활화 필터와 MPC 로 ML 궤적을 다듬습니다. MPC 코드는 빈칸을 직접 채워 완성하고, 후처리 전후를 비교합니다 |

실습마다 필요한 환경이 조금씩 다릅니다. 실습 1 은 규칙 기반 planner 만 쓰므로 GPU 와 acados
없이도 돌아갑니다. 실습 2 부터는 모델 추론에 GPU 를 쓰고, acados 는 MPC 가 처음 등장하는 실습 3
에서야 필요합니다.

## 시작하기 전에

실습 환경(conda 환경 `e2e_refinement`, 파이썬 패키지, acados)은 **실습 0 노트북이 직접
만듭니다.** 여기서는 그 노트북을 열 수 있을 만큼만 준비하면 됩니다.

### 1. 기본 패키지

git 과 curl 이 없다면 먼저 설치합니다.

```bash
sudo apt update
sudo apt install git curl
```

### 2. miniconda — 이미 `conda` 가 있다면 건너뛰세요

실습 환경을 담을 conda 를 설치합니다. 마지막 줄이 셸을 다시 열어 주므로, 이후부터 `conda` 명령을
쓸 수 있습니다.

```bash
curl -fsSL -o /tmp/miniconda.sh \
    https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3" && rm -f /tmp/miniconda.sh
"$HOME/miniconda3/bin/conda" init bash && exec bash
```

### 3. 가상환경과 한글 폰트

실습용 가상환경을 만들고 Jupyter 커널로 등록합니다. 그래프 라벨이 한글이라, 한글 폰트가 없으면
글자가 빈 네모(□)로 나오니 폰트도 함께 설치합니다.

```bash
sudo apt install fonts-nanum
conda create -n e2e_refinement python=3.9.25 pip==24.0
conda activate e2e_refinement
conda install jupyterlab ipykernel
python -m ipykernel install --user --name e2e_refinement --display-name "E2E Refinement"
```

노트북을 연 뒤 **Kernel > Change Kernel > E2E Refinement** 를 선택하면 이 환경에서 실행됩니다.

### 4. 주행 로그와 모델 가중치 받기

시뮬레이션에 쓰는 주행 로그, 지도, 모델 체크포인트는 용량이 커서 저장소에 넣지 않았습니다.
아래 Google Drive 에서 `data.zip` 을 받아 저장소 루트에 압축을 풉니다.

- 링크: [Google Drive](https://drive.google.com/drive/folders/1hs00MrH0mUzjIZvrRQfZwG0VNuaWofE9?usp=sharing)
- 압축을 풀면 `data/db`, `data/maps`, `data/model`, `data/exp` 네 폴더가 생깁니다.
- 저장소에 `data/` 폴더가 이미 있다면 지우고, 받은 `data/` 폴더로 바꿉니다.
- 제자리에 잘 놓였는지는 실습 0 의 "7. 데이터 배치 확인" 단계에서 확인합니다.

여기까지 마쳤다면 [실습 0](practice/practice0_environment_setting.ipynb) 노트북을 열고 시작하세요.

## 저장소 구성

처음에는 `practice/` 의 노트북만 따라가면 됩니다. 나머지 폴더는 노트북에서 필요할 때마다
안내합니다.

```
practice/               실습 노트북과 노트북용 helper
config/                 Hydra 설정 — planner, model_adapter(pluto / diffusion), 시나리오 필터
src/                    실습용 planner 와 평가 코드
  planners/refinement_planner.py    실습 2·3 의 planner (ML 추론 → 후처리 → 채점)
  planners/evaluator/               nuPlan 공식 지표 채점기
  planners/utils/mpc_interface.py   MPC 솔버를 부르는 부분
  feature_builders/                 모델 입력 생성과 화면 렌더링
Trajectory_refinement/  MPC 솔버 (acados 도 실습 0 에서 이 아래에 설치됩니다)
diffusion_planner/      Diffusion Planner 모델
nuplan/                 nuPlan devkit (저장소에 함께 들어 있습니다)
script/                 환경 구성 · 빌드 · 실행 스크립트
data/                   주행 로그 · 지도 · 모델 · 실행 결과 (Google Drive 에서 받습니다)
```
