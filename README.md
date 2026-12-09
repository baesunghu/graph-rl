# graph-rl

강화학습으로 그래프 이론 추측의 반례를 찾는 실험.
[omok-ai](https://github.com/baesunghu/omok-ai)의 Gumbel AlphaZero를 1인용 게임으로 옮기는 것이 목표.

## 1단계: CEM 기준선 (Wagner 2021 재현)

추측: 연결 그래프 G (정점 n개)에서 λ₁(G) + μ(G) ≥ √(n−1) + 1
(λ₁ = 인접행렬 최대 고유값, μ = 매칭 수). 점수 = √(n−1) + 1 − λ₁ − μ, 0보다 크면 반례.

```bash
pip install torch networkx numpy
python cem_wagner.py --n 19        # 찾으면 best_graph.json 저장 후 종료
python verify.py best_graph.json   # 탐색 코드와 독립적으로 재검증
```

원 논문과 다른 점: 옵티마이저 Adam (lr 1e-3; 원 논문은 SGD 1e-4).

`--entropy 0.02`처럼 엔트로피 보너스를 주면 정책이 한 그래프로 쏠리는 조기 수렴을 늦춘다.
(바닐라 CEM은 lr·시드와 상관없이 점수 −0.4803 트리에 수렴했다.)

## 2단계 (예정): 1인용 Gumbel AlphaZero
- 역전파/PUCT의 부호 반전 제거
- σ(q)용 q를 지금까지 본 점수의 min/max로 [0, 1] 정규화
- 승패 판정·VCF·proven 노드 제거, 종료 = 모든 간선 결정
- 증강: 회전 대신 정점 순열

## 결과: n=19 반례 (analysis/)

`analysis/caterpillars.py`로 n=19 caterpillar(척추 경로 + 잎) 131,328개를 전부 계산했다 (7초).
반례: **잎 8개짜리 별 두 개의 중심을 정점 하나로 이은 트리**.

- 특성다항식 x¹⁵(x² − 10)(x² − 8) → λ₁ = √10, μ = 2
- λ₁ + μ = √10 + 2 ≈ 5.1623 < √18 + 1 ≈ 5.2426
- 정확한 확인: √10 + 1 < √18 ⇔ 11 + 2√10 < 18 ⇔ √10 < 3.5 ✓
- `python verify.py analysis/counterexample_n19.json`

CEM(바닐라 3회, 엔트로피 0.1)은 모두 점수 −0.4803인 "별 3개를 이은 트리"(μ = 3)에 갇혔다.
반례로 가려면 세 번째 별을 통째로 없애 μ를 3→2로 줄여야 해서, 간선 하나씩 바꾸는 경로로는 점수가 내려갔다가 올라와야 한다.
