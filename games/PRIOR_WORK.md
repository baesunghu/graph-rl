# 선행 연구 조사: 11×11 자유룰 오목 (11,11,5) 흑 승 증명 (2026-12-11)

웹 검색(영어·중국어·일본어)으로 정리했다. 원문을 다 읽은 것은 아니며, 논문 제출 전에는 아래 "더 확인할 것"을 반드시 원문으로 확인해야 한다.

## 1. 결론
- **(11,11,5) 자유룰에서 흑 승을 증명해 발표한 결과는 찾지 못했다.** 새로운 결과일 가능성이 높다.
- 중국어 커뮤니티(知乎)에도 "11路 무금수는 AI(KataGo 등)로 보면 흑 승이 거의 확실하지만 엄밀한 증명은 없다, 10路가 무승부라는 것도 증명되지 않았다"는 의견이 있다. 우리 상황과 같다.
- k=5에서 **무승부와 흑 승의 경계(9~12路)는 학술적으로 비어 있는 구간**이다. 11×11이 증명되면 이 경계를 처음으로 좁히는 결과가 된다.

## 2. 알려진 결과 (k = 5, 자유룰 = 5목 이상 승)

| 판 | 결과 | 출처 | 비고 |
|---|---|---|---|
| m, n ≤ 8 | 무승부 | Hsu, Ko, Hsueh, Wu, "Solving 7,7,5-game and 8,8,5-game", ICGA Journal 40(3), 2018 / 확장판 Theoretical Computer Science, 2020 | 짝짓기 전략 + 잠재 가중치 + AND/OR 탐색. 8,8,5는 약 3일(확장판 17.4시간) |
| 9 ~ 12 | **미해결** (발표된 증명 없음) | — | 11×11이 여기에 들어간다 |
| 13×13 | 흑 승이라고 함 | ICGA Wiki "Gomoku Family" | **원 논문을 찾지 못함**. 확인 필요 |
| 15×15 자유룰 / 정확히 5목 | 흑 승 | Allis, van den Herik, Huntjens, "Go-Moku Solved by New Search Techniques" (AAAI Fall Symp. 1993; Computational Intelligence 12, 1996), Allis 박사논문 1994 | 위협 공간 탐색 + 증명 수 탐색, 프로그램 Victoria |
| 15×15 렌주(개시 규칙 없음) | 흑 승 (주장) | Wágner, Virág, "Solving Renju", ICGA Journal 24(1), 2001 | 독립 재검증 기록은 찾지 못함 |
| 2023 중국 "AI가 오목 선수필승 실현" 보도 | 증명 아님 | 신랑 스포츠 등 | 앱 시연이며 검증 가능한 증명 없음 |

## 3. 방법론 선행 연구 (논문에서 위치를 잡아야 할 것)
- **증명 수 탐색 / df-pn / 위협 공간 탐색**: Allis(1994), Nagai(2002, df-pn). 우리 솔버의 기본 틀.
- **mnk 전용 증명 기법**: Hsu 외(2018, 2020)의 짝짓기 전략·분기 축소. 우리 솔버의 pairing(Hales–Jewett)과 비교해야 한다.
- **신경망 안내 증명 탐색**
  - Gao, Müller, Hayward, "Focused Depth-first Proof Number Search using CNNs for Hex", IJCAI 2017
  - Wu 외, "AlphaZero-Based Proof Cost Network to Aid Game Solving", ICLR 2022 (15×15 오목 문제로 실험)
  - Wu 외, "Game Solving with Online Fine-Tuning", NeurIPS 2023 (7×7 Killall-Go). **탐색하면서 신경망을 계속 파인튜닝 → 황혼과 가장 가까운 선행 연구.** 계산 시간을 기준선의 23.5%로 줄였다고 보고.
  - "Relevance-Zone Reduction in Game Solving", arXiv 2025
- **최근 게임 해결과 공개 방식**: Takizawa, "Othello is Solved", arXiv 2023 (약한 해결, 데이터를 GitHub·Zenodo·figshare에 공개). Uiterwijk, "11×11 Domineering is Solved", arXiv 2016. "Quixo Is Solved", arXiv 2020.

## 4. 우리 작업이 내세울 수 있는 점 (후보)
1. **결과**: (11,11,5) 자유룰 흑 승의 첫 증명 (빈 판까지 완성될 경우). k=5의 미해결 구간 9~12를 좁힘.
2. **검증 가능성**: 기계가 확인할 수 있는 증명서 + **서로 다른 언어로 짠 독립 검증기 2개** + 건전성 논증 + 정답 대조·조작 퍼징·재생 규칙 전수 시험(`PROOF_AUDIT.md`). 오목 계열 해결 결과에서 이런 독립 검증 체계는 찾지 못했다(확인 필요).
3. **증명 DB**: 대칭 정규화와 SHA-256 식별자로 부분 증명을 재사용하고, 조립할 때 포함 참조를 펼쳐서 다시 검증. 실제 대국 수순을 따라 뒤에서부터 증명해 오는 사다리 방식.
4. **황혼**: 증명서에서 "가장 오래 버틴 수비"와 증명된 가치를 뽑아, 강한 대국 모델(정오)에 KL로 묶어 둔 채 계속 파인튜닝. Wu 외(2023)와의 차이를 분명히 써야 한다. 그쪽은 증명 비용 네트워크를 탐색 중에 조정하는 방식이고, 이쪽은 검증된 증명서를 학습 데이터로 쓰며 대국 실력 유지(정오와 대국 평가)를 함께 목표로 한다. 새로움은 결과(1, 2)보다 약하다.

## 5. 더 확인할 것
- [ ] 13×13 흑 승의 원 출처 (Allis 박사논문 안에 있는지 등)
- [ ] Allis 박사논문에서 15×15보다 작은 판을 다룬 부분
- [ ] Wu·Hsueh 그룹(NYCU)이 9,9,5 이상을 시도한 후속 연구가 있는지
- [ ] 다른 언어권(한국어·체코어·러시아어 오목 커뮤니티)의 11路 분석
- [ ] "정확히 5목" 규칙과 "5목 이상" 규칙의 결과를 구분해서 인용
- [ ] 투고처 규정 (ICGA Journal, CG/ACG, IEEE Transactions on Games)과 AI 도구 사용 표기

## 출처
- ICGA Wiki, Gomoku Family: https://wiki.icga.org/index.php/Gomoku_Family
- Wikipedia, m,n,k-game: https://en.wikipedia.org/wiki/M,n,k-game
- Hsu 외 2018 (ICGA J.): https://journals.sagepub.com/doi/10.3233/ICG-180061
- Hsu 외 2020 (TCS): https://www.sciencedirect.com/science/article/pii/S0304397520301146
- Allis 외, Go-Moku Solved by New Search Techniques: https://cdn.aaai.org/Symposia/Fall/1993/FS-93-02/FS93-02-001.pdf , https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1467-8640.1996.tb00250.x
- Go-Moku Solved 요약 (Eppstein): https://www.ics.uci.edu/~eppstein/cgt/gomoku.html
- Wágner, Virág 2001: https://unpaywall.org/10.3233%2FICG-2001-24104
- 知乎, 五子棋先手必胜所需最小棋盘: https://www.zhihu.com/question/52004780
- 2023 신랑 보도: https://sports.sina.com.cn/chess/xiangqi/2023-12-12/doc-imzxtxcs6279229.shtml
- Gao 외 IJCAI 2017: https://www.ijcai.org/proceedings/2017/0513.pdf
- Wu 외 ICLR 2022: https://mlanthology.org/iclr/2022/wu2022iclr-alphazerobased/
- Wu 외 NeurIPS 2023: https://arxiv.org/pdf/2311.07178
- Relevance-Zone Reduction 2025: https://arxiv.org/pdf/2510.00689
- Takizawa, Othello is Solved: https://arxiv.org/abs/2310.19387v1
- Uiterwijk, 11×11 Domineering: https://arxiv.org/pdf/1602.05404
- Quixo Is Solved: https://arxiv.org/pdf/2007.15895
