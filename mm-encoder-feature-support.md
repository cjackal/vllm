# vLLM 멀티모달 인코더 기능 지원 현황

- 기준: upstream/main `82ff36623d` (2026-12-20), 열린 PR은 2026-12-21 조회
- 방법: 레지스트리의 멀티모달 아키텍처별 클래스 플래그를 상속까지 따져 확인한 소스 분석. 실행 검증은 하지 않음

| 열 | 기능 | 켜는 방법 |
|---|---|---|
| Norm | device-side normalization | `mm_device_do_normalize`. 지원 모델은 기본으로 켜짐 (Rust frontend에서는 강제로 꺼짐) |
| CG | encoder CUDA graph | `--compilation-config '{"cudagraph_mm_encoder": true}'`. 기본값은 꺼짐. 칸에는 캡처되는 modality를 표기 |
| DP | encoder data parallelism | `--mm-encoder-tp-mode data`. 기본값은 `weights` |

**표기**: ➕ 지원 추가, 🔧 기존 지원의 수정·개선, ➖ 제거·되돌리기, ᵈ draft, ⚠️ 플래그는 켜져 있지만 의도대로 동작하지 않음, – 해당 없음(오디오 모델)

## 하나 이상 지원하는 모델

| 모델 | Norm | CG | DP |
|---|---|---|---|
| **Qwen** | | | |
| Qwen2-VL, Qwen2.5-VL | ✅ | 이미지·비디오 | ✅ |
| Qwen3-VL(-MoE) | ✅ | 이미지·비디오 🔧[#63954](https://github.com/vllm-project/vllm/pull/63954) | ✅ |
| Qwen3.5(-MoE, SlotDecision), Qwen4Exp/Qwen4Moe | ✅ | 이미지·비디오 | ✅ |
| Qwen2.5-Omni | ✅ | ❌ ➕[#63374](https://github.com/vllm-project/vllm/pull/63374) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| Qwen3-Omni, ClefOmni | ✅ | 오디오만 ➕[#74235](https://github.com/vllm-project/vllm/pull/74235) (비전) | ❌ |
| Qwen3-ASR (Realtime, ForcedAligner 포함) | – | 오디오 | ❌ |
| **Qwen 기반 파생** | | | |
| Cosmos3, EXAONE-4.5, Intern-S1-Pro, Intern-S2 Preview/Mobius | ✅ | 이미지·비디오 | ✅ |
| OpenCUA, Alpamayo2-Super | ✅ | 이미지 | ✅ |
| Cosmos3-Edge | ✅ | ❌ ➕[#72672](https://github.com/vllm-project/vllm/pull/72672), [#52229](https://github.com/vllm-project/vllm/pull/52229) | ✅ |
| Alpamayo2-Edge | ❌ | ❌ | ✅ |
| ColQwen3 계열, ColQwen3.5, Clef2, ClefFlash, D3, JinaVL, Kanana-V-Decide | ✅ | ✅ | ✅ |
| OmniEVIE | ✅ | ❌ (켜면 에러) | ✅ |
| **GLM** | | | |
| GLM-4.1V 계열 (Glm4v, Glm4vMoe) | ✅ | 이미지·비디오 | ✅ |
| GLM-OCR | ✅ | ⚠️ 🔧[#75041](https://github.com/vllm-project/vllm/pull/75041) | ✅ |
| GLM5Next | ❌ ➕[#67881](https://github.com/vllm-project/vllm/pull/67881)ᵈ | 이미지·비디오 🔧[#63643](https://github.com/vllm-project/vllm/pull/63643)ᵈ (문서) | ✅ |
| **InternVL 계열** | | | |
| InternVLChatModel | ✅ | 이미지·비디오 | ✅ |
| H2OVL, NVLM-D, Qianfan-OCR | ✅ | 이미지 | ✅ |
| Intern-S1, InternVL-HF | ✅ | 이미지·비디오 | ❌ |
| Eagle2.5-VL | ✅ | ❌ ➕[#72809](https://github.com/vllm-project/vllm/pull/72809) | ⚠️ |
| Skywork-R1V | ✅ | ❌ ➕[#67124](https://github.com/vllm-project/vllm/pull/67124) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| **Google** | | | |
| Gemma3, ShieldGemma2 | ✅ | 이미지 ➖[#47034](https://github.com/vllm-project/vllm/pull/47034)ᵈ | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| Gemma4 (SlotDecision 포함) | ✅ | 이미지·비디오 🔧[#69016](https://github.com/vllm-project/vllm/pull/69016), [#68984](https://github.com/vllm-project/vllm/pull/68984), [#65431](https://github.com/vllm-project/vllm/pull/65431) | ✅ |
| Gemma4-Unified | ✅ | ⚠️ 🔧[#65431](https://github.com/vllm-project/vllm/pull/65431) | ⚠️ |
| DiffusionGemma | ✅ | ❌ ➕[#71484](https://github.com/vllm-project/vllm/pull/71484)ᵈ | ❌ |
| EmbeddingGemma2, SigLIP | ✅ | ❌ | ❌ |
| **DeepSeek** | | | |
| DeepSeek-VL2, DeepSeek-OCR, DeepSeek-OCR-2, Unlimited-OCR | ✅ | 이미지 | ❌ |
| DeepSeek-V4 VL | ✅ | ❌ | ❌ |
| DeepSeek-V4.1 | ✅ | 이미지 | ✅ |
| **Moonshot** | | | |
| Kimi-VL | ❌ ➕[#73301](https://github.com/vllm-project/vllm/pull/73301) | 이미지 | ✅ |
| Kimi-K2.5/K2.6 | ✅ | 이미지 (비디오는 eager) | ✅ 🔧[#66849](https://github.com/vllm-project/vllm/pull/66849)ᵈ (비디오) |
| Kimi-K3/K3.1 | ✅ | 이미지 | ✅ |
| **Mistral** | | | |
| Mistral3 | ✅ | 이미지 | ✅ |
| Pixtral, Mistral5, LightOnOCR | ❌ | 이미지 | ✅ |
| Mistral Contrastive (Clipstral) | ❌ | 이미지 | ❌ |
| **MiniCPM** | | | |
| MiniCPM-V 2.0 | ❌ | ❌ | ❌ |
| MiniCPM-V 2.5 | ❌ | 이미지 | ✅ |
| MiniCPM-V 2.6/4.0, MiniCPM-O 2.6 | ❌ | 이미지·비디오 | ✅ |
| MiniCPM-V 4.5, MiniCPM-O 4.5 | ❌ | ❌ | ✅ |
| MiniCPM-V 4.6/4.7, MiniCPM-OCR | ✅ | ❌ ➕[#66405](https://github.com/vllm-project/vllm/pull/66405)ᵈ (4.6/4.7) | ⚠️ 🔧[#72582](https://github.com/vllm-project/vllm/pull/72582) |
| **LLaVA·Llama** | | | |
| Llama4 | ✅ | 이미지 | ✅ |
| LLaVA | ✅ | ❌ ➕[#76000](https://github.com/vllm-project/vllm/pull/76000), [#58122](https://github.com/vllm-project/vllm/pull/58122) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| LLaVA-NeXT | ✅ | ❌ ➕[#74543](https://github.com/vllm-project/vllm/pull/74543) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| LLaVA-NeXT-Video | ✅ | ❌ | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| LLaVA-OneVision | ✅ | 이미지·비디오 🔧[#75664](https://github.com/vllm-project/vllm/pull/75664) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| Bee, R-4B | ✅ | 이미지 🔧[#75664](https://github.com/vllm-project/vllm/pull/75664) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| LLaVA-OneVision-2 | ✅ | ❌ ➕[#72864](https://github.com/vllm-project/vllm/pull/72864) | ❌ |
| **NVIDIA** | | | |
| Llama-Nemotron-Nano-VL, Nemotron-VL embed/rerank | ✅ | 이미지 | ❌ |
| Nemotron-Nano-VL/Omni | ✅ | ❌ | ❌ |
| Nemotron-Parse | ✅ | ❌ ➕[#74975](https://github.com/vllm-project/vllm/pull/74975) | ❌ |
| **기타** | | | |
| Step3-VL, Step-VL, Step3.7, Step5 | ✅ | 이미지 ➖[#42974](https://github.com/vllm-project/vllm/pull/42974)ᵈ | ✅ |
| HY4-VL, HY4-Flash-VL | ✅ | 이미지·비디오 | ✅ |
| Cohere Compass, dots.ocr | ✅ | 이미지 | ✅ |
| LFM3-VL, LFM3-Omni | ✅ | 이미지·비디오 | ❌ |
| LFM2-VL, Phi-4-reasoning-vision | ✅ | 이미지 | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| ERNIE-4.5-VL | ✅ | 이미지 | ❌ |
| Idefics3, SmolVLM | ✅ ➖[#70115](https://github.com/vllm-project/vllm/pull/70115) | 이미지 ➖[#70115](https://github.com/vllm-project/vllm/pull/70115), ➕[#71036](https://github.com/vllm-project/vllm/pull/71036)ᵈ (복원) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| BLIP-2 | ✅ | ❌ ➕[#59193](https://github.com/vllm-project/vllm/pull/59193) | ❌ |
| Granite4-Vision | ✅ | ❌ ➕[#74973](https://github.com/vllm-project/vllm/pull/74973) | ❌ ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| CLIP, Moondream3 | ✅ | ❌ | ❌ |
| MiniMax-M3 | ❌ | 이미지 | ✅ 🔧[#65311](https://github.com/vllm-project/vllm/pull/65311)ᵈ |
| Inkling2 | ❌ | 이미지 | ❌ |
| Bailing-V3-VL | ❌ | ❌ ➕[#56820](https://github.com/vllm-project/vllm/pull/56820)ᵈ | ✅ |
| Muse Spark | ❌ | ❌ | ✅ |
| Isaac | ❌ | ❌ ➕[#74911](https://github.com/vllm-project/vllm/pull/74911) | ⚠️ |
| MiMo-V2 Omni, Dots3-Note | ❌ | ❌ | ⚠️ |

## 지금은 셋 다 미지원이지만 PR이 있는 모델

| 모델 | Norm | CG | DP |
|---|---|---|---|
| HyperCLOVA X V2 | ➕[#75973](https://github.com/vllm-project/vllm/pull/75973) | ➕[#75524](https://github.com/vllm-project/vllm/pull/75524) | ❌ |
| ColUltraVBERT | ➕[#75875](https://github.com/vllm-project/vllm/pull/75875) | ➕[#69925](https://github.com/vllm-project/vllm/pull/69925) | ❌ |
| ColModernVBERT | ➕[#75875](https://github.com/vllm-project/vllm/pull/75875) | ❌ | ❌ |
| Gemma3n | ➕[#73253](https://github.com/vllm-project/vllm/pull/73253)ᵈ | ➕[#72045](https://github.com/vllm-project/vllm/pull/72045) | ❌ |
| Ovis (1.6/2) | ➕[#73867](https://github.com/vllm-project/vllm/pull/73867) | ❌ | ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| Ovis2.5/2.6 | ➕[#73867](https://github.com/vllm-project/vllm/pull/73867) | ➕[#62777](https://github.com/vllm-project/vllm/pull/62777)ᵈ | ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| Kanana-V | ➕[#75838](https://github.com/vllm-project/vllm/pull/75838) | ❌ | ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| OpenVLA | ➕[#75899](https://github.com/vllm-project/vllm/pull/75899) | ❌ | ❌ |
| Molmo2 | ❌ | ➕[#72510](https://github.com/vllm-project/vllm/pull/72510) | ❌ |
| Molmo3 | ➕[#75927](https://github.com/vllm-project/vllm/pull/75927) | ❌ | ❌ |
| PaliGemma | ❌ | ➕[#72592](https://github.com/vllm-project/vllm/pull/72592) | ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| PaddleOCR-VL | ❌ | ➕[#74223](https://github.com/vllm-project/vllm/pull/74223), [#44394](https://github.com/vllm-project/vllm/pull/44394) | ❌ |
| Aria, Bagel, Cohere2-Vision, Muse Glimmer, Phi3V, Phi4MM | ❌ | ❌ | ➕[#53735](https://github.com/vllm-project/vllm/pull/53735) |
| Transformers 백엔드 | ❌ | ➕[#71036](https://github.com/vllm-project/vllm/pull/71036)ᵈ (고정 크기 타일 모델만) | ❌ |
| Qwen2-Audio | – | ➕[#74883](https://github.com/vllm-project/vllm/pull/74883) | ❌ |
| GLM-ASR | – | ➕[#72616](https://github.com/vllm-project/vllm/pull/72616), [#72599](https://github.com/vllm-project/vllm/pull/72599)ᵈ | ❌ |
| FireRedASR2 | – | ➕[#71025](https://github.com/vllm-project/vllm/pull/71025) | ❌ |
| Cohere Transcribe / 2.0 | – | ➕[#65928](https://github.com/vllm-project/vllm/pull/65928) / [#74344](https://github.com/vllm-project/vllm/pull/74344) | ❌ |
| Whisper | – | ➕[#62491](https://github.com/vllm-project/vllm/pull/62491)ᵈ (mel만) | ❌ |
| Voxtral Realtime | – | ➕[#66662](https://github.com/vllm-project/vllm/pull/66662) | ❌ |

## ⚠️ 항목

- **GLM-OCR의 CG**: GLM-4.1V에서 상속만 받았고, 비전 타워가 `embeddings`를 지워서 캡처 중 `AttributeError`가 난다.
- **Gemma4-Unified의 CG와 DP**: Gemma4에서 상속받았지만 인코더가 없는 모델이라 `vision_tower`가 `None`이다. CG를 켜면 캡처 중 실패할 것으로 보이고, DP는 효과가 없다.
- **Eagle2.5, Isaac, MiMo-V2 Omni, MiniCPM-V 4.6/4.7, MiniCPM-OCR의 DP**: 가중치만 rank마다 복제하고 입력은 나누지 않아, 모든 rank가 전체 배치를 계산한다.
- **Dots3-Note의 DP**: 타워가 원래 TP를 쓰지 않아 옵션을 켜도 달라지지 않는다.

## 모델 공통 PR

- **Norm**
  - [#70500](https://github.com/vllm-project/vllm/pull/70500): processor kwargs와의 불일치 수정
  - [#75564](https://github.com/vllm-project/vllm/pull/75564): uint8이 아닌 입력 거부
  - [#71202](https://github.com/vllm-project/vllm/pull/71202)ᵈ: Qwen 정규화 반올림 차이 수정
  - [#67881](https://github.com/vllm-project/vllm/pull/67881)ᵈ: Rust frontend 지원
- **CG**: [#49432](https://github.com/vllm-project/vllm/pull/49432)ᵈ 구현 단순화
- **DP**
  - [#53164](https://github.com/vllm-project/vllm/pull/53164): FlashInfer 빈 입력 크래시 수정
  - [#70284](https://github.com/vllm-project/vllm/pull/70284)ᵈ: 이미지가 1장이면 분산 생략

## PR 관련 주의점

- **#53735**: 모델에 DP 플래그만 추가하고 입력을 나누는 코드는 없다. 타워에 분할 구현이 없는 모델은 병합돼도 ✅가 아니라 ⚠️가 된다.
- **#70115**: Idefics3와 SmolVLM을 Transformers 백엔드로 옮기므로 병합되면 Norm과 CG를 잃는다. #71036이 CG를 복원하려 하지만 별도의 Transformers PR도 필요하다.
