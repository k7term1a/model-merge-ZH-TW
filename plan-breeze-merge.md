# Plan: 使用 Breeze-7B 替換日語模型並選擇評估資料集

將日語基礎模型替換為 MediaTek-Research/Breeze-7B-Instruct-v1_0（Mistral-7B 架構，繁體中文優化），保持英語數學模型不變，並使用 MGSM 繁體中文版本進行評估。

## ⚠️ 架構相容性確認（已驗證）

你的 mentor 提供的配置經過驗證是**完全正確的**：

```yaml
models:
  - model: MediaTek-Research/Breeze-7B-Instruct-v1_0  # Mistral-7B 架構
  - model: WizardLM/WizardMath-7B-V1.1         # Mistral-7B 架構 ✅
  - model: GAIR/Abel-7B-002                    # Mistral-7B 架構 ✅
```

**好消息：**
- **Breeze-7B**：基於 **Mistral-7B** 架構
- **WizardMath-7B-V1.1**：基於 **Mistral-7B** 架構（官方說明："trained from Mistral-7B"）
- **Abel-7B-002**：基於 **Mistral-7B** 架構
- **這三個模型都是 Mistral-7B 家族，可以直接進行 PS 合併！✅**

**你的 Mentor 配置是完全正確的！** 所有模型都可以直接進行 PS 合併。

### 建議優化配置

根據 [evolve.md](mergekit/docs/evolve.md) 的說明，為了更好的演化優化效果，建議加入以下參數：

```yaml
models:
  - model: MediaTek-Research/Breeze-7B-Instruct-v1_0
    parameters:
      weight: 1.0
      density: 0.5  # DARE/TIES 需要的稀疏度參數
  - model: WizardLM/WizardMath-7B-V1.1
    parameters:
      weight: 0.5
      density: 0.6
  - model: GAIR/Abel-7B-002
    parameters:
      weight: 0.3
      density: 0.6
merge_method: dare_ties  # 推薦使用 dare_ties 而非 ties
base_model: MediaTek-Research/Breeze-7B-Instruct-v1_0
parameters:
  normalize: true
  int8_mask: true
dtype: bfloat16  # 建議用 bfloat16 而非 float16
tokenizer_source: base
```

## 推薦實施步驟（方案 A：PS 合併）

### Phase 1: 準備評估環境

1. **建立繁體中文提示模板**
   - 檔案：[evolutionary-model-merge/evomerge/models/prompt_templates.py](evolutionary-model-merge/evomerge/models/prompt_templates.py)
   - 新增 `TW_ALPACA_COT_TEMPLATE` 繁體中文模板
   - 註冊到 `TEMPLATES` 字典為 `"tw-alpaca-cot"`

2. **建立 MGSM 繁體中文評估類別**
   - 檔案：建立 `evolutionary-model-merge/evomerge/eval/tw_mgsm.py`
   - 基於 [ja_mgsm.py](evolutionary-model-merge/evomerge/eval/ja_mgsm.py) 修改
   - 資料集：`juletxara/mgsm`, `name="zh_tw"`（或 `"zh"` 簡體轉繁體）
   - 語言檢測：`__label__ja` → `__label__zh`
   - 類別名：`TwMGSM`

3. **更新評估模組**
   - 檔案：[evolutionary-model-merge/evomerge/eval/__init__.py](evolutionary-model-merge/evomerge/eval/__init__.py)
   - 匯入新的 `TwMGSM` 類別

4. **建立 Breeze-7B 配置檔**
   - 檔案：建立 `evolutionary-model-merge/configs/llm/breeze-7b-instruct-v1.yaml`
   - 內容：
     ```yaml
     model:
       target: evomerge.CausalLMWithvLLM
       params:
         model_path: MediaTek-Research/Breeze-7B-Instruct-v1_0
         model_kwargs:
           dtype: bfloat16
         template: tw-alpaca-cot
     eval:
       target: evomerge.eval.TwMGSM
     ```

### Phase 2: 建立 PS 合併配置

5. **建立 PS 合併配置檔（演化優化版）**
   - 檔案：建立 `/home/k7term1a/merge/breeze-math-evolve.yaml`
   - 使用 **Mistral-7B 系數學模型**：
     ```yaml
     genome:
       models:
         - MediaTek-Research/Breeze-7B-Instruct-v1_0
         - WizardLM/WizardMath-7B-V1.1
         - GAIR/Abel-7B-002
       merge_method: dare_ties
       base_model: MediaTek-Research/Breeze-7B-Instruct-v1_0
       layer_granularity: 8  # 每 8 層一組參數
       normalize: true
       allow_negative_weights: false
     tasks:
       - name: tw_mgsm  # 需要建立自定義任務
         weight: 1.0
         metric: "acc,none"
     limit: 250  # MGSM 測試集大小
     ```

6. **建立基本合併配置（測試用）**
   - 檔案：建立 `/home/k7term1a/merge/breeze-math-basic.yaml`
   ```yaml
   models:
     - model: MediaTek-Research/Breeze-7B-Instruct-v1_0
       parameters:
         weight: 1.0
         density: 0.5
     - model: WizardLM/WizardMath-7B-V1.1
       parameters:
         weight: 0.5
         density: 0.6
     - model: GAIR/Abel-7B-002
       parameters:
         weight: 0.3
         density: 0.6
   merge_method: dare_ties
   base_model: MediaTek-Research/Breeze-7B-Instruct-v1_0
   parameters:
     normalize: true
     int8_mask: true
   dtype: bfloat16
   tokenizer_source: base
   ```

7. **執行基本合併測試**
   ```bash
   cd /home/k7term1a/merge/mergekit
   mergekit-yaml /home/k7term1a/merge/breeze-math-basic.yaml \
     /home/k7term1a/merge/output-breeze-math \
     --allow-crimes --cuda
   ```

### Phase 3: 演化優化（進階）

8. **執行演化優化**
   ```bash
   cd /home/k7term1a/merge/mergekit
   mergekit-evolve /home/k7term1a/merge/breeze-math-evolve.yaml \
     --storage-path /home/k7term1a/merge/evo-results \
     --strategy pool \
     --vllm \
     --in-memory \
     --max-fevals 100
   ```

## 關於 DFS (Data Flow Space) 合併

### DFS 在論文中的定義

根據 [paper_abstract.txt](paper_abstract.txt)：

> **第二階段：資料流空間合併 (Data Flow Space, DFS) 優化**
> 
> 此階段目標是優化 Token 的推理路徑（Inference Path），即決定層級的排列順序與選擇。
> 
> - **搜尋空間定義：**
>   - **指示陣列 (Indicator Array, I)**：決定每一層是被「包含」還是「排除」，將搜尋空間簡化為 2^T
>   - **縮放矩陣 (Scaling Matrix, W)**：優化層與層之間的輸入縮放係數，以緩解不同模型層級間的分佈偏移（Distribution Shift）
> - **優化機制**：使用 EvoJAX 框架執行 CMA-ES 搜尋
> - **產出**：一個重新定義了層級序列（Layer stacking）的新架構模型
> - **DFS 合併靈活性**：資料流空間合併不受模型家族或架構限制

### DFS 實現現況

**`mergekit-evolve` 是 PS (Parameter Space) 合併工具！**

根據 [evolve.md](mergekit/docs/evolve.md) 明確說明：
> "inspired by SakanaAI's Evolutionary Optimization of Model Merging Recipes, in particular their **parameter-space approach**"

**PS vs DFS 實現狀況：**
- ✅ **PS 合併**：`mergekit-evolve` 完整實現，使用 CMA-ES 優化權重和密度參數
- ❌ **DFS 合併**：這個 repository 沒有實現
  - 沒有找到 EvoJAX 整合
  - 沒有指示陣列 (Indicator Array) 實現
  - 沒有縮放矩陣 (Scaling Matrix) 實現
  - 論文中的 DFS 是另外的實現

**`evolutionary-model-merge` repository 的角色：**
- 僅包含**評估代碼**（用於評估已合併的模型）
- 不包含演化優化的實現
- 使用 vLLM 和 lm-eval-harness 進行基準測試

### 進階選項：使用 EvoJAX 實現 DFS-like 優化

**你已經安裝了 EvoJAX！** 這意味著可以實現類似論文中 DFS 的演化優化。

**實現思路：Frankenmerge + EvoJAX**

1. **使用 `passthrough` + `slices`** 作為基礎架構（允許跨架構層級組合）
2. **使用 EvoJAX 的 CMA-ES** 優化 `layer_range` 參數
3. **搜尋空間**：每個模型的層級選擇（0-32 的區間）

**需要實現的組件：**

```python
# 1. 定義層級選擇的搜尋空間
# 參數：每個模型的 [start_layer, end_layer]
# 例如：Breeze[0,8], WizardMath[8,24], Abel[24,28], Breeze[28,32]

# 2. 適應度函數
def fitness_function(layer_config):
    # 生成 mergekit slices 配置
    # 執行 mergekit-yaml 合併
    # 評估 MGSM-TW 得分
    return accuracy_score

# 3. 使用 EvoJAX CMA-ES 優化
from evojax.algo import CMA_ES_JAX
# 搜尋最佳 layer_range 組合
```

**實現步驟：**

1. **建立 Frankenmerge 模板生成器**
   - 輸入：layer_range 參數陣列
   - 輸出：mergekit YAML 配置

2. **整合 EvoJAX 優化器**
   - 定義層級參數的搜尋空間（連續或離散）
   - 實現適應度評估（使用 TwMGSM）
   - 執行 CMA-ES 演化搜尋

3. **自動化合併和評估**
   - 每次迭代：生成配置 → 合併 → 評估 → 回傳分數
   - 追蹤最佳配置

**檔案位置：** `/home/k7term1a/merge/franken_dfs_optimizer.py`（待建立）

### 替代方案：Frankenmerge（手動層級堆疊）

雖然不是自動優化的 DFS，但 `mergekit` 支援 **Frankenmerge**（手動跨架構層級組合）：

**方法：使用 `passthrough` + `slices`**

```yaml
# 手動選擇不同模型的層級組合
# 不是自動優化的 DFS，需要手動調整 layer_range
slices:
  - sources:
    - model: MediaTek-Research/Breeze-7B-Instruct-v1_0
      layer_range: [0, 8]  # 前 8 層保持繁中能力
  - sources:
    - model: WizardLM/WizardMath-7B-V1.1
      layer_range: [8, 24]  # 中間用 WizardMath 數學層
  - sources:
    - model: GAIR/Abel-7B-002
      layer_range: [24, 28]  # 用 Abel 的後段數學層
  - sources:
    - model: MediaTek-Research/Breeze-7B-Instruct-v1_0
      layer_range: [28, 32]  # 最後層保持 Breeze
merge_method: passthrough
dtype: float16
```

**執行：**
```bash
mergekit-yaml franken-breeze-math.yaml ./franken-output
```

**限制：**
- ❌ 不是自動演化優化（需要手動嘗試不同層級組合）
- ❌ 沒有指示陣列或縮放矩陣優化
- ❌ 可能會有分佈偏移（distribution shift）問題
- ✅ 可以跨架構組合
- ✅ 快速實驗不同層級組合

### 如果需要真正的 DFS

需要額外實現或使用 EvoJAX：

1. **使用 EvoJAX 框架**（論文提到但未開源）：
   - 實現指示陣列搜尋空間
   - 實現縮放矩陣優化
   - 使用 CMA-ES 演化策略

2. **手動迭代 Frankenmerge**：
   - 使用 MGSM-TW 評估不同層級組合
   - 記錄最佳配置
   - 逐步調整 `layer_range`

3. **混合策略（論文推薦）**：
   - **第一步**：先做 PS 合併（Breeze-7B + WizardMath + Abel → 繁中數學模型）
   - **第二步**：用 PS 輸出 + 原始模型做 Frankenmerge 實驗

## 資料集選擇：MGSM vs GSM8K vs TMMLU+

### MGSM 繁體中文版（強烈推薦 ✅）

**資料集資訊：**
- HuggingFace: `juletxara/mgsm`
- 語言子集: `zh_tw`（繁體中文）或 `zh`（簡體中文，可轉換）
- 格式：數學應用題 → 數字答案
- 大小：250 題測試集
- 評估方式：正則提取最後一個數字，精確匹配

**優點：**
- ✅ **與現有代碼完全相容**（只需改 dataset name）
- ✅ 評估數學推理能力
- ✅ 繁體中文語言評估
- ✅ 與論文中 MGSM-JA 可直接比較

**實作：**
```python
# tw_mgsm.py
dataset = load_dataset("juletxara/mgsm", name="zh_tw", split="test")
# 或使用 name="zh" 後用 OpenCC 轉繁體
```

### GSM8K（不推薦 ❌）

**資料集資訊：**
- 8000+ 小學數學題
- **純英文**
- Grade school math 風格

**問題：**
- ❌ 英文資料集，無法評估繁體中文能力
- ❌ 論文提到這是 "naughty benchmark"（直接優化會有爭議）
- ❌ 不符合你的目標（繁中數學模型）

### TMMLU+（可選 ⚠️）

**資料集資訊：**
- Taiwan Massive Multitask Language Understanding
- 繁體中文多學科選擇題
- 包含數學、科學、社會等多個領域

**優點：**
- ✅ 繁體中文（台灣特有）
- ✅ 多領域評估

**缺點：**
- ❌ **多選題格式**（A/B/C/D），與 MGSM 數字提取完全不同
- ❌ 需要重寫評估類別
- ❌ 不只是數學，是綜合能力測試
- ⚠️ 如果只想評估數學推理，MGSM 更聚焦

**實作成本：**
```python
# 需要新建 TwTMMLU 類別，完全不同的評估邏輯
# 1. 解析選項 A/B/C/D
# 2. 提取模型輸出的選項
# 3. 匹配答案
```

### 建議策略

**階段 1：使用 MGSM-TW**
- 快速驗證 Breeze-7B + 數學模型的合併效果
- 與論文中 MGSM-JA 基準比較
- 最小代碼修改

**階段 2（可選）：新增 TMMLU+**
- 如果想評估更廣泛的繁體中文能力
- 建立新的評估類別
- 作為額外的綜合評估指標

**不建議：GSM8K**
- 與繁體中文目標不符

## Technical Details

### Model Architecture Compatibility Matrix

| Model | Base Architecture | Size | Compatible with Breeze-7B |
|-------|------------------|------|---------------------------|
| MediaTek-Research/Breeze-7B-Instruct-v1_0 | Mistral-7B | 7B | ✅ 基準模型 |
| WizardLM/WizardMath-7B-V1.1 | Mistral-7B | 7B | ✅ 完全相容 |
| GAIR/Abel-7B-002 | Mistral-7B | 7B | ✅ 完全相容 |
| upaya07/Arithmo2-Mistral-7B | Mistral-7B | 7B | ✅ 完全相容 |
| SakanaAI/EvoLLM-JP-v1-7B | Mistral-7B | 7B | ✅ 完全相容 |
| augmxnt/shisa-gamma-7b-v1 | Mistral-7B | 7B | ✅ 完全相容 |

**PS 合併規則：**
- ✅ Mistral + Mistral = 可以合併
- ✅ Llama + Llama = 可以合併
- ❌ Mistral + Llama = **不能** PS 合併（層數、維度不同）
- ⚠️ Frankenmerge (DFS-like) = 可以跨架構，但需要手動設計

### 你的 Mentor 配置修正版

**你的 Mentor 配置（架構完全正確）：**
```yaml
models:
  - model: MediaTek-Research/Breeze-7B-Instruct-v1_0  # Mistral-7B ✅
    parameters:
      weight: 1.0
  - model: WizardLM/WizardMath-7B-V1.1         # Mistral-7B ✅ 相容！
    parameters:
      weight: 0.5
  - model: GAIR/Abel-7B-002                    # Mistral-7B ✅ 相容！
    parameters:
      weight: 0.3
merge_method: ties
base_model: MediaTek-Research/Breeze-7B-Instruct-v1_0
```

**建議配置（加入 density 參數用於演化優化）：**
```yaml
models:
  - model: MediaTek-Research/Breeze-7B-Instruct-v1_0  # Mistral-7B ✅
    parameters:
      weight: 1.0
      density: 0.5  # 初始值，CMA-ES 會優化此參數
  - model: WizardLM/WizardMath-7B-V1.1         # Mistral-7B ✅
    parameters:
      weight: 0.5
      density: 0.6
  - model: GAIR/Abel-7B-002                    # Mistral-7B ✅
    parameters:
      weight: 0.3
      density: 0.6
merge_method: dare_ties  # 推薦用 dare_ties 而非 ties
base_model: MediaTek-Research/Breeze-7B-Instruct-v1_0
parameters:
  normalize: true
  int8_mask: true
dtype: bfloat16  # 推薦用 bfloat16
tokenizer_source: base
```

**替代配置（使用不同的 Mistral 數學模型組合）：**
```yaml
models:
  - model: MediaTek-Research/Breeze-7B-Instruct-v1_0  # Mistral-7B ✅
    parameters:
      weight: 1.0
      density: 0.5
  - model: upaya07/Arithmo2-Mistral-7B          # Mistral-7B ✅
    parameters:
      weight: 0.5
      density: 0.6
  - model: SakanaAI/EvoLLM-JP-A-v1-7B          # Mistral-7B (日語+數學) ✅
    parameters:
      weight: 0.3
      density: 0.5
merge_method: dare_ties
base_model: MediaTek-Research/Breeze-7B-Instruct-v1_0
parameters:
  normalize: true
  int8_mask: true
dtype: bfloat16
```

**Frankenmerge 配置（手動層級堆疊實驗）：**
```yaml
# 手動選擇不同模型的層級組合
# 不是自動優化的 DFS，需要手動調整 layer_range
slices:
  - sources:
    - model: MediaTek-Research/Breeze-7B-Instruct-v1_0
      layer_range: [0, 8]  # 前 8 層保持繁中能力
  - sources:
    - model: WizardLM/WizardMath-7B-V1.1
      layer_range: [8, 24]  # 中間用 WizardMath 數學層
  - sources:
    - model: GAIR/Abel-7B-002
      layer_range: [24, 28]  # 用 Abel 的後段數學層
  - sources:
    - model: MediaTek-Research/Breeze-7B-Instruct-v1_0
      layer_range: [28, 32]  # 最後層保持 Breeze
merge_method: passthrough
dtype: float16
```

### Dataset Format Requirements

MGSM dataset structure:
```python
{
    "question": str,      # Math problem text
    "answer_number": float  # Numerical answer
}
```

Evaluation process:
1. Extract questions and answers from dataset
2. Model generates text responses
3. Regex extracts final number from response
4. Compare extracted number with ground truth
5. Optional: Language detection to verify response language

### Files to Create/Modify

1. **New file**: `evolutionary-model-merge/configs/llm/breeze-7b-instruct-v1.yaml`
   - Configure Breeze-7B model
   - Set prompt template
   - Set evaluation class

2. **New file**: `evolutionary-model-merge/evomerge/eval/tw_mgsm.py`
   - Based on `ja_mgsm.py`
   - Dataset: `juletxara/mgsm`, name: `zh_tw`
   - Language detection: `__label__zh`

3. **Modify**: `evolutionary-model-merge/evomerge/eval/__init__.py`
   - Import new `TwMGSM` class

4. **New file**: `evolutionary-model-merge/evomerge/models/prompt_templates.py` (add template)
   - Create `TW_ALPACA_COT_TEMPLATE`
   - Register in `TEMPLATES` dict

5. **New file**: `/home/k7term1a/merge/breeze-math-basic.yaml` (merge configuration)
   - Define models to merge
   - Set merge method and parameters

6. **New file**: `/home/k7term1a/merge/breeze-math-evolve.yaml` (evolution configuration)
   - Define genome for CMA-ES optimization
   - Configure evaluation tasks

### Example Traditional Chinese Prompt Template

```python
TW_ALPACA_COT_TEMPLATE = """以下是一個任務說明。請用繁體中文一步一步思考並完整回答這個問題。

### 指示：
{input}

### 回答："""
```

## 最終建議（已修正）

### ✅ 你的 Mentor 配置是正確的！

**好消息：** WizardMath-7B-V1.1 和 Abel-7B-002 都是 **Mistral-7B 架構**，可以直接與 Breeze-7B 進行 PS 合併！

### 下一步行動

**路徑 A：標準 PS 合併（推薦先做）**

**優先順序 1：建立評估環境**
- 實現 `TwMGSM` 類別
- 準備 MGSM-TW 資料集
- 測試基礎評估

**優先順序 2：執行 PS 演化合併**
- 使用 `mergekit-evolve` 和你 mentor 的配置
- 監控優化過程
- 獲得最佳參數組合

**路徑 B：DFS-like 實驗（進階）**

**優先順序 1：實現 EvoJAX + Frankenmerge 優化器**
- 建立層級選擇搜尋空間
- 整合 EvoJAX CMA-ES
- 自動化評估流程

**優先順序 2：執行層級優化**
- 搜尋最佳 layer_range 組合
- 比較與 PS 合併的效果

**建議：** 先完成路徑 A（PS 合併），再嘗試路徑 B（DFS 實驗）

### 立即可行的路徑（PS 合併 + 演化優化）

**使用 `mergekit-evolve` 進行 PS 演化優化**

1. ✅ 所有模型都是 Mistral-7B 架構，完全相容
2. ✅ 使用 MGSM-TW 評估繁體中文數學能力
3. ✅ 使用 CMA-ES 自動優化權重和密度參數
4. ✅ 符合論文的 PS (Parameter Space) 方法論

**實施步驟：**

1. **建立繁體中文評估環境**（1 天）
   - 建立 `TwMGSM` 評估類別
   - 建立繁體中文提示模板
   
2. **建立演化合併配置**（1 天）
   - 使用你 mentor 的模型組合
   - 配置 CMA-ES 優化參數
   - 設定 MGSM-TW 作為評估任務

3. **執行演化優化**（視 GPU 資源而定）
   - 使用 `mergekit-evolve` 自動尋找最佳參數
   - 監控收斂情況

### 關於 DFS

**重要澄清：**
- ❌ **這個 repository 沒有實現 DFS**
- ✅ **`mergekit-evolve` 是 PS (Parameter Space) 工具**
- ✅ **你不需要 DFS，因為所有模型架構相同**
- ⚠️ **Frankenmerge 可以手動實驗層級組合**（但不是自動優化的 DFS）
- 🔬 **如果需要自動優化層級選擇，需要整合 EvoJAX + Frankenmerge**

**論文中的 DFS：**
- 使用 EvoJAX 框架實現（未包含在這個 repo）
- 優化層級選擇和順序
- 主要用於**跨架構**合併
- 你的案例不需要，因為架構已經相同

### 需要與 Mentor 討論的點

1. ✅ **確認架構相容性**：所有模型都是 Mistral-7B，配置正確
2. ❓ **評估資料集**：確認使用 MGSM-TW 還是其他繁體中文數學資料集
3. ❓ **演化優化參數**：`layer_granularity`（建議 8）、`max-fevals`（建議 100-200）
4. ❓ **DFS 期望**：如果 mentor 提到 DFS，澄清是指 Frankenmerge 實驗還是自動優化

## 檔案位置摘要

- **計劃文件**：`/home/k7term1a/merge/plan-breeze-merge.md`（本文件）
- **基本合併配置**：`/home/k7term1a/merge/breeze-math-basic.yaml`（待建立）
- **演化優化配置**：`/home/k7term1a/merge/breeze-math-evolve.yaml`（待建立）
- **Frankenmerge 配置**：`/home/k7term1a/merge/franken-breeze-math.yaml`（待建立）
- **DFS 優化器**：`/home/k7term1a/merge/franken_dfs_optimizer.py`（待建立，進階選項）
- **Breeze 評估配置**：`evolutionary-model-merge/configs/llm/breeze-7b-instruct-v1.yaml`（待建立）
- **TwMGSM 評估類別**：`evolutionary-model-merge/evomerge/eval/tw_mgsm.py`（待建立）
- **繁中提示模板**：`evolutionary-model-merge/evomerge/models/prompt_templates.py`（需修改）
