# lokr2lora

把 **LoKr**（`*.safetensors`，LyCORIS Kronecker 因子）展开、SVD 截断，转成 **普通 LoRA**（PEFT 格式 `lora_A.weight` / `lora_B.weight` / `alpha`），供 **Metheus Spark** 导入。

转完后按普通 LoRA 使用：不再有 LoKr 的独占选择和慢速问题。

> 在 **Metheus Spark** 的 LoRA 列表里，LoKr 旁边有一个「转换」键：点开能看到完整步骤、推荐权重、质量亏损和预估大小，再点「前往 GitHub」就会打开本仓库。

## 转换后怎么用

- **推荐权重：1.2–1.5（大于 1）**。转出来的普通 LoRA 比原 LoKr 弱，出图时把强度调高一点更接近原来的观感。
- **有损转换**：把 LoKr 权重截断成固定秩，rank 越低丢得越多。以 MOSS 的 132 层 LoKr 为例，r128 约保留 30% 能量，r256 约 45%，r512 约 64%；rank 越高越接近原 LoKr，细节和风格强度也更稳。
- **转换后大小**（F16，取决于文件的层数与形状；132 层 MOSS LoKr 参考值）：r128 ≈ 300 MB，r256 ≈ 600 MB，r512 ≈ 1.2 GB。

## 怎么让 GitHub 帮我转换

仓库已经配好 GitHub Actions，**不需要装 Python，也不需要自己的电脑跑**。

> 手动触发（Run workflow）需要仓库的写权限。其他人请先 **Fork** 本仓库，在自己账号的 fork 里操作：
>
> 1. 点右上角 **Fork**（Create a new fork）；
> 2. 打开自己 fork 的 **Actions** 标签页，若提示 workflows 未启用，点 **I understand my workflows, go ahead and enable them**；
> 3. 下面的步骤都在你自己的 fork 里做。
>
> 公开仓库的标准 runner 免费，Artifacts 存储也免费；就算私有仓库，GitHub Free 每月也有 2000 分钟额度，一次转换只占几分钟。

### 方式 A：Release 附件（推荐，适合大文件，单文件最大 2 GB）

1. 在仓库右侧 **Releases** → **Draft a new release**。
2. Tag 随便填（如 `v1`），把 LoKr `.safetensors` 文件拖到下方附件区，点 **Publish release**。
3. 点顶部 **Actions** → 左侧 **LoKr -> LoRA** → **Run workflow**：
   - `source` 选 `release`
   - `asset` 留空（自动取该 Release 里第一个 `.safetensors`），或填附件名
   - `release_tag` 留空（取最新 Release），或填 `v1`
   - `rank` 默认 `128`，常用 `256` / `512`（越大越接近原 LoKr，文件也越大）
   - `dtype` 默认 `f16`
   - 点绿色 **Run workflow**
4. 等 1–5 分钟，点进这次运行，在页面最下方 **Artifacts** 下载 `lora-r128-f16`（zip 内有转换好的 `.safetensors`）。

### 方式 B：直接传进仓库（适合 100 MB 以内的小文件）

1. 在仓库里进入 `input/` 目录 → **Add file** → **Upload files**，上传后提交（网页上传单文件上限约 25 MB）。
2. **Actions** → **LoKr -> LoRA** → **Run workflow**：
   - `source` 选 `repo`
   - `path` 填 `input/你的文件名.safetensors`
3. 从 **Artifacts** 下载结果。

### 方式 C：直链

`source` 选 `url`，`url` 填文件的 `http(s)` 直链（网盘直链、文件服务器等），仓库不存文件。

## 参数

| 参数 | 说明 |
| --- | --- |
| `source` | `release`（Release 附件）/ `repo`（仓库内文件）/ `url`（直链） |
| `rank` | 截断后的 LoRA 秩，默认 `128`；常用 `128` / `256` / `512`。越大越接近原 LoKr，文件也越大 |
| `dtype` | 输出类型：`f16`（默认，通用）/ `bf16` / `f32` |
| `exact` | 用精确 SVD（最准但慢）；不勾选则用随机化 SVD |
| `check_error` | 转换后重算实际重建误差（略慢），结果会出现在日志与 Summary |
| `alpha_scale` | 强制指定缩放，默认按文件里的 `alpha / dim` 规则；一般留空 |

转换日志里会逐层输出相对重建误差，运行页的 **Summary** 会显示最终摘要。

## 本地转换

不想走 GitHub 也可以在本机跑（只需 Python 3 + numpy）：

```bash
python lokr2lora.py input_lokr.safetensors output_lora.safetensors --rank 512 --check-error
python lokr2lora.py --help
```

## 说明

- 结果保存在该次运行的 **Artifacts** 中，保留 30 天，请及时下载。
- 使用他人的 fork 或本仓库转换时，请勿上传涉及隐私或无权分享的模型文件。
- 请勿把来源不明的大文件长期留在 Release 附件或仓库里，转换完即可删除。
