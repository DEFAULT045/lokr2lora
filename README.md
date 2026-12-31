# lokr2lora

把 **LoKr**（`*.safetensors`，LyCORIS Kronecker 因子）展开、SVD 截断，转成 **普通 LoRA**（PEFT 格式 `lora_A.weight` / `lora_B.weight` / `alpha`），供 **Metheus Spark** 导入。

转完后在 Spark 里按普通 LoRA 使用：不再触发 LoKr 独占选择，也不会再有 LoKr 的慢速问题。

## 怎么让 GitHub 帮我转换

仓库已经配好 GitHub Actions，**不需要装 Python，也不需要自己的电脑跑**。三种给文件的方式：

### 方式 A：Release 附件（推荐，适合大文件，单文件最大 2 GB）

1. 打开仓库右侧 **Releases** → **Draft a new release**。
2. Tag 随便填（如 `v1`），把 LoKr `.safetensors` 文件拖到下方附件区，点 **Publish release**。
3. 点顶部 **Actions** → 左侧 **LoKr -> LoRA** → **Run workflow**：
   - `source` 选 `release`
   - `asset` 留空（自动取该 Release 里第一个 `.safetensors`），或填附件名
   - `release_tag` 留空（取最新 Release），或填 `v1`
   - `rank` 默认 `128`，`dtype` 默认 `f16`
   - 点绿色 **Run workflow**
4. 等 1–5 分钟，点进这次运行，在页面最下方 **Artifacts** 下载 `lora-r128-f16`（zip 内有转换好的 `.safetensors`）。

### 方式 B：直接传进仓库（适合 100 MB 以内的小文件）

1. 在仓库里进入 `input/` 目录 → **Add file** → **Upload files**，上传后提交（网页上传单文件上限约 25 MB）。
2. **Actions** → **LoKr -> LoRA** → **Run workflow**：
   - `source` 选 `repo`
   - `path` 填 `input/你的文件名.safetensors`
3. 从 **Artifacts** 下载结果。

### 方式 C：直链下载

`source` 选 `url`，`url` 填文件的 `http(s)` 直链（网盘直链、文件服务器等），仓库不存文件。

## 参数

| 参数 | 说明 |
| --- | --- |
| `source` | `release`（Release 附件）/ `repo`（仓库内文件）/ `url`（直链） |
| `rank` | 截断后的 LoRA 秩，默认 `128`；常用 64 / 96 / 128 / 192。越大越接近原 LoKr，文件也越大 |
| `dtype` | 输出类型：`f16`（默认，通用）/ `bf16` / `f32` |
| `exact` | 用精确 SVD（最准但慢）；不勾选则用随机化 SVD |
| `check_error` | 转换后重算实际重建误差（略慢），结果会出现在日志与 Summary |
| `alpha_scale` | 强制指定缩放，默认按文件里的 `alpha / dim` 规则；一般留空 |

转换日志里会逐层输出相对重建误差，运行页的 **Summary** 会显示最终摘要。

## 说明

- 结果保存在该次运行的 **Artifacts** 中，保留 30 天，请及时下载。
- 本仓库是 **Private**，只有你自己能看到。Actions 在 GitHub 的服务器上运行；免费账号私有仓库每月有 2000 分钟额度，一次转换通常只占几分钟。
- 如果想让别人也能用：仓库 **Settings → General → Danger Zone → Change repository visibility** 改为 Public 即可（公开后任何人可见你的 Release 附件与运行记录，请勿上传私密模型）。
- 脚本本体见 [lokr2lora.py](lokr2lora.py)，也可在本地电脑运行（只需 Python 3 + numpy）。
