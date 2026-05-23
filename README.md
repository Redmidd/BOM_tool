# 配件识别工具

这个工具做五件事：

1. 上传或拖入一张配件照片，使用 Ultralytics YOLO 模型识别配件编码，并显示编码、价格、上层编码和上层名称。
2. 输入一个上层编码，显示所有下层配件编码、价格和照片。
3. 在页面里新增、更新、批量编辑库存配件，并上传配件照片。
4. 按配件编码批量采集训练照片，直接生成 YOLO 分类数据集目录。
5. 检查库存表、照片路径、模型文件和识别依赖是否完整。

## 文件说明

- `app.py`：Streamlit 页面和识别逻辑。
- `inventory.csv`：库存业务表。模型识别出的类别名会用这里的 `code` 匹配价格和上层关系。
- `datasets/parts.yaml`：YOLO 训练数据配置示例。
- `train_parts.py`：训练脚本。
- `tools/check_setup.py`：检查依赖、模型、库存表和照片路径。
- `tools/build_cls_dataset.py`：从库存表里的照片生成分类训练集。
- `tools/check_detect_dataset.py`：检查检测模型训练数据和标注格式。
- `models/best.pt`：默认模型路径，需要你训练后放进来。

## 库存表格式

`inventory.csv` 必须包含这些列：

```csv
code,name,price,parent_code,parent_name,image_path
PART-001,示例螺丝,0.25,ASM-1001,示例总成,data/images/PART-001.jpg
```

其中 `image_path` 可以是相对路径，也可以是绝对路径。

## 安装

建议使用 Python 3.11 或 3.12。Ultralytics 依赖 PyTorch，Python 3.13 环境可能需要额外处理。

Windows 上可以直接双击：

```text
install.bat
```

它会自动创建 `.venv`、安装依赖库。安装完成后双击 `start_app.bat` 就能启动。

手动安装命令如下：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 运行

Windows 上直接双击：

```text
start_app.bat
```

或者手动运行：

```powershell
streamlit run app.py
```

## 小团队局域网使用

在一台固定电脑上运行：

```powershell
.\run_lan.ps1
```

脚本会自动识别这台电脑的局域网 IPv4 地址，并打印可访问链接，例如：

```text
Local:   http://localhost:8502
LAN URLs:
  http://192.168.2.8:8502
```

同一个局域网的人打开 `LAN URLs` 下面的地址即可访问。页面左侧也会显示当前识别到的局域网访问地址。

如果别人打不开，通常是 Windows 防火墙没有放行 8502 端口。可以在管理员 PowerShell 里执行：

```powershell
New-NetFirewallRule -DisplayName "Parts Tool 8502" -Direction Inbound -Protocol TCP -LocalPort 8502 -Action Allow
```

如果要加访问密码，打开 `run_lan.ps1`，把这一行取消注释并改成自己的密码：

```powershell
$env:PARTS_APP_PASSWORD = "123456"
```

小团队使用时建议只让一两个人维护 `库存维护` 和 `训练照片`，其他人主要使用 `照片识别` 和 `上层查询`。

打开页面后有五个页签：

- `照片识别`：上传一张照片，识别后显示配件资料。
- `上层查询`：输入或选择上层编码，显示所有下层配件和照片。
- `库存维护`：新增/更新单个配件，上传照片，或批量编辑库存表。
- `库存维护`：也可以删除配件，并选择是否一起删除展示照片和训练照片。
- `训练照片`：按配件编码上传多张训练照片，保存到 `datasets/parts_cls/train/<配件编码>/`。
- `训练照片`：可直接点击 `开始训练分类模型`，训练完成后点击 `使用最新 best.pt 作为识别模型`。
- `系统检查`：查看模型、照片、价格、训练集和库存表是否完整。

运行前也可以先做一次检查：

```powershell
python tools/check_setup.py
```

如果模型不在 `models/best.pt`，可以这样指定：

```powershell
$env:PARTS_MODEL="D:\models\parts-best.pt"
streamlit run app.py
```

## 训练模型

如果一张照片里通常只有一个配件，优先用分类模型，准备方式最简单：

```text
datasets/parts_cls/
  train/PART-001/*.jpg
  train/PART-002/*.jpg
  val/PART-001/*.jpg
  val/PART-002/*.jpg
```

推荐直接在页面的 `训练照片` 里给每个配件上传多张照片。一般每个配件至少准备 10 张以上，角度、距离、光线尽量不同。

如果你已经在 `库存维护` 里给每个配件上传了展示照片，也可以先自动生成一份分类训练集：

```powershell
python tools/build_cls_dataset.py --val-ratio 0.2
```

训练分类模型：

```powershell
python train_parts.py --data datasets/parts_cls --model yolo11n-cls.pt --task classify --epochs 50
```

也可以直接在页面里训练：

1. 打开 `训练照片`。
2. 给每个配件编码上传训练照片。
3. 设置 `训练轮数` 和 `图片尺寸`。
4. 点击 `开始训练分类模型`。
5. 等日志里出现训练完成后，点击 `使用最新 best.pt 作为识别模型`。
6. 回到 `照片识别` 上传照片测试。

如果一张照片里会同时出现多个配件，需要用检测模型。检测模型能在同一张图里框出多个配件，并分别返回编码。

检测模型需要先给图片做框选标注。可以用 LabelImg、CVAT、Roboflow 等工具导出 YOLO 格式。每张图片对应一个同名 `.txt` 标注文件，每一行格式如下：

```text
类别编号 中心点x 中心点y 宽 高
```

坐标都必须是 0 到 1 之间的比例值，例如：

```text
0 0.512 0.438 0.220 0.180
2 0.225 0.650 0.120 0.090
```

按 YOLO 检测数据集格式准备图片和标注：

```text
datasets/parts/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```

标注文件里的类别编号要对应 `datasets/parts.yaml` 的 `names`，并且 `names` 的值要等于 `inventory.csv` 的配件编码。

训练前检查检测数据集：

```powershell
python tools/check_detect_dataset.py
```

训练：

```powershell
python train_parts.py --data datasets/parts.yaml --model yolo11n.pt --task detect --epochs 100
```

训练完成后，把最佳权重复制到：

```text
models/best.pt
```

然后重新运行 `streamlit run app.py`。

实际选择建议：

- 一张照片通常只有一个配件：用分类模型，采集和训练都更简单。
- 一张照片经常有多个配件：用检测模型，但必须做框选标注。
- 如果只是查上层编码下有哪些下层配件，不需要训练检测模型，直接维护 `inventory.csv` 即可。
