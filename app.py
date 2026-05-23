from __future__ import annotations

import importlib.util
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
INVENTORY_PATH = APP_DIR / "inventory.csv"
DEFAULT_MODEL_PATH = APP_DIR / "models" / "best.pt"
IMAGE_DIR = APP_DIR / "data" / "images"
CLS_DATASET_DIR = APP_DIR / "datasets" / "parts_cls"
LOG_DIR = APP_DIR / "logs"


REQUIRED_COLUMNS = ["code", "name", "price", "parent_code", "parent_name", "image_path"]
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]


@st.cache_data
def load_inventory(path: Path) -> pd.DataFrame:
    if not path.exists():
        return normalize_inventory(pd.DataFrame(columns=REQUIRED_COLUMNS))

    df = pd.read_csv(path, dtype=str).fillna("")
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"inventory.csv 缺少字段: {missing_text}")

    return normalize_inventory(df)


def normalize_inventory(df: pd.DataFrame) -> pd.DataFrame:
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            df[column] = ""
    df = df[REQUIRED_COLUMNS].fillna("").astype(str).copy()
    for column in REQUIRED_COLUMNS:
        df[column] = df[column].str.strip()
    df["code_norm"] = df["code"].str.strip().str.lower()
    df["parent_norm"] = df["parent_code"].str.strip().str.lower()
    return df


def inventory_for_save(df: pd.DataFrame) -> pd.DataFrame:
    return normalize_inventory(df)[REQUIRED_COLUMNS]


def save_inventory(df: pd.DataFrame) -> None:
    inventory_for_save(df).to_csv(INVENTORY_PATH, index=False, encoding="utf-8-sig")
    load_inventory.clear()


@st.cache_resource
def load_model(model_path: str):
    from ultralytics import YOLO

    return YOLO(model_path)


def get_model_path() -> Path:
    configured = os.getenv("PARTS_MODEL", "").strip()
    return Path(configured) if configured else DEFAULT_MODEL_PATH


def money(value: str) -> str:
    if not value:
        return "-"
    try:
        return f"¥{float(value):,.2f}"
    except ValueError:
        return value


def has_ultralytics() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("._") or "part"


def local_ipv4_addresses() -> list[str]:
    addresses: set[str] = set()
    try:
        hostname = socket.gethostname()
        for item in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = item[4][0]
            if not ip.startswith(("127.", "169.254.")):
                addresses.add(ip)
    except OSError:
        pass

    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        ip = probe.getsockname()[0]
        if not ip.startswith(("127.", "169.254.")):
            addresses.add(ip)
        probe.close()
    except OSError:
        pass

    return sorted(addresses)


def latest_best_model() -> Path | None:
    candidates = sorted((APP_DIR / "runs").rglob("best.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def latest_training_log() -> Path | None:
    candidates = sorted(LOG_DIR.glob("train_*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def train_photo_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = []
    for code in sorted(code for code in df["code"].tolist() if code):
        class_dir = CLS_DATASET_DIR / "train" / safe_filename(code)
        count = len([path for path in class_dir.glob("*") if path.is_file()]) if class_dir.exists() else 0
        counts.append({"code": code, "training_photos": count})
    return pd.DataFrame(counts)


def start_classification_training(epochs: int, imgsz: int) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"train_{stamp}.log"
    run_name = f"cls_{stamp}"
    command = [
        sys.executable,
        "train_parts.py",
        "--data",
        str(CLS_DATASET_DIR),
        "--model",
        "yolo11n-cls.pt",
        "--task",
        "classify",
        "--epochs",
        str(epochs),
        "--imgsz",
        str(imgsz),
        "--project",
        "runs/app_train",
        "--name",
        run_name,
    ]
    log_file = log_path.open("w", encoding="utf-8")
    subprocess.Popen(
        command,
        cwd=APP_DIR,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    return log_path


def sidebar_status(df: pd.DataFrame) -> None:
    model_path = get_model_path()
    missing_photos = sum(resolve_image_path(path) is None for path in df["image_path"]) if not df.empty else 0

    with st.sidebar:
        st.header("状态")
        st.write(f"库存数量：`{len(df)}`")
        st.write(f"模型文件：`{'已找到' if model_path.exists() else '未找到'}`")
        st.write(f"识别依赖：`{'已安装' if has_ultralytics() else '未安装'}`")
        st.write(f"缺失照片：`{missing_photos}`")
        st.caption(f"模型路径：{model_path}")
        st.divider()
        st.header("访问地址")
        st.write("本机：`http://localhost:8502`")
        addresses = local_ipv4_addresses()
        if addresses:
            for ip in addresses:
                st.write(f"局域网：`http://{ip}:8502`")
        else:
            st.caption("未识别到局域网 IPv4 地址。")
        if st.button("重新读取库存"):
            load_inventory.clear()
            st.rerun()


def resolve_image_path(image_path: str) -> Path | None:
    if not image_path:
        return None

    path = Path(image_path)
    if not path.is_absolute():
        path = APP_DIR / path
    return path if path.exists() else None


def inventory_match(df: pd.DataFrame, code: str) -> pd.Series | None:
    rows = df[df["code_norm"] == code.strip().lower()]
    if rows.empty:
        return None
    return rows.iloc[0]


def save_uploaded_photo(code: str, uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
    target = IMAGE_DIR / f"{safe_filename(code)}{suffix}"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    target.write_bytes(uploaded_file.getbuffer())
    return str(target.relative_to(APP_DIR)).replace("\\", "/")


def save_training_photos(code: str, uploaded_files: list) -> int:
    class_dir = CLS_DATASET_DIR / "train" / safe_filename(code)
    class_dir.mkdir(parents=True, exist_ok=True)
    existing_count = len([path for path in class_dir.iterdir() if path.is_file()])
    for offset, uploaded_file in enumerate(uploaded_files, start=1):
        suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
        target = class_dir / f"{existing_count + offset:04d}{suffix}"
        target.write_bytes(uploaded_file.getbuffer())
    return len(uploaded_files)


def remove_part_assets(row: pd.Series, remove_display_photo: bool, remove_training_photos: bool) -> None:
    if remove_display_photo:
        photo = resolve_image_path(row.get("image_path", ""))
        if photo and photo.exists() and APP_DIR in photo.resolve().parents:
            photo.unlink(missing_ok=True)

    if remove_training_photos:
        class_dir = CLS_DATASET_DIR / "train" / safe_filename(row["code"])
        if class_dir.exists() and CLS_DATASET_DIR in class_dir.resolve().parents:
            shutil.rmtree(class_dir)
        val_dir = CLS_DATASET_DIR / "val" / safe_filename(row["code"])
        if val_dir.exists() and CLS_DATASET_DIR in val_dir.resolve().parents:
            shutil.rmtree(val_dir)


def draw_part_card(row: pd.Series, *, show_photo: bool = True) -> None:
    cols = st.columns([1.1, 2])
    with cols[0]:
        photo = resolve_image_path(row.get("image_path", ""))
        if show_photo and photo:
            st.image(str(photo), width="stretch")
        elif show_photo:
            st.info("暂无照片")

    with cols[1]:
        st.subheader(row["code"])
        st.write(row["name"] or "-")
        st.metric("价格", money(row["price"]))
        st.write(f"上层编码：`{row['parent_code'] or '-'}`")
        st.write(f"上层名称：{row['parent_name'] or '-'}")


def predict_parts(model, image: Image.Image, conf: float) -> list[dict]:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image.convert("RGB").save(tmp.name, quality=95)
        tmp_path = tmp.name

    try:
        results = model.predict(tmp_path, conf=conf, verbose=False)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    predictions: list[dict] = []
    for result in results:
        names = result.names
        boxes = getattr(result, "boxes", None)
        probs = getattr(result, "probs", None)

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls.item())
                code = str(names[class_id])
                confidence = float(box.conf.item())
                if confidence >= conf:
                    predictions.append({"code": code, "confidence": confidence})
            continue

        if probs is not None:
            top_ids = getattr(probs, "top5", [])
            top_confs = getattr(probs, "top5conf", [])
            for class_id, confidence in zip(top_ids, top_confs):
                confidence_value = float(confidence.item() if hasattr(confidence, "item") else confidence)
                if confidence_value >= conf:
                    predictions.append(
                        {
                            "code": str(names[int(class_id)]),
                            "confidence": confidence_value,
                        }
                    )

    predictions.sort(key=lambda item: item["confidence"], reverse=True)
    return predictions


def setup_page() -> None:
    st.set_page_config(page_title="配件识别工具", layout="wide")
    st.title("配件识别工具")
    st.caption("上传照片识别库存配件；输入上层编码查看所有下层配件。")


def require_password() -> bool:
    password = os.getenv("PARTS_APP_PASSWORD", "").strip()
    if not password:
        return True

    if st.session_state.get("authenticated"):
        return True

    with st.form("login_form"):
        entered = st.text_input("访问密码", type="password")
        submitted = st.form_submit_button("进入")

    if submitted and entered == password:
        st.session_state["authenticated"] = True
        st.rerun()
    elif submitted:
        st.error("密码不正确。")

    return False


def recognition_tab(df: pd.DataFrame) -> None:
    uploaded = st.file_uploader("拖入或选择配件照片", type=IMAGE_TYPES)
    model_path = get_model_path()
    conf = st.slider("识别置信度", min_value=0.05, max_value=0.95, value=0.25, step=0.05)

    if not model_path.exists():
        st.warning(f"还没有找到模型：{model_path}")
        st.write("把训练好的模型放到 `models/best.pt`，或设置环境变量 `PARTS_MODEL` 指向模型文件。")
        return

    if not has_ultralytics():
        st.warning("还没有安装 Ultralytics。")
        st.code("python -m pip install -r requirements.txt", language="powershell")
        return

    if uploaded is None:
        return

    image = Image.open(uploaded)
    left, right = st.columns([1, 1.35])
    with left:
        st.image(image, caption="待识别照片", width="stretch")

    with right:
        with st.spinner("正在识别..."):
            model = load_model(str(model_path))
            predictions = predict_parts(model, image, conf)

        if not predictions:
            st.error("没有识别到配件。可以调低置信度，或补充训练照片。")
            return

        st.write("识别结果")
        for prediction in predictions[:5]:
            row = inventory_match(df, prediction["code"])
            confidence = prediction["confidence"]
            if row is None:
                st.warning(f"`{prediction['code']}`，置信度 {confidence:.1%}，但库存表里没有这个编码。")
                continue
            st.progress(min(confidence, 1.0), text=f"{row['code']} / 置信度 {confidence:.1%}")
            draw_part_card(row, show_photo=True)


def parent_lookup_tab(df: pd.DataFrame) -> None:
    parent_options = sorted(code for code in df["parent_code"].dropna().unique() if str(code).strip())
    selected_parent = st.selectbox("选择已有上层编码", [""] + parent_options, format_func=lambda value: value or "手动输入")
    manual_parent = st.text_input("上层编码", placeholder="例如 ASM-1001").strip()
    parent_code = manual_parent or selected_parent
    if not parent_code:
        return

    children = df[df["parent_norm"] == parent_code.lower()].copy()
    if children.empty:
        st.info("没有找到这个上层编码对应的下层配件。")
        return

    st.write(f"共找到 {len(children)} 个下层配件")
    st.download_button(
        "导出查询结果 CSV",
        data=children[["code", "name", "price", "parent_code", "parent_name", "image_path"]].to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{parent_code}_children.csv",
        mime="text/csv",
    )
    st.dataframe(
        children[["code", "name", "price", "parent_code", "parent_name"]],
        hide_index=True,
        width="stretch",
    )

    for _, row in children.iterrows():
        with st.container(border=True):
            draw_part_card(row)


def inventory_tab(df: pd.DataFrame) -> None:
    st.subheader("新增或更新配件")
    with st.form("part_form", clear_on_submit=False):
        cols = st.columns(3)
        code = cols[0].text_input("配件编码").strip()
        name = cols[1].text_input("配件名称").strip()
        price = cols[2].text_input("价格").strip()
        parent_cols = st.columns(2)
        parent_code = parent_cols[0].text_input("上层编码").strip()
        parent_name = parent_cols[1].text_input("上层名称").strip()
        photo = st.file_uploader("配件照片", type=IMAGE_TYPES, key="part_photo")
        submitted = st.form_submit_button("保存配件")

    if submitted:
        if not code:
            st.error("配件编码不能为空。")
        else:
            image_path = ""
            existing = inventory_match(df, code)
            if existing is not None:
                image_path = existing["image_path"]
            if photo is not None:
                image_path = save_uploaded_photo(code, photo)

            new_row = {
                "code": code,
                "name": name,
                "price": price,
                "parent_code": parent_code,
                "parent_name": parent_name,
                "image_path": image_path,
            }
            kept = df[df["code_norm"] != code.lower()][REQUIRED_COLUMNS]
            save_inventory(pd.concat([kept, pd.DataFrame([new_row])], ignore_index=True))
            st.success(f"已保存 {code}")
            st.rerun()

    st.divider()
    st.subheader("删除配件")
    if df.empty:
        st.info("当前没有可删除的配件。")
    else:
        delete_code = st.selectbox("选择要删除的配件编码", sorted(df["code"].tolist()), key="delete_part_code")
        delete_row = inventory_match(df, delete_code)
        if delete_row is not None:
            st.write(f"将删除：`{delete_row['code']}` {delete_row['name'] or ''}")
            delete_cols = st.columns(2)
            remove_display_photo = delete_cols[0].checkbox("同时删除展示照片", value=False)
            remove_training_photos = delete_cols[1].checkbox("同时删除训练照片", value=False)
            confirm = st.text_input("输入配件编码确认删除", key="delete_confirm").strip()
            if st.button("删除配件", type="primary", disabled=confirm != delete_code):
                remaining = df[df["code_norm"] != delete_code.lower()][REQUIRED_COLUMNS]
                remove_part_assets(delete_row, remove_display_photo, remove_training_photos)
                save_inventory(remaining)
                st.success(f"已删除 {delete_code}")
                st.rerun()

    st.divider()
    st.subheader("批量维护")
    edited = st.data_editor(
        df[REQUIRED_COLUMNS],
        hide_index=True,
        width="stretch",
        num_rows="dynamic",
        key="inventory_editor",
    )
    editor_cols = st.columns([1, 1, 4])
    if editor_cols[0].button("保存表格修改"):
        cleaned = inventory_for_save(edited)
        duplicated = cleaned[cleaned["code"].duplicated(keep=False) & cleaned["code"].ne("")]
        if not duplicated.empty:
            st.error("存在重复配件编码，请先处理后再保存。")
        else:
            save_inventory(cleaned)
            st.success("库存表已保存。")
            st.rerun()

    editor_cols[1].download_button(
        "导出库存 CSV",
        data=df[REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8-sig"),
        file_name="inventory.csv",
        mime="text/csv",
    )

    uploaded_csv = st.file_uploader("导入库存 CSV，会覆盖当前 inventory.csv", type=["csv"], key="inventory_import")
    if uploaded_csv is not None:
        imported = pd.read_csv(uploaded_csv, dtype=str).fillna("")
        missing = set(REQUIRED_COLUMNS) - set(imported.columns)
        if missing:
            st.error("导入文件缺少字段：" + ", ".join(sorted(missing)))
        elif st.button("确认导入并覆盖"):
            save_inventory(imported)
            st.success("已导入库存 CSV。")
            st.rerun()


def training_photos_tab(df: pd.DataFrame) -> None:
    st.subheader("采集分类训练照片")
    if df.empty:
        st.info("请先在库存维护里新增配件编码。")
        return

    code_options = sorted(code for code in df["code"].tolist() if code)
    selected_code = st.selectbox("配件编码", code_options)
    files = st.file_uploader(
        "上传这个配件的多张训练照片",
        type=IMAGE_TYPES,
        accept_multiple_files=True,
        key="training_photos",
    )
    if st.button("保存训练照片", disabled=not files):
        saved = save_training_photos(selected_code, files)
        st.success(f"已为 {selected_code} 保存 {saved} 张训练照片。")

    st.divider()
    counts_df = train_photo_counts(df)
    st.dataframe(counts_df, hide_index=True, width="stretch")
    st.caption(f"训练照片目录：{CLS_DATASET_DIR / 'train'}")

    st.divider()
    st.subheader("训练分类模型")
    train_cols = st.columns(3)
    epochs = train_cols[0].number_input("训练轮数", min_value=1, max_value=300, value=50, step=1)
    imgsz = train_cols[1].selectbox("图片尺寸", [224, 320, 416, 640], index=0)
    enough_data = not counts_df.empty and counts_df["training_photos"].gt(0).all()
    train_cols[2].write("")
    train_cols[2].write("")
    if train_cols[2].button("开始训练分类模型", disabled=not has_ultralytics() or not enough_data):
        log_path = start_classification_training(int(epochs), int(imgsz))
        st.success(f"训练已在后台开始，日志：{log_path}")

    if not has_ultralytics():
        st.warning("还没有安装 Ultralytics，不能训练。")
    elif not enough_data:
        st.warning("每个配件编码至少需要 1 张训练照片，才能开始训练。")

    log_path = latest_training_log()
    if log_path and log_path.exists():
        st.write(f"最新训练日志：`{log_path}`")
        try:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-30:])
            st.code(tail or "训练刚启动，日志稍后刷新。", language="text")
        except OSError as exc:
            st.warning(f"暂时无法读取日志：{exc}")

    best_model = latest_best_model()
    if best_model:
        st.write(f"最新训练模型：`{best_model}`")
        if st.button("使用最新 best.pt 作为识别模型"):
            DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_model, DEFAULT_MODEL_PATH)
            load_model.clear()
            st.success(f"已复制到 {DEFAULT_MODEL_PATH}，可以到照片识别页测试。")


def validate_inventory(df: pd.DataFrame) -> list[tuple[str, str]]:
    issues: list[tuple[str, str]] = []
    if df.empty:
        issues.append(("WARN", "库存表为空。"))
        return issues

    blank_codes = df[df["code"].eq("")]
    if not blank_codes.empty:
        issues.append(("FAIL", f"有 {len(blank_codes)} 行缺少配件编码。"))

    duplicated = df[df["code"].duplicated(keep=False) & df["code"].ne("")]["code"].tolist()
    if duplicated:
        issues.append(("FAIL", "重复配件编码：" + ", ".join(sorted(set(duplicated)))))

    missing_photos = [row["code"] for _, row in df.iterrows() if row["image_path"] and resolve_image_path(row["image_path"]) is None]
    if missing_photos:
        issues.append(("WARN", "缺失照片：" + ", ".join(missing_photos[:20])))

    invalid_prices = []
    for _, row in df.iterrows():
        if row["price"]:
            try:
                float(row["price"])
            except ValueError:
                invalid_prices.append(row["code"])
    if invalid_prices:
        issues.append(("WARN", "价格不是数字：" + ", ".join(invalid_prices[:20])))

    child_codes = set(df["code_norm"])
    self_parent = df[df["code_norm"].eq(df["parent_norm"]) & df["code_norm"].ne("")]
    if not self_parent.empty:
        issues.append(("WARN", "配件的上层编码等于自身：" + ", ".join(self_parent["code"].tolist())))

    parent_as_part = df[df["parent_norm"].isin(child_codes) & df["parent_norm"].ne("")]
    if not parent_as_part.empty:
        issues.append(("OK", f"有 {len(parent_as_part)} 个上层编码也存在于配件编码中，可用于多级结构。"))

    if not issues:
        issues.append(("OK", "库存表、照片路径和价格格式未发现问题。"))
    return issues


def system_tab(df: pd.DataFrame) -> None:
    st.subheader("系统检查")
    st.write(f"库存文件：`{INVENTORY_PATH}`")
    st.write(f"照片目录：`{IMAGE_DIR}`")
    st.write(f"分类训练集：`{CLS_DATASET_DIR}`")
    st.write(f"模型文件：`{get_model_path()}`")

    for level, message in validate_inventory(df):
        if level == "FAIL":
            st.error(message)
        elif level == "WARN":
            st.warning(message)
        else:
            st.success(message)

    st.code("python tools/check_setup.py", language="powershell")
    st.code("python tools/build_cls_dataset.py --val-ratio 0.2", language="powershell")
    st.code("python train_parts.py --data datasets/parts_cls --model yolo11n-cls.pt --task classify --epochs 50", language="powershell")


def main() -> None:
    setup_page()
    if not require_password():
        return

    try:
        df = load_inventory(INVENTORY_PATH)
    except ValueError as exc:
        st.error(str(exc))
        return

    sidebar_status(df)

    if df.empty:
        st.warning("inventory.csv 为空。请先维护库存编码、价格、上层关系和照片路径。")

    tab_recognize, tab_parent, tab_inventory, tab_training, tab_system = st.tabs(
        ["照片识别", "上层查询", "库存维护", "训练照片", "系统检查"]
    )
    with tab_recognize:
        recognition_tab(df)
    with tab_parent:
        parent_lookup_tab(df)
    with tab_inventory:
        inventory_tab(df)
    with tab_training:
        training_photos_tab(df)
    with tab_system:
        system_tab(df)


if __name__ == "__main__":
    main()
