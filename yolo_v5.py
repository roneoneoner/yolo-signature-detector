import os
from pathlib import Path
from pdf2image import convert_from_path
import cv2
import numpy as np
from ultralytics import YOLO
from huggingface_hub import hf_hub_download, login
from concurrent.futures import ThreadPoolExecutor
import shutil
import csv
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()  # 自動載入 .env 中的 HF_TOKEN

# ─── Hugging Face 認證（安全做法） ──────────────────────────────────────────
# 建議使用方式（優先順序）：
# 1. 本機執行一次：huggingface-cli login  → 之後自動使用快取
# 2. 設定環境變數：HF_TOKEN=你的token
# 3. 程式會先檢查環境變數，若無則使用快取，若都沒有才提示登入

token = os.getenv("HF_TOKEN")
if token:
    login(token=token)
    print("已使用環境變數 HF_TOKEN 登入 Hugging Face")
else:
    try:
        login()  # 使用 huggingface-cli 快取的 token
        print("已使用本機快取 token 登入")
    except Exception as e:
        print("需要 Hugging Face 登入，請先執行：huggingface-cli login")
        print("或設定環境變數 HF_TOKEN")
        raise e

# ─── 下載 / 載入模型 ────────────────────────────────────────────────────────
print("正在下載或檢查簽名檢測模型...")
model_path = hf_hub_download(
    repo_id="tech4humans/yolov8s-signature-detector",
    filename="yolov8s.pt"
)
model = YOLO(model_path)
print("簽名檢測模型已載入完成！")

# ─── 設定參數 ───────────────────────────────────────────────────────────────
PDF_FOLDER = "pdf"
OUTPUT_SIGNED_PDFS = "signed_pdfs"
OUTPUT_UNSIGNED_PDFS = "unsigned_pdfs"
OUTPUT_SIGNED_IMAGES = "signed_images"          # 存放有紅框標記的頁面圖片
MIN_CONF = 0.4                                  # 信心度門檻，可視情況調高至 0.55~0.65

os.makedirs(OUTPUT_SIGNED_PDFS, exist_ok=True)
os.makedirs(OUTPUT_UNSIGNED_PDFS, exist_ok=True)
os.makedirs(OUTPUT_SIGNED_IMAGES, exist_ok=True)

# 用來收集結果，之後寫入 CSV
results_list = []

def process_pdf(pdf_path: Path):
    """
    處理單一 PDF 檔案：
    - 轉成圖片
    - 每頁偵測簽名
    - 在有簽名的頁面畫紅框 + 信心度
    - 儲存標記後的頁面圖片
    - 將 PDF 移動到 signed 或 unsigned 資料夾
    - 記錄結果到 CSV 清單
    """
    try:
        # PDF 轉成 PIL 圖片列表
        images = convert_from_path(
            pdf_path,
            dpi=160,
            poppler_path=r"C:\poppler-25.12.0\Library\bin"   # ← 請改成你實際的 poppler 路徑
        )

        signature_pages = []           # 有簽名的頁碼（從 1 開始）
        total_signatures = 0
        page_details = []              # 每頁的簽名數量與信心度

        for i, pil_img in enumerate(images):
            img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            results = model(img_cv, conf=MIN_CONF, iou=0.45, verbose=False)

            if len(results[0].boxes) > 0:
                page_num = i + 1
                signature_pages.append(page_num)
                sig_count = len(results[0].boxes)
                total_signatures += sig_count

                # 在副本上畫框
                img_annotated = img_cv.copy()
                confidences = []

                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf)
                    confidences.append(round(conf, 3))

                    # 畫紅色框 + 標籤
                    cv2.rectangle(img_annotated, (x1, y1), (x2, y2), (0, 0, 255), 4)
                    label = f"Sign {conf:.2f}"
                    cv2.putText(img_annotated, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                    # （選用）儲存單一簽名裁切圖
                    # crop = img_cv[y1:y2, x1:x2]
                    # crop_fn = f"{pdf_path.stem}_p{page_num:02d}_crop_{len(confidences)}.jpg"
                    # cv2.imwrite(str(Path(OUTPUT_SIGNED_IMAGES) / crop_fn), crop)

                # 儲存整頁標記圖
                img_fn = f"{pdf_path.stem}_page_{page_num:02d}_signatures.jpg"
                save_path = Path(OUTPUT_SIGNED_IMAGES) / img_fn
                cv2.imwrite(str(save_path), img_annotated)

                print(f"  第 {page_num:2d} 頁：找到 {sig_count} 個簽名 → 已儲存 {img_fn}")

                page_details.append(
                    f"第 {page_num} 頁：{sig_count} 個簽名，信心度 {', '.join(map(str, confidences))}"
                )

        # 決定移動目標資料夾
        has_signature = len(signature_pages) > 0
        dest_folder = OUTPUT_SIGNED_PDFS if has_signature else OUTPUT_UNSIGNED_PDFS
        dest_path = Path(dest_folder) / pdf_path.name
        shutil.move(str(pdf_path), str(dest_path))

        status = "有簽名" if has_signature else "無簽名"
        page_str = ", ".join(map(str, sorted(signature_pages))) if signature_pages else ""
        print(
            f"完成：{pdf_path.name} → {status} "
            f"（{len(signature_pages)} 頁有簽名）→ 已移動至 {dest_folder}"
        )

        # 記錄到 CSV 清單
        results_list.append({
            "filename": pdf_path.name,
            "has_signature": "是" if has_signature else "否",
            "signature_page_count": len(signature_pages),
            "signature_pages": page_str,
            "total_signature_count": total_signatures,
            "details": "; ".join(page_details)[:300],  # 避免太長
            "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": f"找到 {len(signature_pages)} 頁有簽名" if has_signature else ""
        })

    except Exception as e:
        print(f"處理 {pdf_path.name} 失敗：{e}")
        results_list.append({
            "filename": pdf_path.name,
            "has_signature": "錯誤",
            "signature_page_count": 0,
            "signature_pages": "",
            "total_signature_count": 0,
            "details": "",
            "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": str(e)[:200]
        })


# ─── 主程式 ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pdf_files = list(Path(PDF_FOLDER).glob("*.pdf"))

    if not pdf_files:
        print(f"資料夾 '{PDF_FOLDER}' 內找不到任何 PDF 檔案")
    else:
        print(f"找到 {len(pdf_files)} 份 PDF，開始處理...\n")

        with ThreadPoolExecutor(max_workers=4) as executor:
            executor.map(process_pdf, pdf_files)

        # 產生 CSV 報告
        if results_list:
            csv_path = Path("signature_report.csv")
            fieldnames = [
                "filename", "has_signature", "signature_page_count",
                "signature_pages", "total_signature_count", "details",
                "processed_at", "note"
            ]

            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(results_list)

            print(f"\n全部處理完成！")
            print(f"報告 CSV 已產生：{csv_path.absolute()}")
            print(f"帶紅框的簽名頁面圖片全部存放在：{Path(OUTPUT_SIGNED_IMAGES).absolute()}")
        else:
            print("\n處理完成，但沒有任何結果記錄。")