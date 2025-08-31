import argparse
import pandas as pd
import joblib
import zipfile
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path tới file test.csv (ví dụ vihallu-warmup.csv)")
    parser.add_argument("--model_dir", type=str, required=True, help="Thư mục chứa model.joblib")
    parser.add_argument("--out", type=str, required=True, help="Tên file output CSV (ví dụ submit.csv)")
    parser.add_argument("--zip", action="store_true", help="Tùy chọn: nén thành submit.zip")
    args = parser.parse_args()

    # Đọc dữ liệu test
    df = pd.read_csv(args.data)

    # Tạo input X (kết hợp context + prompt + response)
    X = df[["context", "prompt", "response"]].agg(" ".join, axis=1)

    # Load model
    model = joblib.load(os.path.join(args.model_dir, "model.joblib"))

    # Dự đoán
    preds = model.predict(X)

    # Tạo DataFrame submission (chỉ giữ id + predict_label)
    submit_df = pd.DataFrame({
        "id": df["id"], 
        "predict_label": preds
    })

    # Lưu ra CSV
    submit_df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"✅ Predictions saved to {args.out}")

    # Nếu có flag --zip thì nén file CSV lại
    if args.zip:
        zip_name = "submit.zip"
        with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(args.out, arcname="submit.csv")
        print(f"✅ Đã nén thành {zip_name}, sẵn sàng để nộp 🚀")
