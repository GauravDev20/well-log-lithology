"""End-to-end CLI runner for well-log lithofacies classification."""

from pathlib import Path
from src.data_loader import load_facies_data
from src.features import engineer_geological_features
from src.preprocessing import clean_well_logs
from src.train_evaluate import run_leave_one_well_out, train_and_save_final_model


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_df = load_facies_data()
    clean_df = clean_well_logs(raw_df, exclude_recruit_f9=True)
    feat_df, feature_cols = engineer_geological_features(clean_df)

    processed_path = project_root / "data" / "processed" / "well_logs_engineered.csv"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(processed_path, index=False)

    oof_pred, metrics = run_leave_one_well_out(feat_df, feature_cols, smooth_window=5)
    print("Blind-Well Leave-One-Well-Out Results:")
    for key, value in metrics.items():
        print(f"  {key:<18}: {value:.3f}")

    models_dir = project_root / "outputs" / "models"
    train_and_save_final_model(feat_df, feature_cols, oof_pred, models_dir)
    print(f"Saved model artifacts and predictions to: {models_dir}")


if __name__ == "__main__":
    main()
