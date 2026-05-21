# ── model/train.py ───────────────────────────────────────────────────────────
"""
Train a ResNet-50 classifier for waste categorisation.

Usage:
    python model/train.py --data_dir dataset --output_dir model/output
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def build_model(num_classes: int = 6):
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    base = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    out = Dense(num_classes, activation="softmax")(x)
    return Model(inputs=base.input, outputs=out)


def get_generators(data_dir: Path, batch_size: int):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train = train_gen.flow_from_directory(
        data_dir / "train", target_size=(224, 224), batch_size=batch_size, class_mode="categorical"
    )
    val = val_gen.flow_from_directory(
        data_dir / "val", target_size=(224, 224), batch_size=batch_size, class_mode="categorical"
    )
    return train, val


def plot_history(history, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train")
        ax.plot(history.history[metric[1]], label="Val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png")
    print(f"Saved training_curves.png → {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-50 waste classifier")
    parser.add_argument("--data_dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    model = build_model()
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    train_gen, val_gen = get_generators(args.data_dir, args.batch_size)

    callbacks = [
        ModelCheckpoint(
            str(args.output_dir / "resnet50_waste.h5"),
            save_best_only=True,
            monitor="val_accuracy",
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
    ]

    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
    )

    plot_history(history, args.output_dir)
    print("Training complete.")


if __name__ == "__main__":
    main()
