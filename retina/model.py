"""ResNet50 backbone pre-trained on ImageNet + a small classification head."""

from typing import Optional

import keras

from .config import CLASS_NAMES, IMG_SIZE

BACKBONE_NAME = "resnet50"


def build_model(img_size: int = IMG_SIZE, weights: Optional[str] = "imagenet", dropout: float = 0.5) -> keras.Model:
    """Frozen ResNet50 -> global average pooling -> dropout -> softmax over the 5 grades."""
    backbone = keras.applications.ResNet50(include_top=False, weights=weights,
                                           input_shape=(img_size, img_size, 3), name=BACKBONE_NAME)
    backbone.trainable = False
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    # training=False keeps BatchNorm statistics frozen, also during fine-tuning.
    x = backbone(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="retina_resnet50")


def unfreeze_top_layers(model: keras.Model, n_layers: int = 100) -> int:
    """Make the last `n_layers` of the backbone trainable (BatchNorm layers stay frozen). Returns how many."""
    backbone = model.get_layer(BACKBONE_NAME)
    backbone.trainable = True
    trainable = 0
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= len(backbone.layers) - n_layers and not isinstance(
            layer, keras.layers.BatchNormalization)
        trainable += layer.trainable
    return trainable


def compile_model(model: keras.Model, learning_rate: float, focal_gamma: float = 2.0) -> None:
    """Focal loss puts more weight on hard examples (e.g. the Moderate grade, often confused)."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalFocalCrossentropy(gamma=focal_gamma),
        metrics=["accuracy", keras.metrics.AUC(name="auc", multi_label=True)],
    )
