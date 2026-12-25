"""Multi-filter CNN layer: replace a 3x3 convolution with parallel 3x3, 5x5 and 7x7
convolutions that share the original filter budget.

This is a Keras 3 port of the functions in the research notebooks under
``code/analysis``. The published experiments were run with those notebooks, not
with this module.

    from tensorflow import keras
    from multi_filter_layer import replace_3x3_convs

    base = keras.applications.DenseNet121(include_top=False, weights=None,
                                          input_shape=(224, 224, 3))
    fixed = replace_3x3_convs(base, ratios=(0.75, 0.20, 0.05))
    decreasing = replace_3x3_convs(base, ratios=(0.75, 0.20, 0.05), decreasing=True)
"""

from tensorflow import keras
from tensorflow.keras import layers


def split_filters(filters, ratios, position=0, total=1):
    """Return the number of (3x3, 5x5, 7x7) filters for one layer.

    ``ratios`` are the shares of the 3x3, 5x5 and 7x7 kernels. For the decreasing
    structure, ``position`` (1..total) shrinks the 5x5 and 7x7 shares with depth.
    The fixed structure uses the default ``position=0``. Rounding remainders and
    filters released by the larger kernels go to 3x3.
    """
    scale = 1 - position / total
    f5 = int(int(filters * ratios[1]) * scale)
    f7 = int(int(filters * ratios[2]) * scale)
    return filters - f5 - f7, f5, f7


def multi_filter_conv2d(x, counts, strides=(1, 1), padding="same", name="mf"):
    """Apply the parallel convolutions and concatenate them along the channels.

    The output shape equals that of a 3x3 convolution with ``sum(counts)``
    filters and the same ``strides`` and ``padding``.
    """
    branches = []
    for kernel, filters in zip((3, 5, 7), counts):
        if filters == 0:
            continue
        branch = layers.Conv2D(
            filters,
            kernel,
            strides=strides,
            padding=padding,
            kernel_initializer=keras.initializers.GlorotUniform(seed=0),
            name=f"{name}-{kernel}x{kernel}",
        )(x)
        if padding == "valid" and kernel > 3:
            # A larger kernel gives a smaller map: pad it back to the 3x3 size.
            if tuple(strides) == (1, 1):
                pad = (kernel - 3) // 2
            else:
                pad = ((0, 1), (0, 1)) if kernel == 5 else 1
            branch = layers.ZeroPadding2D(pad)(branch)
        branches.append(branch)

    if len(branches) == 1:
        return branches[0]
    return layers.Concatenate(axis=-1, name=f"{name}-concat")(branches)


def replace_3x3_convs(model, ratios=(0.75, 0.20, 0.05), decreasing=False):
    """Rebuild a functional ``model`` with every 3x3 ``Conv2D`` made multi-filter.

    Other layers are reused with their weights. The new convolutions are freshly
    initialised, so train the returned model before using it.
    """
    targets = [
        layer.name
        for layer in model.layers
        if type(layer) is layers.Conv2D and tuple(layer.kernel_size) == (3, 3)
    ]

    def call(layer, *args, **kwargs):
        if layer.name not in targets:
            return layer(*args, **kwargs)
        position = targets.index(layer.name) + 1 if decreasing else 0
        counts = split_filters(layer.filters, ratios, position, len(targets))
        return multi_filter_conv2d(
            args[0], counts, layer.strides, layer.padding, name=layer.name
        )

    return keras.models.clone_model(
        model, clone_function=lambda layer: layer, call_function=call
    )
