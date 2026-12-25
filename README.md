# Multi-Filter CNN Layer: M.Sc. Research

Master of Science in Computer Science, awarded February 2025  
Faculty of Computers and Artificial Intelligence, Beni-Suef University, Egypt  
Researcher: **Mohamed Aboukhair** ([GitHub](https://github.com/MohmedAAK) · [LinkedIn](https://www.linkedin.com/in/mohamed-abo-al-kuar))

## Highlights

| Result | Baseline (3×3) | Multi-filter |
|---|---|---|
| Best flower score: DenseNet201, 512×512, decreasing structure | 0.734 | **0.775** |
| Largest flower gain: ResNet50, 331×331, 75-20-5 | 0.637 | **0.688** |
| Largest flower gain: DenseNet121, 512×512, 75-20-5 | 0.680 | **0.731** |
| Best ISIC 2018 score: DenseNet121, 224×224, 75-20-5 | 0.783 | **0.794** |

- Up to **5 points** of improvement by swapping the convolution layers, with the same number of filters per layer.
- The **decreasing structure** gets close to the best fixed setting with fewer added parameters.

## Research question

Most CNNs rely on 3×3 filters. Larger filters can learn stronger features, but cost more computation, overfit more easily and change the output size. Can one layer mix filter sizes and gain the benefit without paying the full cost?

The work was done in two steps: first study what is known about filter size, then design a layer around the findings.

## Publications

1. Aboukhair, M., Koura, A., & Kayed, M. (2024). **A pilot study of novel multi-filter CNN layer.** *Network: Computation in Neural Systems*, 37(1), 98–119. [10.1080/0954898X.2024.2434487](https://doi.org/10.1080/0954898X.2024.2434487) (online 2024, in issue 2026)
2. Aboukhair, M., Alsheref, F., Assiri, A., Koura, A., & Kayed, M. (2025). **CNN filter sizes, effects, limitations, and challenges: An exploratory study.** *Network: Computation in Neural Systems*. [10.1080/0954898X.2025.2533865](https://doi.org/10.1080/0954898X.2025.2533865)

The PDFs in this repository are preprints and the summaries below follow them. Cite the published versions.

## Research 1: CNN filter sizes, effects, limitations and challenges

[Preprint](pre-research/Expletory_study_about_Filter_size_and_its_effects.pdf)

A review of how filter size affects CNNs, covering architectures from LeNet (1989) to SLaKNet (2023) and six studies that compare filter sizes directly.

**Main finding:** the usual preference for 3×3 rests largely on tests with small images. Four of the six studies argue against larger filters. The two with the most pixels per image support them.

![Six filter-size studies plotted by the pixels in their largest image; the two largest support larger filters](figures/filter_size_studies.png)

| Challenges of larger filters | Opportunities |
|---|---|
| Output dimensions shrink or need padding | Capture larger spatial patterns |
| More computation and training time | Larger effective receptive fields |
| Higher risk of overfitting | Better use of large images |
| | Stronger learners |

**Recommended test design for future filter-size studies:**

- Filter sizes covering at least 3 to 11.
- Image sizes covering at least 128 to 512.
- Hyperparameters, especially the number of epochs, treated as a factor.
- At least two datasets.
- Model depth tested.
- Effective receptive fields examined where possible.

## Research 2: the multi-filter layer

[Preprint](research/A_Pilot_Study_of_Novel_Multi_Filter_CNN_Layer.pdf)
The layer splits the filter budget of a 3×3 convolution across parallel 3×3, 5×5 and 7×7 convolutions, pads them to the same output size and concatenates the results, so it can replace a 3×3 layer in an existing network.

```mermaid
flowchart LR
    X[Input] --> A["3×3 conv (e.g. 75%)"]
    X --> B["5×5 conv (e.g. 20%)"]
    X --> C["7×7 conv (e.g. 5%)"]
    A --> D[Concatenate]
    B --> D
    C --> D
    D --> Y["Same shape as a 3×3 layer"]
```

Two structures use it:

- **Fixed structure:** every replaced layer uses the same percentages, for example 75-20-5.
- **Decreasing structure:** the share of 5×5 and 7×7 filters shrinks with depth, `f = int(int(F·p) · (1 − pos/C))`, and 3×3 takes the rest. `F` is the layer's filter count, `p` the starting share, `pos` the layer's position and `C` the number of replaced layers.

### Results

Flower Classification with TPUs: mean score over six backbones (ResNet50/101/152, DenseNet121/169/201). Column names are the 3×3-5×5-7×7 percentages. Values are computed from [the results CSV](code/results/filter%20research%20-%20all%20flower.csv).

| Image size | Baseline | 75-20-5 | 88-10-2 | 85-15 | 95-5 | Decreasing |
|---|---|---|---|---|---|---|
| 512×512 | 0.692 | **0.721** | 0.705 | 0.711 | 0.699 | 0.719 |
| 331×331 | 0.682 | **0.698** | 0.690 | 0.688 | 0.688 | 0.693 |
| 224×224 | 0.637 | 0.636 | 0.632 | 0.640 | **0.640** | 0.638 |

![Change in mean score versus the 3x3 baseline for five multi-filter variants at three image sizes](figures/gain_by_image_size.png)

![Score of baseline, 75-20-5 and decreasing structure for six backbones at 512x512](figures/backbones_512.png)

- Gains appear at the larger image sizes, up to about 5 points for a single model. At 224×224 the means are close to the baseline.
- On ISIC 2018 at 224×224, the preprint reports a mean of 0.784 for 75-20-5 against 0.771 for the baseline.
- DenseNet was more stable than ResNet, and DenseNet201 had the best mean on the flower dataset.
- The decreasing structure came close to 75-20-5 with fewer added parameters.
- On binary classification (SIIM-ISIC Melanoma) the layer made no meaningful difference.

## Using the layer

```bash
pip install -r requirements.txt
```

```python
import sys
sys.path.append("code")

from tensorflow import keras
from multi_filter_layer import replace_3x3_convs

base = keras.applications.DenseNet121(include_top=False, weights=None, input_shape=(224, 224, 3))
model = replace_3x3_convs(base, ratios=(0.75, 0.20, 0.05), decreasing=True)
```

[`code/multi_filter_layer.py`](code/multi_filter_layer.py) is a Keras 3 port of the notebook implementation. The published results were produced with the original notebooks, not with this port.

## Repository map

| Path | Content |
|---|---|
| [`research/`](research) | Preprint of the multi-filter layer pilot study |
| [`pre-research/`](pre-research) | Preprint of the filter-size exploratory study |
| [`code/multi_filter_layer.py`](code/multi_filter_layer.py) | Reusable layer and model conversion |
| [`code/analysis/`](code/analysis) | Parameter-increase analysis for both structures |
| [`code/structure/`](code/structure) | Example training notebook (DenseNet169, TPU) |
| [`code/results/`](code/results) | Raw flower results, analysis notebook and `make_plots.py` |
| [`figures/`](figures) | README figures |

## Earlier work

B.Sc. graduation project (team leader): [Novel Methods for Enhancing Skin Cancer Classification](https://github.com/MohmedAAK/Novel-Methods-For-Enchancing-Skin-Cancer-Classification).

## Citation

```bibtex
@article{aboukhair2024multifilter,
  title   = {A pilot study of novel multi-filter {CNN} layer},
  author  = {Aboukhair, Mohamed and Koura, Abdelrahim and Kayed, Mohammed},
  journal = {Network: Computation in Neural Systems},
  volume  = {37},
  number  = {1},
  pages   = {98--119},
  year    = {2024},
  doi     = {10.1080/0954898X.2024.2434487}
}

@article{aboukhair2025filtersizes,
  title   = {{CNN} filter sizes, effects, limitations, and challenges: An exploratory study},
  author  = {Aboukhair, Mohamed and Alsheref, Fahad and Assiri, Adel and Koura, Abdelrahim and Kayed, Mohammed},
  journal = {Network: Computation in Neural Systems},
  year    = {2025},
  doi     = {10.1080/0954898X.2025.2533865}
}
```

## License

[Attribution-NonCommercial-ShareAlike 4.0 International](Licence.md).
