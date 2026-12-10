# Dataset licenses and video credits

## Training and evaluation datasets

We trained the ego-view adapter on the six datasets below. Ego-Exo4D and Nymeria also supplied the held-out clips for quantitative and qualitative evaluation.

| Training dataset | Data license and terms |
| --- | --- |
| Ego-Exo4D | Access requires accepting the contributing institutions’ agreements. They permit specified research and commercial development, require citation, and restrict redistribution of the recordings. [Dataset agreements (PDF)](https://ego4d-data.org/pdfs/Ego-Exo4D-Model-License.pdf) |
| Nymeria | CC BY-NC 4.0 permits noncommercial use. Credit the creators and identify changes when sharing the data or adaptations. [Nymeria dataset license](https://github.com/facebookresearch/nymeria_dataset/blob/main/NYMERIA_DATASET_LICENSE) |
| EgoHTR | CC BY 4.0 permits commercial use with attribution. The access terms also require citation, prohibit re-identification, and require users to update or delete records on request. [EgoHTR dataset terms](https://huggingface.co/datasets/leggedrobotics/egohtr) |
| H2O (Two Hands Manipulating Objects) | ETH Zurich limits use to academic purposes, prohibits commercial use and transfer to third parties, and requires citation in publications. [H2O terms of use](https://h2odataset.ethz.ch/) |
| ARCTIC | Max Planck permits noncommercial research, education, and art. The license expressly prohibits training models for commercial use and requires prior written permission to share the data. [ARCTIC data and software license](https://arctic.is.tue.mpg.de/license.html) |
| TRUMANS | We rendered synthetic training pairs from TRUMANS scenes. Approved researchers may use the dataset for noncommercial research and education. [TRUMANS terms of use](https://docs.google.com/forms/d/e/1FAIpQLSdF62BQ9TQTSTW0HzyNeRPhlzmREL5T8hUGn-484W1I3eVihQ/viewform) |

## DAVIS example footage

We used DAVIS only for qualitative inference and demo examples. The archives list [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for the dataset and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for sequences owned by the DAVIS authors, including `horsejump-high` and `dog-control`. The README preview pairs `horsejump-high` footage with a generated first-person view. [DAVIS 2017 downloads and archive credits](https://davischallenge.org/davis2017/code.html)

DAVIS credits `parkour` to Juho Kuusisaari and directs users to the original video for its terms. That video is unavailable, so its reuse license is unverified. [DAVIS 2016 download and archive credits](https://davischallenge.org/davis2016/code.html)
