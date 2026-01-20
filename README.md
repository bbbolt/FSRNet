# FSRNet

Mitigating Spectral Decay via Wavelet Sparse Contextual Reinforcement for Lightweight Image Super-Resolution

Qian Wang, Mengyang Wang, Yao Tang, Han Pan

## 💻Environment

- [PyTorch 2.1.1](https://pytorch.org/)
- [Python 3.11](https://www.python.org/downloads/)
- [BasicSR 1.4.2](https://github.com/XPixelGroup/BasicSR)
- [Natten 0.15.1](https://github.com/SHI-Labs/NATTEN)

## 🔧Installation & Dataset

```python
pip install -r requirements.txt
```

### Dataset

We use the same training and testing sets as SwinIR, the following datasets need to be downloaded for training.

| Task                 |                         Training Set                         |                         Testing Set                          |
| :------------------- | :----------------------------------------------------------: | :----------------------------------------------------------: |
| lightweight image SR | [DIV2K](https://cv.snu.ac.kr/research/EDSR/DIV2K.tar) (800 training images) | Set5 + Set14 + BSD100 + Urban100 + Manga109 [Download all](https://drive.google.com/drive/folders/1B3DJGQKB6eNdwuQIhdskA64qUuVKLZ9u) |
| real-world image SR  | [DIV2K](https://cv.snu.ac.kr/research/EDSR/DIV2K.tar) (800 training images) +[Flickr2K](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar) (2650 images) + [OST](https://openmmlab.oss-cn-hangzhou.aliyuncs.com/datasets/OST_dataset.zip) (10324 images for sky,water,grass,mountain,building,plant,animal) | RealSR-Canon+RealSR-Nikon+DRealSR+OST300+RealSRSet+5images [Download all](https://drive.google.com/drive/folders/1AeBRUlIknCxLR_y7m6zQZqBIHq23hCLM?usp=drive_link) |

## 📜Data Preparation

The trainset uses the DIV2K (800). In order to effectively improve the training speed, images are cropped to 480 * 480 images by running script extract_subimages.py, and the dataloader will further randomly crop the images to the GT_size required for training. GT_size defaults to 128/192/256 (×2/×3/×4). 

```python
python extract_subimages.py
```

## 🚀Train

▶️ You can change the training strategy by modifying the configuration file. The default configuration files are included in ./options/train/FSRNet. Take one GPU as the example.

```python
### Train ###
### FSRNet ###
python basicsr/train.py -opt options/train/FSRNet/train_FSRNet_x2.yml  # ×2
python basicsr/train.py -opt options/train/FSRNet/train_FSRNet_x3.yml  # ×3
python basicsr/train.py -opt options/train/FSRNet/train_FSRNet_x4.yml  # ×4
```

For more training commands, please check the docs in [BasicSR](https://github.com/XPixelGroup/BasicSR)

## 🚀Test

▶️ You can modify the configuration file about the test, which is located in ./options/test/BGAI. At the same time, you can change the benchmark datasets and modify the path of the pre-train model. The pre-training weights for our model are saved in ./Pretrain_Models.

```python
### Test ###
### FSRNet for Lightweight Image Super-Resolution ###
python basicsr/test.py -opt options/test/FSRNet/test_FSRNet_x2.yml  # ×2
python basicsr/test.py -opt options/test/FSRNet/test_FSRNet_x3.yml  # ×3
python basicsr/test.py -opt options/test/FSRNet/test_FSRNet_x4.yml  # ×4

### FSRNet for Large Image Super-Resolution ###
### Flicker2K  Test2K  Test4K  Test8K ###
python basicsr/test.py -opt options/test/FSRNet/test_FSRNet_large.yml  # large image
```

## :mailbox:Contact

If you have any questions, please feel free to contact us wqabby@xupt.edu.cn and yang813@stu.xupt.edu.cn.
