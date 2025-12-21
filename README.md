# Cityscapes (gtFine) + PyTorch U-Net ile Image Segmentation

Bu repo, **Cityscapes fine annotated (gtFine)** veri setini `torchvision.datasets.Cityscapes` ile yükleyip **PyTorch U‑Net** mimarisiyle semantik segmentasyon eğitimi yapar.

## Kurulum

Python: 3.10+ (bu ortamda 3.12 ile test edildi)

Bağımlılıklar:

```bash
pip3 install -r requirements.txt
```

CUDA kullanacaksan `torch/torchvision` kurulumunu PyTorch sitesindeki komutla yapman daha doğru olur. CPU-only için çoğu ortamda şu da çalışır:

```bash
pip3 install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

## Cityscapes veri seti (gtFine) klasör yapısı

Cityscapes lisanslı bir veri seti olduğu için otomatik indirme yok. Cityscapes sitesinden indirip şu yapıda açmalısın:

```text
<CITYSCAPES_ROOT>/
  leftImg8bit/
    train/ val/ test/ ...
  gtFine/
    train/ val/ test/ ...
```

Örnek:

```text
/workspace/data/cityscapes/
  leftImg8bit/...
  gtFine/...
```

## Eğitim (train)

Varsayılan olarak maskeler **Cityscapes labelId → trainId(19 sınıf)** dönüşümüyle eğitilir ve void/ignore bölgeler `255` olarak **ignore_index** kabul edilir.

```bash
python3 train.py --data_root /workspace/data/cityscapes --epochs 50 --batch_size 4
```

Çıktılar:

- `outputs/cityscapes_unet/best.pt`
- `outputs/cityscapes_unet/last.pt`

Daha küçük çözünürlükle hızlı deneme:

```bash
python3 train.py --data_root /workspace/data/cityscapes --img_h 256 --img_w 512 --batch_size 8 --epochs 5
```

## Tek görüntü inference + overlay

```bash
python3 infer.py \
  --ckpt outputs/cityscapes_unet/best.pt \
  --image /path/to/your/image.png \
  --out_dir outputs/infer
```

Üretilen dosyalar:

- `pred_mask.png` (tek kanal trainId)
- `pred_color.png` (Cityscapes renkleriyle boyalı)
- `overlay.png` (görüntü üstüne bindirme)

## Kod yapısı

- `src/data/cityscapes_dataset.py`: Cityscapes fine loader + 19 sınıfa mapping + basit paired transform
- `src/models/unet.py`: U‑Net
- `train.py`: eğitim/validasyon + mIoU + checkpoint
- `infer.py`: tek resim çıkarım + görselleştirme

